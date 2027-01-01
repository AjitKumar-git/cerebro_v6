"""
CerebroSpheroid V6: Learnable Outward-Only Axonal Tracts (`src < dst`)
======================================================================

Replaces fixed hardcoded `(src_idx, dst_idx)` tract endpoints with end-to-end
differentiable source & destination logits over all strictly outward shell pairs:

  - `tract.src_logits`: `[T, K]` learnable source shell logits per tract
  - `tract.dst_logits`: `[T, K]` learnable destination shell logits per tract
  - Joint mask: `outward_mask = triu(ones(K, K), k=1)` -> EXACTLY 0.0 mass on
    inward bypasses (`s > d`) and self-loops (`s == d`).
  - Differentiable soft read/write via pure `einsum` contractions (100% static
    XLA shapes on TPU/GPU, zero scatter/gather collisions).
  - Supports temperature annealing (`tau`) and dynamic Mixture-of-Tracts gating.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp


def init_learnable_tract_params(
    key: jax.Array,
    num_shells: int,
    num_tracts: int,
    surface_dim: int,
    rank: int = 0,
    dtype: jnp.dtype = jnp.float32,
) -> Dict[str, jnp.ndarray]:
    """Initialize learnable outward-only axonal tract source/destination & weight tensors.

    When `rank > 0`, factorizes each `[D, D]` tract into `[D, r] @ [r, D]` to free
    parameter budget for higher-capacity shell SwiGLU memory matrices.
    """
    k1, k2, k3, k4 = jax.random.split(key, 4)
    std = 1.0 / math.sqrt(float(surface_dim))
    out: Dict[str, jnp.ndarray] = {
        "tract.src_logits": jax.random.normal(k1, (num_tracts, num_shells), dtype=jnp.float32) * 0.1,
        "tract.dst_logits": jax.random.normal(k2, (num_tracts, num_shells), dtype=jnp.float32) * 0.1,
        # Sigmoid-parameterized mix scale: mix_max * sigmoid(0.0) = 0.10, never saturates clip
        "tract.mix_scale": jnp.array(0.0, dtype=jnp.float32),
    }
    if int(rank) > 0:
        r = int(rank)
        out["tract.down"] = jax.random.normal(k3, (num_tracts, surface_dim, r), dtype=dtype) * std
        out["tract.up"] = jax.random.normal(k4, (num_tracts, r, surface_dim), dtype=dtype) * (0.05 / math.sqrt(float(r)))
    else:
        out["tract.weight"] = jax.random.normal(k3, (num_tracts, surface_dim, surface_dim), dtype=dtype) * (0.05 * std)
    return out


def compute_outward_pair_probs_jax(
    src_logits: jnp.ndarray,
    dst_logits: jnp.ndarray,
    temperature: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute strictly outward-only (`s < d`) joint `(src, dst)` probabilities.

    Returns:
        pair_probs: `[T, K, K]` joint probabilities with exact 0.0 for all `s >= d`.
        src_probs:  `[T, K]` marginal source distribution per tract.
        dst_probs:  `[T, K]` marginal destination distribution per tract.
    """
    t_total, num_shells = src_logits.shape
    tau = max(1e-3, float(temperature))
    pair_logits = (src_logits[:, :, None] + dst_logits[:, None, :]) / tau  # [T, K, K]
    outward_mask = jnp.triu(jnp.ones((num_shells, num_shells), dtype=jnp.bool_), k=1)
    masked = jnp.where(outward_mask[None, :, :], pair_logits, -1e9)
    flat = jax.nn.softmax(masked.reshape(t_total, num_shells * num_shells), axis=-1)
    pair_probs = flat.reshape(t_total, num_shells, num_shells)
    # Force exact zero on invalid (s >= d) entries to avoid tiny exp(-1e9) rounding
    pair_probs = jnp.where(outward_mask[None, :, :], pair_probs, 0.0)
    src_probs = jnp.sum(pair_probs, axis=2)  # [T, K]
    dst_probs = jnp.sum(pair_probs, axis=1)  # [T, K]
    return pair_probs, src_probs, dst_probs


def _apply_precomputed_outward_tracts_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    pair_probs: jnp.ndarray,
    src_probs: jnp.ndarray,
    dst_probs: jnp.ndarray,
    hard_endpoints: jnp.ndarray,
    *,
    tok_gates: Optional[jnp.ndarray] = None,
    mix_max: float = 0.20,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Apply outward-only axonal tracts using precomputed routing probabilities."""
    st_dt = state.dtype
    # 1. Soft read from learned source shells: [B, K, D] x [T, K] -> [B, T, D]
    src_acts = jnp.einsum("bkd,tk->btd", state, src_probs.astype(st_dt), preferred_element_type=jnp.float32).astype(st_dt)
    # 2. Per-tract transform (low-rank [D, r]@[r, D] if present, else full-rank [D, D])
    if "tract.down" in params and "tract.up" in params:
        mid = jnp.einsum("btd,tdr->btr", src_acts, params["tract.down"].astype(st_dt), preferred_element_type=jnp.float32).astype(st_dt)
        flux = jnp.einsum("btr,trf->btf", mid, params["tract.up"].astype(st_dt), preferred_element_type=jnp.float32)
    else:
        flux = jnp.einsum("btd,tdf->btf", src_acts, params["tract.weight"].astype(st_dt), preferred_element_type=jnp.float32)
    # 3. Optional dynamic Mixture-of-Tracts gating per token
    if tok_gates is not None:
        flux = flux * tok_gates.astype(jnp.float32)[:, :, None]
    # 4. Soft write to learned destination shells: [B, T, D] x [T, K] -> [B, K, D]
    delta = jnp.einsum("btd,tk->bkd", flux.astype(st_dt), dst_probs.astype(st_dt), preferred_element_type=jnp.float32)

    s_mix = float(mix_max) * jax.nn.sigmoid(params["tract.mix_scale"].astype(jnp.float32))
    updated = (state.astype(jnp.float32) + s_mix * delta).astype(st_dt)

    aux = {
        "pair_probs": pair_probs,
        "src_probs": src_probs,
        "dst_probs": dst_probs,
        "hard_endpoints": hard_endpoints,
    }
    return updated, aux


def apply_learnable_outward_tracts_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    *,
    temperature: float = 1.0,
    tok_gates: Optional[jnp.ndarray] = None,
    mix_max: float = 0.20,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Apply learnable strictly outward-only (`s < d`) axonal tracts to `state` `[B, K, D]`.

    Args:
        params: Dict containing `tract.src_logits`, `tract.dst_logits`, `tract.weight`, `tract.mix_scale`.
        state: Shell activations `[B, K, D]`.
        temperature: Softmax temperature (`tau > 0`; lower sharpens endpoints).
        tok_gates: Optional dynamic MoT simplex gates `[B, T]`.
        mix_max: Upper safety ceiling on effective shortcut mixing scale.

    Returns:
        updated_state: `[B, K, D]` state with outward-only axonal residuals added.
        aux: Dict containing `pair_probs`, `src_probs`, `dst_probs`, and `hard_endpoints` `[T, 2]`.
    """
    pair_probs, src_probs, dst_probs = compute_outward_pair_probs_jax(
        params["tract.src_logits"],
        params["tract.dst_logits"],
        temperature=temperature,
    )
    num_shells = state.shape[1]
    flat_idx = jnp.argmax(pair_probs.reshape(pair_probs.shape[0], -1), axis=-1)
    hard_endpoints = jnp.stack([flat_idx // num_shells, flat_idx % num_shells], axis=-1)
    return _apply_precomputed_outward_tracts_jax(
        params,
        state,
        pair_probs,
        src_probs,
        dst_probs,
        hard_endpoints,
        tok_gates=tok_gates,
        mix_max=mix_max,
    )


def learnable_tract_loop_step_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    *,
    num_cycles: int | jnp.ndarray = 2,
    max_cycles: Optional[int] = None,
    temperature: float = 1.0,
    tok_gates: Optional[jnp.ndarray] = None,
    mix_max: float = 0.20,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Run multi-cycle deliberation where outward loop return flows ONLY through learned tracts.

    Replaces any blunt global `0 -> K-1` full-circulation wraparound: across every
    loop cycle, outward feedback moves strictly along the learned `(src < dst)`
    axonal tract pairs (`tract.src_logits`, `tract.dst_logits`).

    When `max_cycles` is provided (or `num_cycles` is a dynamic JAX tracer), runs
    a single static `lax.scan` over `max_cycles` and skips steps `>= num_cycles`
    via `lax.cond` so XLA compiles ONE graph across all loop budgets.
    """
    is_dynamic = (max_cycles is not None) or isinstance(num_cycles, jax.Array)
    c_static = max(1, int(max_cycles)) if max_cycles is not None else (8 if isinstance(num_cycles, jax.Array) else max(1, int(num_cycles)))
    c_dyn = jnp.asarray(num_cycles, dtype=jnp.int32) if is_dynamic else None
    st_dtype = state.dtype
    target_rms = jnp.sqrt(
        jnp.mean(jnp.square(state.astype(jnp.float32)), axis=(1, 2), keepdims=True) + 1e-8
    )
    # Precompute loop-invariant outward routing probabilities ONCE outside lax.scan.
    pair_probs, src_probs, dst_probs = compute_outward_pair_probs_jax(
        params["tract.src_logits"],
        params["tract.dst_logits"],
        temperature=temperature,
    )
    num_shells = state.shape[1]
    flat_idx = jnp.argmax(pair_probs.reshape(pair_probs.shape[0], -1), axis=-1)
    hard_endpoints = jnp.stack([flat_idx // num_shells, flat_idx % num_shells], axis=-1)

    def _do_step(curr_state):
        next_s, _ = _apply_precomputed_outward_tracts_jax(
            params,
            curr_state,
            pair_probs,
            src_probs,
            dst_probs,
            hard_endpoints,
            tok_gates=tok_gates,
            mix_max=mix_max,
        )
        # Preserve bounded global token RMS across cycles so deep C=7,8 never explode
        # while allowing quiet destination shells to receive outward tract signals.
        ns_f32 = next_s.astype(jnp.float32)
        cur_rms = jnp.sqrt(jnp.mean(jnp.square(ns_f32), axis=(1, 2), keepdims=True) + 1e-8)
        scale = jnp.minimum(1.0, (1.5 * target_rms) / cur_rms)
        return (ns_f32 * scale).astype(st_dtype)

    if is_dynamic:
        def _body(curr_state, idx):
            next_s = jax.lax.cond(idx < c_dyn, _do_step, lambda s: s, curr_state)
            return next_s, hard_endpoints
    else:
        def _body(curr_state, _idx):
            return _do_step(curr_state), hard_endpoints

    final_state, endpoints_hist = jax.lax.scan(_body, state, jnp.arange(c_static, dtype=jnp.int32))
    return final_state, {"endpoints_per_cycle": endpoints_hist}


def compute_tract_endpoint_diversity_loss_jax(
    params: Dict[str, jnp.ndarray],
    temperature: float = 1.0,
) -> jnp.ndarray:
    """Normalized KL-from-uniform loss over valid outward (src < dst) pairs.

    Prevents all T learnable tracts from collapsing onto the same 1-2 pairs
    (e.g. (6->7) / (5->7)). Returns 0.0 when collective tract mass is uniform
    across all K*(K-1)/2 outward pairs, and >0 when endpoints crowd together.
    """
    if "tract.src_logits" not in params or "tract.dst_logits" not in params:
        return jnp.array(0.0, dtype=jnp.float32)
    pair_probs, _, _ = compute_outward_pair_probs_jax(
        params["tract.src_logits"].astype(jnp.float32),
        params["tract.dst_logits"].astype(jnp.float32),
        temperature=temperature,
    )
    k = int(pair_probs.shape[1])
    if k < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    outward_mask = jnp.triu(jnp.ones((k, k), dtype=jnp.bool_), k=1)
    m_valid = float(k * (k - 1) // 2)
    mean_pair = jnp.mean(pair_probs, axis=0)  # [K, K]
    valid_p = jnp.where(outward_mask, mean_pair, 0.0)
    log_m = math.log(max(m_valid, 2.0))
    kl = jnp.sum(
        jnp.where(
            outward_mask,
            valid_p * jnp.log(jnp.maximum(valid_p * m_valid, 1e-8)),
            0.0,
        )
    )
    return jnp.maximum(kl, 0.0) / max(log_m, 1e-6)
