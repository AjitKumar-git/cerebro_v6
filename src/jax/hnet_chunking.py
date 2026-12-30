"""
CerebroSpheroid V6: H-Net Dynamic Byte Chunking (DC) Layer (JAX/TPU-Native)
===========================================================================

Implements end-to-end learned causal segmentation (Hwang, Wang & Gu, 2025)
with 100% static XLA tensor shapes for Cloud TPU v5e/v6e and GPU execution:

1. Causal Routing Module:
   - Projects normalized byte embeddings into (q_t, k_{t-1}) pairs.
   - Computes causal cosine dissimilarity `0.5 * (1 - cos(q_t, k_{t-1}))`
     blended with a learned linear boundary cue.
   - Uses straight-through estimator (STE) on hard boundaries `b_t in {0, 1}`
     so gradients flow end-to-end through the chunker.
2. Static Patch Pooling (`jax.lax.associative_scan` / `cumsum`):
   - Assigns each byte a monotonic chunk ID bounded by `max_patch_len`
     and `max_chunks`, preserving static XLA shapes with zero host sync.
   - Computes compression-ratio auxiliary loss `dc_ratio_loss` targeting
     dynamic 3x-6x byte compression (configurable via `target_ratio`).
3. Symmetric Causal De-Chunking:
   - Upsamples chunk-level cortical states back to byte positions via static
     `take_along_axis` gather and blends with the raw byte encoder residual
     skip weighted by boundary confidence.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import lax


def _rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 / rms * weight.astype(jnp.float32)).astype(x.dtype)


def init_hnet_dc_params(
    key: jax.Array,
    dim: int,
    dtype: jnp.dtype = jnp.float32,
    prefix: str = "dc",
) -> Dict[str, jnp.ndarray]:
    """Initialize H-Net Dynamic Chunking parameters under `<prefix>.*`."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    std = 1.0 / math.sqrt(float(dim))
    p = str(prefix)
    return {
        f"{p}.norm.weight": jnp.ones((dim,), dtype=dtype),
        f"{p}.q_proj.weight": jax.random.normal(k1, (dim, dim), dtype=dtype) * std,
        f"{p}.k_proj.weight": jax.random.normal(k2, (dim, dim), dtype=dtype) * std,
        f"{p}.boundary_proj.weight": jax.random.normal(k3, (dim,), dtype=dtype) * (0.1 * std),
        f"{p}.boundary_bias": jnp.array(0.0, dtype=jnp.float32),
        f"{p}.cos_scale": jnp.array(2.0, dtype=jnp.float32),
        f"{p}.down_proj.weight": jax.random.normal(k4, (dim, dim), dtype=dtype) * std,
        f"{p}.up_proj.weight": jax.random.normal(k5, (dim, dim), dtype=dtype) * std,
        f"{p}.skip_gate": jnp.array(0.5, dtype=jnp.float32),
    }


def _enforce_max_patch_len(
    b_hard: jnp.ndarray,
    max_patch_len: Optional[int],
) -> jnp.ndarray:
    """Force a chunk boundary whenever run length reaches `max_patch_len`.

    When `max_patch_len` is `None` or `<= 0`, chunking is unclamped (matches
    original H-Net, allowing organic compression up to ~8x+ without forced splits).
    """
    if max_patch_len is None or int(max_patch_len) <= 0:
        return b_hard
    if int(max_patch_len) == 1:
        return jnp.ones_like(b_hard)

    # b_hard: [B, L] in {0, 1}
    is_bnd = b_hard > 0.5
    # Inclusive segmented run count since the most recent boundary (1 at each boundary).
    ones = jnp.ones(b_hard.shape, dtype=jnp.int32)

    def _combine(left: Tuple[jnp.ndarray, jnp.ndarray], right: Tuple[jnp.ndarray, jnp.ndarray]):
        r_l, c_l = left
        r_r, c_r = right
        return r_l | r_r, jnp.where(r_r, c_r, c_l + c_r)

    _, run_len = lax.associative_scan(_combine, (is_bnd, ones), axis=1)
    # Force a new boundary right after run_len hits a positive multiple of max_patch_len.
    prev_run = jnp.concatenate([jnp.zeros((b_hard.shape[0], 1), dtype=jnp.int32), run_len[:, :-1]], axis=1)
    forced = (prev_run > 0) & ((prev_run % int(max_patch_len)) == 0)
    return (is_bnd | forced).astype(b_hard.dtype)


def compute_boundary_probs_jax(
    params: Dict[str, jnp.ndarray],
    x: jnp.ndarray,
    valid_mask: Optional[jnp.ndarray] = None,
    max_patch_len: Optional[int] = 0,
    threshold: float = 0.5,
    prefix: str = "dc",
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute strictly causal chunk boundary probabilities and STE hard indicators.

    Args:
        params: Parameter dict containing `<prefix>.*` weights.
        x: Token/patch/frame representations `[B, L, D]`.
        valid_mask: Optional mask `[B, L]` (1=valid token, 0=pad).
        max_patch_len: Maximum tokens permitted inside a single dynamic chunk.
        threshold: Hard boundary probability threshold.
        prefix: Parameter namespace (`"dc"` text, `"vis_dc"` vision, `"aud_dc"` audio).

    Returns:
        boundary_probs: Continuous causal boundary probabilities `[B, L]` in `[0, 1]`.
        boundary_hard_ste: Hard `{0, 1}` boundaries with straight-through gradients `[B, L]`.
    """
    bsz, seq_len, _ = x.shape
    p = str(prefix)
    h = _rms_norm(x, params[f"{p}.norm.weight"])

    q = jnp.einsum("bld,df->blf", h, params[f"{p}.q_proj.weight"]).astype(jnp.float32)
    k = jnp.einsum("bld,df->blf", h, params[f"{p}.k_proj.weight"]).astype(jnp.float32)

    # Strictly causal shift: compare q_t with k_{t-1}
    k_prev = jnp.concatenate([k[:, :1, :], k[:, :-1, :]], axis=1)
    q_norm = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k_norm = k_prev / (jnp.linalg.norm(k_prev, axis=-1, keepdims=True) + 1e-6)
    cos_sim = jnp.sum(q_norm * k_norm, axis=-1)  # [B, L]
    cos_dissim = 0.5 * (1.0 - cos_sim)  # in [0, 1]

    # Learned delta cue strictly causal: h_t - h_{t-1}
    h_prev = jnp.concatenate([h[:, :1, :], h[:, :-1, :]], axis=1)
    delta_cue = jnp.einsum("bld,d->bl", (h - h_prev).astype(jnp.float32), params[f"{p}.boundary_proj.weight"].astype(jnp.float32))

    cos_scale = jnp.abs(params[f"{p}.cos_scale"].astype(jnp.float32))
    bias = params[f"{p}.boundary_bias"].astype(jnp.float32)
    logits = cos_scale * (cos_dissim - 0.5) + delta_cue + bias
    probs = jax.nn.sigmoid(logits)

    # Position 0 is always a chunk boundary
    pos0 = jnp.zeros((bsz, seq_len), dtype=jnp.float32).at[:, 0].set(1.0)
    probs = jnp.where(pos0 > 0.5, 1.0, probs)

    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)
        probs = probs * vm

    # Hard threshold with optional max_patch_len enforcement
    b_hard = (probs >= threshold).astype(jnp.float32)
    b_hard = jnp.where(pos0 > 0.5, 1.0, b_hard)
    if valid_mask is not None:
        b_hard = b_hard * valid_mask.astype(jnp.float32)
    b_hard = _enforce_max_patch_len(b_hard, max_patch_len)
    if valid_mask is not None:
        b_hard = b_hard * valid_mask.astype(jnp.float32)

    # Straight-through estimator (STE)
    b_ste = probs + lax.stop_gradient(b_hard - probs)
    return probs, b_ste


def compute_dc_ratio_loss(
    boundary_probs: jnp.ndarray,
    boundary_hard: jnp.ndarray,
    target_ratio: float = 8.0,
    valid_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """H-Net load-balancing ratio loss encouraging target compression ratio `N`."""
    n = max(1.0, float(target_ratio))
    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(vm), 1.0)
        f_hard = jnp.sum(lax.stop_gradient(boundary_hard) * vm) / denom
        g_prob = jnp.sum(boundary_probs * vm) / denom
    else:
        f_hard = jnp.mean(lax.stop_gradient(boundary_hard))
        g_prob = jnp.mean(boundary_probs)

    # Hwang et al. (2025) Eq. 10: N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))
    # Minimized when F == G == 1/N (compression ratio == N).
    if n <= 1.0 + 1e-6:
        loss = jnp.square(g_prob - 1.0)
    else:
        loss = (n / (n - 1.0)) * ((n - 1.0) * f_hard * g_prob + (1.0 - f_hard) * (1.0 - g_prob))
        # Center around 0 when perfectly balanced at F = G = 1/N
        loss = jnp.maximum(loss - (2.0 * (n - 1.0) / n), 0.0) if False else loss

    obs_ratio = 1.0 / jnp.maximum(f_hard, 1e-4)
    return loss, obs_ratio


def encode_bytes_to_chunks_jax(
    params: Dict[str, jnp.ndarray],
    byte_emb: jnp.ndarray,
    valid_mask: Optional[jnp.ndarray] = None,
    max_chunks: Optional[int] = None,
    max_patch_len: Optional[int] = 0,
    target_ratio: float = 8.0,
    threshold: float = 0.5,
    prefix: str = "dc",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Dynamically compress byte/patch/frame embeddings `[B, L, D]` into static `[B, C_max, D]` chunks.

    Returns:
        chunk_emb: Pooled chunk representations `[B, C_max, D]`.
        chunk_mask: Valid chunk mask `[B, C_max]` in `{0, 1}`.
        chunk_ids: Per-token owning chunk index `[B, L]` in `[0, C_max - 1]`.
        boundary_probs: Causal boundary probabilities `[B, L]`.
        boundary_hard_ste: Hard `{0, 1}` boundaries with STE `[B, L]`.
        dc_aux: Dict with `dc_ratio_loss` and `observed_compression_ratio`.
    """
    bsz, seq_len, dim = byte_emb.shape
    if max_chunks is None:
        # Keep >= seq_len // 2 to prevent tail clipping while DC ratio settles around 2x-6x
        max_chunks = max(1, (seq_len + 1) // 2)
    c_max = int(max_chunks)

    probs, b_ste = compute_boundary_probs_jax(
        params,
        byte_emb,
        valid_mask=valid_mask,
        max_patch_len=max_patch_len,
        threshold=threshold,
        prefix=prefix,
    )
    b_hard_int = lax.stop_gradient((b_ste > 0.5).astype(jnp.int32))
    raw_ids = jnp.cumsum(b_hard_int, axis=-1) - 1  # starts at 0
    chunk_ids = jnp.clip(raw_ids, 0, c_max - 1)

    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)
    else:
        vm = jnp.ones((bsz, seq_len), dtype=jnp.float32)

    # Differentiable mean pooling into static [B, C_max, D] using one-hot contraction.
    # Run the contraction on the native dtype with FP32 accumulation so TPU MXU / Tensor Cores
    # stay saturated instead of forcing full FP32 matrix multiplications.
    weights = vm * (0.5 + 0.5 * b_ste)  # [B, L]
    one_hot = jax.nn.one_hot(chunk_ids, num_classes=c_max, dtype=byte_emb.dtype)  # [B, L, C]
    w_one_hot = one_hot * weights.astype(byte_emb.dtype)[:, :, None]  # [B, L, C]

    proj_in = jnp.einsum("bld,df->blf", byte_emb, params[f"{prefix}.down_proj.weight"].astype(byte_emb.dtype))
    numer = jnp.einsum("blc,bld->bcd", w_one_hot, proj_in, preferred_element_type=jnp.float32)
    denom = jnp.sum(w_one_hot.astype(jnp.float32), axis=1, keepdims=False)[:, :, None]  # [B, C, 1]
    chunk_emb = (numer / jnp.maximum(denom, 1e-6)).astype(byte_emb.dtype)

    chunk_mask = (jnp.sum(one_hot * vm[:, :, None], axis=1) > 0.0).astype(jnp.float32)

    dc_loss, obs_ratio = compute_dc_ratio_loss(
        probs,
        b_hard_int.astype(jnp.float32),
        target_ratio=target_ratio,
        valid_mask=valid_mask,
    )
    dc_aux = {
        "dc_ratio_loss": dc_loss,
        "observed_compression_ratio": obs_ratio,
        "mean_boundary_prob": jnp.mean(probs * vm) / jnp.maximum(jnp.mean(vm), 1e-6),
    }
    return chunk_emb, chunk_mask, chunk_ids, probs, b_ste, dc_aux


def dechunk_to_bytes_jax(
    params: Dict[str, jnp.ndarray],
    chunk_states: jnp.ndarray,
    chunk_ids: jnp.ndarray,
    byte_skip: jnp.ndarray,
    boundary_probs: jnp.ndarray,
    causal_shift: bool = True,
) -> jnp.ndarray:
    """Upsample chunk states `[B, C_max, D]` back to byte positions `[B, L, D]`.

    When `causal_shift=True` (default), byte position `t` gathers strictly from
    the *previous completed chunk* `c_ids[t] - 1` (with chunk 0 falling back to
    `byte_skip[t]`), guaranteeing exact causality with zero intra-chunk future leak.
    """
    if causal_shift:
        prev_ids = jnp.clip(chunk_ids - 1, 0, chunk_states.shape[1] - 1)
        has_prev = (chunk_ids > 0).astype(byte_skip.dtype)[:, :, None]
        gathered = jnp.take_along_axis(
            chunk_states,
            prev_ids[:, :, None],
            axis=1,
        )  # [B, L, D]
        up = jnp.einsum("bld,df->blf", gathered, params["dc.up_proj.weight"])
        conf = (0.5 + 0.5 * boundary_probs.astype(up.dtype))[:, :, None]
        g = jax.nn.sigmoid(params["dc.skip_gate"]).astype(up.dtype) * has_prev
        return g * (up * conf) + (1.0 - g) * byte_skip.astype(up.dtype)

    # Non-causal / encoder-only gather (same chunk)
    gathered = jnp.take_along_axis(
        chunk_states,
        chunk_ids[:, :, None],
        axis=1,
    )  # [B, L, D]
    up = jnp.einsum("bld,df->blf", gathered, params["dc.up_proj.weight"])

    # Smooth boundary confidence scaling + learned residual gate
    conf = (0.5 + 0.5 * boundary_probs.astype(up.dtype))[:, :, None]
    g = jax.nn.sigmoid(params["dc.skip_gate"]).astype(up.dtype)
    return g * (up * conf) + (1.0 - g) * byte_skip.astype(up.dtype)
