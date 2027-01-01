"""
CerebroSpheroid V6: Pure JAX High-Throughput Engine
===================================================

Native Cloud TPU & GPU implementation:
1. Affine-Tied Sensory-Motor Dictionary: 89.6% active compute parameters.
2. 32 Concentric Laminae with SwiGLU intra-shell and radial convection.
3. 8-Head Multi-Head Arcuate Fasciculus cross-resonance.
4. Scaled Phase Injection (p_scaled = 2.0).
5. Quintic Polar Newton-Schulz spectral radius guard (rho <= 1.0).
6. Pure functional scan loops for 0ms compilation overhead.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
import inspect
import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

try:
    from jax.experimental.pallas.ops.tpu import flash_attention as _tpu_flash_attention
except Exception:
    _tpu_flash_attention = None

_TPU_FLASH_ATTN_SUPPORTED: Optional[bool] = None


def _is_tpu_flash_attention_supported() -> bool:
    """Return True if Pallas TPU FlashAttention can lower on the active TPU runtime.

    On some TPU hosts (e.g., Kaggle TPU VMs with newer JAX and an older libtpu),
    importing ``jax.experimental.pallas.ops.tpu.flash_attention`` succeeds, but
    MLIR lowering raises ``RuntimeError: Pallas TPU requires a libtpu version ...``.
    Probe lowering once and cache the result so we cleanly fall back to XLA DPA.
    """
    global _TPU_FLASH_ATTN_SUPPORTED
    if _tpu_flash_attention is None:
        return False
    if os.environ.get("CEREBRO_DISABLE_TPU_FLASH_ATTN", "0") == "1":
        return False
    # Allow unit tests to inject a lightweight fake/mock flash_attention namespace.
    if not inspect.ismodule(_tpu_flash_attention):
        return True
    if _TPU_FLASH_ATTN_SUPPORTED is not None:
        return _TPU_FLASH_ATTN_SUPPORTED
    try:
        with jax.ensure_compile_time_eval():
            sd = jax.ShapeDtypeStruct((1, 1, 128, 128), jnp.bfloat16)
            jax.jit(
                lambda q, k, v: _tpu_flash_attention.flash_attention(q, k, v, causal=True)
            ).lower(sd, sd, sd)
        _TPU_FLASH_ATTN_SUPPORTED = True
    except Exception as exc:
        _TPU_FLASH_ATTN_SUPPORTED = False
        msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        print(
            f"   ⚠️ [TPU FlashAttention] Pallas TPU lowering unavailable ({msg}); "
            "falling back to XLA dot_product_attention."
        )
    return _TPU_FLASH_ATTN_SUPPORTED

try:
    from jax.sharding import PartitionSpec as _PartitionSpec
except Exception:
    _PartitionSpec = None

_SHARD_MAP = getattr(jax, "shard_map", None)
if _SHARD_MAP is None:
    try:
        from jax.experimental.shard_map import shard_map as _SHARD_MAP
    except Exception:
        _SHARD_MAP = None


try:
    from ..v6_config import ModelConfigV6, PRESETS_V6
except ImportError:
    from src.v6_config import ModelConfigV6, PRESETS_V6

try:
    from .sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        get_mesh_axis_sizes,
        shard_buffers,
    )
except ImportError:
    from src.jax.sharding import (
        build_param_sharding_tree,
        constrain_sharding,
        get_batch_sharding,
        get_mesh_axis_sizes,
        shard_buffers,
    )

try:
    from .engram import (
        compute_engram_residual_jax,
        compute_engram_step_jax,
        init_engram_context_jax,
        init_engram_params_jax,
        roll_engram_context_jax,
    )
except ImportError:
    from src.jax.engram import (
        compute_engram_residual_jax,
        compute_engram_step_jax,
        init_engram_context_jax,
        init_engram_params_jax,
        roll_engram_context_jax,
    )

_DPA_SUPPORTS_MASK: bool = (
    hasattr(jax.nn, "dot_product_attention")
    and "mask" in inspect.signature(jax.nn.dot_product_attention).parameters
)


# Register ModelConfigV6 as static PyTree node (guard against duplicate registration on reload)
try:
    jax.tree_util.register_pytree_node(
        ModelConfigV6,
        lambda c: ((), asdict(c)),
        lambda aux, _: ModelConfigV6(**aux),
    )
except ValueError:
    pass


def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Root Mean Square layer normalization in JAX (accumulates variance in float32)."""
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    normed = x_f32 * jax.lax.rsqrt(variance + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def swiglu(
    x: jnp.ndarray,
    w_gate: jnp.ndarray,
    w_val: jnp.ndarray,
    w_down: jnp.ndarray,
    use_swiglu: bool = True,
    fuse_gv: bool = False,
) -> jnp.ndarray:
    """Swish Gated Linear Unit in JAX with optional non-gated SiLU bypass and fused gate+val MXU projection."""
    if not use_swiglu:
        g = jax.nn.silu(jnp.matmul(x, w_gate.T))
        return jnp.matmul(g, w_down.T)
    if fuse_gv and w_gate.shape == w_val.shape:
        w_gv_t = jnp.concatenate([w_gate, w_val], axis=0).T
        g_raw, v = jnp.split(jnp.matmul(x, w_gv_t), 2, axis=-1)
        return jnp.matmul(jax.nn.silu(g_raw) * v, w_down.T)
    g = jax.nn.silu(jnp.matmul(x, w_gate.T))
    v = jnp.matmul(x, w_val.T)
    return jnp.matmul(g * v, w_down.T)


def apply_rope(
    x: jnp.ndarray,
    positions: Union[int, jnp.ndarray],
    theta: float = 500000.0,
) -> jnp.ndarray:
    """Apply rotary position embeddings to ``[B, H, L, D]`` attention states.

    Frequencies are computed from positions rather than a finite lookup cache,
    so a new run can train past the learned absolute-position table without
    modulo collisions.
    """
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError(f"RoPE head dimension must be even, got {dim}")
    inv_freq = 1.0 / (theta ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    pos_arr = jnp.asarray(positions, dtype=jnp.float32)
    angles = pos_arr[..., None] * inv_freq
    cos = jnp.cos(angles).astype(x.dtype)
    sin = jnp.sin(angles).astype(x.dtype)
    if pos_arr.ndim == 2:
        # Per-sample positions [B, L] -> [B, 1, L, D//2] for [B, H, L, D]
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    else:
        # Positions are scalar () for one-token decoding or [L] for shared block training.
        cos = cos.reshape((1,) * (x.ndim - 2) + cos.shape)
        sin = sin.reshape((1,) * (x.ndim - 2) + sin.shape)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return jnp.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), axis=-1).reshape(x.shape)


def create_dct_matrix_jax(dim: int) -> jnp.ndarray:
    """Orthonormal Discrete Cosine Transform (DCT-II) matrix in JAX (Parseval energy-conserving)."""
    n = jnp.arange(dim, dtype=jnp.float32)
    k = jnp.arange(dim, dtype=jnp.float32)[:, None]
    M = jnp.cos(math.pi / float(dim) * (n + 0.5) * k)
    M = M.at[0, :].multiply(1.0 / math.sqrt(float(dim)))
    M = M.at[1:, :].multiply(math.sqrt(2.0 / float(dim)))
    return M


def transform_spectral_core_jax(core: jnp.ndarray, params: dict, config: Any) -> jnp.ndarray:
    """Transforms deliberated Shell 0 via orthonormal DCT basis, multi-band filtering, and residual gating in JAX."""
    use_spec = getattr(config, "use_spectral_core_readout", True) if config is not None else False
    if not use_spec or "motor.spectral_band_gains" not in params:
        return core
    D = core.shape[-1]
    splits = getattr(config, "spectral_band_splits", None)
    if splits is not None and sum(splits) == D:
        low_d, mid_d, high_d = splits
    else:
        low_d = D // 4
        mid_d = D // 2
        high_d = D - (low_d + mid_d)
    dt = core.dtype
    dct_mat = create_dct_matrix_jax(D).astype(dt)
    s_hat = jnp.matmul(core, dct_mat.T)
    gains = params["motor.spectral_band_gains"].astype(dt)
    z_low = s_hat[..., :low_d] * gains[0]
    z_mid = s_hat[..., low_d : low_d + mid_d] * gains[1]
    z_high = s_hat[..., low_d + mid_d :] * gains[2]
    filtered_spec = jnp.concatenate([z_low, z_mid, z_high], axis=-1)
    # Invert orthonormal DCT-II back to spatial domain (C^T) before residual addition
    reconstructed = jnp.matmul(filtered_spec, dct_mat)
    beta = jnp.tanh(params.get("motor.spectral_residual_gate", jnp.zeros(1, dtype=jnp.float32))).astype(dt)
    norm_w = params.get("motor.spectral_norm.weight", jnp.ones(D, dtype=jnp.float32))
    return rms_norm(core + beta * reconstructed, norm_w)


def _build_outward_only_tract_pairs(
    num_shells: int,
    num_tracts: int,
) -> Tuple[List[int], List[int]]:
    """Builds deterministic, duplicate-free strictly outward (src < dst, span >= 2) 3-scale corticofugal tracts.

    Eliminates all inward axonal bypasses so every token must traverse the inward K-1 -> 0 cascade through the
    middle shells before any axonal feedback fires, while evenly distributing local, inner->mid, and deep
    inner->outer recurrent feedback across shells 2..K-1.
    """
    k = max(1, int(num_shells))
    t = max(0, int(num_tracts))
    if t == 0 or k <= 1:
        return [0] * t, [0] * t
    if k == 2:
        return [0] * t, [1] * t

    outward_cands: List[Tuple[int, int]] = [
        (s, d) for s in range(k) for d in range(k) if (d - s) >= 2
    ]
    short_cut = max(3, k // 4)
    mid_cut = max(short_cut + 1, k // 2)
    buckets: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
    for s, d in outward_cands:
        sp = d - s
        b_id = 0 if sp <= short_cut else (1 if sp <= mid_cut else 2)
        buckets[b_id].append((s, d))

    in_deg = [0] * k
    out_deg = [0] * k
    used: Dict[Tuple[int, int], int] = {}
    bucket_cnt: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    scale_order = (2, 1, 0)
    srcs: List[int] = []
    dsts: List[int] = []

    for _ in range(min(t, len(outward_cands))):
        avail_scales = [b for b in scale_order if any(p not in used for p in buckets[b])]
        if not avail_scales:
            break
        b_sel = min(avail_scales, key=lambda b: (bucket_cnt[b], scale_order.index(b)))
        best_pair = min(
            (p for p in buckets[b_sel] if p not in used),
            key=lambda p: (in_deg[p[1]], out_deg[p[0]], -(p[1] - p[0]), p[0], p[1]),
        )
        srcs.append(best_pair[0])
        dsts.append(best_pair[1])
        used[best_pair] = 1
        out_deg[best_pair[0]] += 1
        in_deg[best_pair[1]] += 1
        bucket_cnt[b_sel] += 1

    while len(srcs) < t:
        s_fb, d_fb = outward_cands[len(srcs) % len(outward_cands)]
        srcs.append(s_fb)
        dsts.append(d_fb)
    return srcs, dsts


def generate_small_world_indices(
    num_shells: int,
    num_tracts: int,
    bidirectional: bool = False,
    max_span: int = 0,
    outward_only: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Generates deterministic strictly outward-only (`src < dst`) axonal tract wiring in JAX.

    Inward bypass tracts (`src > dst`) are completely removed in CerebroSpheroid V6 to
    prevent middle-shell starvation and shell imbalance. The `bidirectional`, `max_span`,
    and `outward_only` parameters are retained only for call-site compatibility.
    """
    _ = (bidirectional, max_span, outward_only)
    o_srcs, o_dsts = _build_outward_only_tract_pairs(num_shells, num_tracts)
    return jnp.array(o_srcs, dtype=jnp.int32), jnp.array(o_dsts, dtype=jnp.int32)


def init_params_v6(key: jax.random.PRNGKey, config: ModelConfigV6) -> Tuple[Dict[str, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
    """Initializes CerebroSpheroid V6 parameters and small-world tract buffers."""
    keys = jax.random.split(key, 48)
    s_dim = config.surface_dim
    r_dim = config.radial_dim
    K = config.num_shells
    V = config.vocab_size
    T = config.num_shortcut_tracts

    params: Dict[str, jnp.ndarray] = {
        # 1. Sensory DNN (Shared embedding table + small-init positional embedding)
        "sensory.embedding.weight": jax.random.normal(keys[0], (V, s_dim)) * 0.02,
        "sensory.pos_embed.weight": jax.random.normal(jax.random.fold_in(keys[0], 101), (config.sensory_position_steps, s_dim), dtype=jnp.float32) * 1e-3,
        "sensory.swiglu.fc_gate.weight": jax.random.normal(keys[1], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.swiglu.fc_val.weight": jax.random.normal(keys[2], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.swiglu.fc_down.weight": jax.random.normal(keys[3], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "sensory.norm_in.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.norm_out.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.k_proj.weight": jax.random.normal(keys[4], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.v_proj.weight": jax.random.normal(keys[5], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        # Contextual Inter-Token Multi-Head Self-Attention (zero-initialized residual for lossless weight transfer)
        "sensory.ctx_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "sensory.q_self.weight": jax.random.normal(keys[34], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.k_self.weight": jax.random.normal(keys[35], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.v_self.weight": jax.random.normal(keys[36], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "sensory.out_self.weight": jax.random.normal(jax.random.fold_in(keys[34], 102), (s_dim, s_dim), dtype=jnp.float32) * 1e-3,

        # 2. Volumetric Core (concentric spherical shells)
        "core.shell_gains": jnp.ones(K, dtype=jnp.float32) * 0.25,
        "core.radial_mix_scale": jnp.array(0.1, dtype=jnp.float32),
        "core.shortcut_mix_scale": jnp.array(0.05, dtype=jnp.float32),
        "core.radial_in_proj.weight": jax.random.normal(keys[6], (r_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "core.radial_out_proj.weight": jax.random.normal(keys[7], (r_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "core.radial_up.weight": jax.random.normal(keys[8], (s_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.radial_up_out.weight": jax.random.normal(keys[27], (s_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.radial_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "core.w_radial_in": jax.random.normal(keys[9], (K - 1, r_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.w_radial_out": jax.random.normal(keys[10], (K - 1, r_dim, r_dim)) * (1.0 / math.sqrt(r_dim)),
        "core.shortcut_gate": jnp.zeros(T, dtype=jnp.float32),

        # 3. Premotor Motor Decoder with Affine-Tied Head
        "motor.phase_embed.weight": jax.random.normal(keys[13], (config.max_phase_steps, s_dim)) * 0.02,
        "motor.phase_scale": jnp.array(config.phase_scale, dtype=jnp.float32),
        "motor.q_proj.weight": jax.random.normal(keys[14], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.out_proj.weight": jax.random.normal(keys[15], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.resonance_norm.weight": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.shell_score": jnp.zeros(K, dtype=jnp.float32),
        "motor.shell_proj.weight": jax.random.normal(keys[16], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim)),
        "motor.shell_scale": jnp.array(0.5, dtype=jnp.float32),

        # Deep motor SwiGLU fusion (5*D -> D) with per-source gating
        "motor.input_gate": jnp.ones(5, dtype=jnp.float32),
        "motor.fused_norm.weight": jnp.ones(s_dim * 5, dtype=jnp.float32),
        "motor.swiglu.fc_gate.weight": jax.random.normal(keys[17], (s_dim * 2, s_dim * 5)) * (1.0 / math.sqrt(s_dim * 5)),
        "motor.swiglu.fc_val.weight": jax.random.normal(keys[18], (s_dim * 2, s_dim * 5)) * (1.0 / math.sqrt(s_dim * 5)),
        "motor.swiglu.fc_down.weight": jax.random.normal(keys[19], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.norm_mid.weight": jnp.ones(s_dim, dtype=jnp.float32),

        # Recurrent Plan
        "motor.plan_gate.weight": jax.random.normal(keys[21], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.plan_gate.bias": jnp.zeros(s_dim, dtype=jnp.float32),
        "motor.plan_update.weight": jax.random.normal(keys[22], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2)),
        "motor.plan_decay": jnp.array(0.85, dtype=jnp.float32),
        "motor.plan_write": jnp.array(0.15, dtype=jnp.float32),

        # Affine-Tied Emission Head
        "motor.affine_scale": jnp.ones(s_dim, dtype=jnp.float32),
        # Tri-Head Affine Scaling Parameters (Simultaneous 3-Tier Heads)
        "motor.affine_think": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.affine_act": jnp.ones(s_dim, dtype=jnp.float32),
        "motor.affine_answer": jnp.ones(s_dim, dtype=jnp.float32),
        # Temporal Output Router (Decides when to activate Think, Act, Answer)
        "motor.temporal_router.weight": jax.random.normal(keys[38], (3, s_dim)) * 0.01,
        "motor.temporal_router.bias": jnp.array([0.5, -0.8, 1.0], dtype=jnp.float32),
        "motor.temperature_scale": jnp.array(1.0, dtype=jnp.float32),
        "motor.refractory_decay": jnp.array(0.75, dtype=jnp.float32),
        "motor.refractory_strength": jnp.array(1.2, dtype=jnp.float32),

        # Persona Steering Basis & Scale
        "motor.persona_embeddings": jax.random.normal(keys[37], (4, s_dim)) * 0.05,
        "motor.persona_scale": jnp.array(0.5, dtype=jnp.float32),
    }

    # Optional per-token motor efference feedback projections (only initialized when enabled)
    if getattr(config, "use_per_token_efference", False):
        params["core.efference_gate.weight"] = jax.random.normal(keys[12], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["motor.efference_proj.weight"] = jax.random.normal(keys[23], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))

    # Optional untied vocabulary output projection
    if not getattr(config, "use_tied_embeddings", True):
        params["motor.head.weight"] = jax.random.normal(keys[39], (V, s_dim)) * (1.0 / math.sqrt(s_dim))

    # Core Spectral Readout parameters (Parseval orthonormal DCT-II decomposition)
    if getattr(config, "use_spectral_core_readout", True):
        params["motor.spectral_band_gains"] = jnp.ones(3, dtype=jnp.float32)
        params["motor.spectral_residual_gate"] = jnp.zeros(1, dtype=jnp.float32)
        params["motor.spectral_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)

    # Optional Multi-Token Prediction (MTP) auxiliary heads
    if getattr(config, "num_mtp_heads", 1) > 1:
        for m in range(1, config.num_mtp_heads):
            m_key = jax.random.fold_in(keys[40], m)
            sub_k = jax.random.split(m_key, 4)
            params[f"motor.mtp.{m}.fc_gate.weight"] = jax.random.normal(sub_k[0], (s_dim * 2, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.fc_val.weight"] = jax.random.normal(sub_k[1], (s_dim * 2, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.fc_down.weight"] = jax.random.normal(sub_k[2], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
            params[f"motor.mtp.{m}.norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"motor.mtp.{m}.affine_scale"] = jnp.ones(s_dim, dtype=jnp.float32)

    # Axonal shortcut tract weights: canonical full-rank [T, D, D] (shortcut_rank==0) or low-rank [T, D, r] + [T, r, D]
    shortcut_rank = int(getattr(config, "shortcut_rank", 0) or 0)
    if shortcut_rank > 0:
        sk_down = jax.random.fold_in(keys[11], 1)
        sk_up = jax.random.fold_in(keys[11], 2)
        params["core.shortcut_down"] = jax.random.normal(sk_down, (T, s_dim, shortcut_rank)) * (1.0 / math.sqrt(s_dim))
        params["core.shortcut_up"] = jax.random.normal(sk_up, (T, shortcut_rank, s_dim)) * (0.05 / math.sqrt(shortcut_rank))
    else:
        params["core.shortcut_weight"] = jax.random.normal(keys[11], (T, s_dim, s_dim)) * (0.05 / math.sqrt(s_dim))
    if getattr(config, "use_dynamic_mot", False):
        # Zero-initialized source-shell axonal router so resumed checkpoints start with exact Step-0 parity
        params["core.shortcut_router.weight"] = jnp.zeros((T, s_dim), dtype=jnp.float32)
    if getattr(config, "use_shortcut_fast_exit", False):
        # Conditional easy-token axonal fast-exit reflex (Shell K-1 -> inner readout):
        # zero-init probe & up-projection with conservative -2.2 bias (~10% initial blend) so middle shells never starve.
        fast_rank = shortcut_rank if shortcut_rank > 0 else min(256, max(64, s_dim // 4))
        fk_down = jax.random.fold_in(keys[11], 3)
        params["core.shortcut_fast_gate.weight"] = jnp.zeros((s_dim,), dtype=jnp.float32)
        params["core.shortcut_fast_gate.bias"] = jnp.array([-2.2], dtype=jnp.float32)
        params["core.shortcut_fast_down"] = jax.random.normal(fk_down, (s_dim, fast_rank)) * (1.0 / math.sqrt(s_dim))
        params["core.shortcut_fast_up"] = jnp.zeros((fast_rank, s_dim), dtype=jnp.float32)

    # 3D Tensorized Batched Intra-Shell SwiGLU across all K shells in parallel
    _sw_h = s_dim * max(1, int(getattr(config, "shell_swiglu_mult", 2)))
    params["core.intra_norms.weight"] = jnp.ones((K, s_dim), dtype=jnp.float32)
    params["core.intra_swiglu.w_gate"] = jax.random.normal(keys[24], (K, s_dim, _sw_h)) * (1.0 / math.sqrt(s_dim))
    params["core.intra_swiglu.w_val"] = jax.random.normal(keys[25], (K, s_dim, _sw_h)) * (1.0 / math.sqrt(s_dim))
    params["core.intra_swiglu.w_down"] = jax.random.normal(keys[26], (K, _sw_h, s_dim)) * (1.0 / math.sqrt(_sw_h))

    # Synchronous inward cascade connectors (K-1 -> 0): M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
    if getattr(config, "use_sync_inward_cascade", False) and K >= 2:
        sync_key = jax.random.fold_in(key, 1001)
        sk_g, sk_v, sk_d = jax.random.split(sync_key, 3)
        params["core.sync_inward_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
        params["core.sync_inward_phi.w_gate"] = jax.random.normal(sk_g, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_phi.w_val"] = jax.random.normal(sk_v, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_phi.w_down"] = jax.random.normal(sk_d, (K - 1, s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.sync_inward_alpha"] = jnp.full((K - 1,), 2.0, dtype=jnp.float32)
        params["core.sync_inward_beta"] = jnp.full((K - 1,), 1.0, dtype=jnp.float32)

    # Optional Subconscious Deliberation Memory Probe
    if getattr(config, "use_deliberation_probe", False):
        probe_key = jax.random.fold_in(key, 999)
        params["core.deliberation_probe.weight"] = jax.random.normal(probe_key, (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["core.deliberation_probe_norm.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
        params["core.evidence_core_gate"] = jnp.zeros(1, dtype=jnp.float32)

    # 4. Multimodal Perceptual Projections (Images, Audio, Continuous Sensors)
    if getattr(config, "enable_multimodal", False):
        v_dim = getattr(config, "visual_dim", s_dim)
        p_size = getattr(config, "image_patch_size", 16)
        params["image_stem.conv.weight"] = jax.random.normal(keys[41], (v_dim, 3, p_size, p_size)) * (1.0 / math.sqrt(3 * p_size * p_size))
        params["image_stem.norm.weight"] = jnp.ones(v_dim, dtype=jnp.float32)

        params["audio_stem.conv.weight"] = jax.random.normal(keys[42], (v_dim, 1, 400)) * (1.0 / math.sqrt(400))
        params["audio_stem.norm.weight"] = jnp.ones(v_dim, dtype=jnp.float32)
        params["video_stem.temporal_pos"] = jnp.zeros((16, v_dim), dtype=jnp.float32)

        params["perceptual.norm_in.weight"] = jnp.ones(v_dim, dtype=jnp.float32)
        params["perceptual.linear.weight"] = jax.random.normal(keys[43], (s_dim, v_dim)) * (1.0 / math.sqrt(v_dim))
        params["perceptual.swiglu.fc_gate.weight"] = jax.random.normal(keys[31], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["perceptual.swiglu.fc_val.weight"] = jax.random.normal(keys[32], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
        params["perceptual.swiglu.fc_down.weight"] = jax.random.normal(keys[33], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))
        params["perceptual.norm_out.weight"] = jnp.ones(s_dim, dtype=jnp.float32)

    num_sens_layers = getattr(config, "num_sensory_layers", 1)
    if num_sens_layers > 1:
        extra_keys = jax.random.split(keys[44], (num_sens_layers - 1) * 6)
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            k_base = idx * 6
            params[f"{pfx}norm1.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"{pfx}q_proj.weight"] = jax.random.normal(extra_keys[k_base], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}k_proj.weight"] = jax.random.normal(extra_keys[k_base + 1], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}v_proj.weight"] = jax.random.normal(extra_keys[k_base + 2], (s_dim, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}out_proj.weight"] = jax.random.normal(jax.random.fold_in(extra_keys[k_base], 103), (s_dim, s_dim), dtype=jnp.float32) * 1e-3
            params[f"{pfx}norm2.weight"] = jnp.ones(s_dim, dtype=jnp.float32)
            params[f"{pfx}swiglu.fc_gate.weight"] = jax.random.normal(extra_keys[k_base + 3], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}swiglu.fc_val.weight"] = jax.random.normal(extra_keys[k_base + 4], (s_dim * 2, s_dim)) * (1.0 / math.sqrt(s_dim))
            params[f"{pfx}swiglu.fc_down.weight"] = jax.random.normal(extra_keys[k_base + 5], (s_dim, s_dim * 2)) * (1.0 / math.sqrt(s_dim * 2))

    # 5. Dynamic Halting Gate for Adaptive Deliberation (System-2 Reasoning)
    if getattr(config, "use_adaptive_thinking", False) or getattr(config, "use_confidence_thinking", False):
        params["core.halting_gate.weight"] = jnp.zeros((1, s_dim), dtype=jnp.float32)
        params["core.halting_gate.bias"] = jnp.array([-1.5], dtype=jnp.float32)

    # 6. Laminar-specific directional transport gates (zero-initialized for exact baseline parity)
    if getattr(config, "use_laminar_transport", True):
        params["core.laminar_in_gate"] = jnp.zeros(K - 1, dtype=jnp.float32)
        params["core.laminar_out_gate"] = jnp.zeros(K - 1, dtype=jnp.float32)

    # 7. Growable Engram per-shell specialization gates (single Engram architecture;
    #    sensory encoding stays completely Engram-free — shards attach via growable_engram).
    from .growable_engram import init_engram_shell_gates
    params.update(init_engram_shell_gates(K, gate_init=-2.0))

    # 8. CerebroSpheroid V6 Pillar: H-Net Dynamic Chunking (DC) for Text, Vision & Audio
    if getattr(config, "use_hnet_dc", False):
        from .hnet_chunking import init_hnet_dc_params
        dc_key = jax.random.fold_in(key, 6001)
        params.update(init_hnet_dc_params(dc_key, s_dim, prefix="dc"))
        if getattr(config, "enable_multimodal", False):
            params.update(init_hnet_dc_params(jax.random.fold_in(key, 6002), s_dim, prefix="vis_dc"))
            params.update(init_hnet_dc_params(jax.random.fold_in(key, 6003), s_dim, prefix="aud_dc"))
            from .jepa_loss import init_jepa_predictor_params
            params.update(init_jepa_predictor_params(jax.random.fold_in(key, 6004), s_dim))

    # 9. CerebroSpheroid V6 Pillar: Elastic Latent Recurrence (Loop-Budget Conditioning)
    if getattr(config, "use_loop_conditioning", False):
        from .elastic_recurrence import init_loop_conditioning_params
        loop_key = jax.random.fold_in(key, 6002)
        params.update(
            init_loop_conditioning_params(
                loop_key,
                num_shells=K,
                surface_dim=s_dim,
                max_loop_budget=int(getattr(config, "max_loop_budget", 8)),
                loop_cond_dim=int(getattr(config, "loop_cond_dim", 256)),
                adapter_rank=int(getattr(config, "loop_adapter_rank", 32)),
            )
        )

    # 10. CerebroSpheroid V6 Pillar: Dual-Pathway Selective Book-Attention (DP-SBA)
    if getattr(config, "use_dp_sba", False):
        from .dp_sba import init_dp_sba_params
        sba_key = jax.random.fold_in(key, 6003)
        params.update(
            init_dp_sba_params(
                sba_key,
                surface_dim=s_dim,
                num_heads=int(getattr(config, "num_heads", 8)),
            )
        )

    # 11. CerebroSpheroid V6 Pillar: Gated Bidirectional Input -> KV -> Output Attention
    if getattr(config, "use_gated_bidirectional_kv", False):
        from .gated_kv_attention import init_gated_kv_params
        kv_bi_key = jax.random.fold_in(key, 6004)
        params.update(
            init_gated_kv_params(
                kv_bi_key,
                surface_dim=s_dim,
                num_heads=int(getattr(config, "num_heads", 8)),
                bi_gate_init=float(getattr(config, "bi_gate_init", -2.0)),
            )
        )

    # 12. CerebroSpheroid V6 Pillar: Learnable Strictly Outward-Only Axonal Tracts (src < dst)
    if getattr(config, "use_learnable_tracts", False):
        from .learnable_tracts import init_learnable_tract_params
        tract_key = jax.random.fold_in(key, 6005)
        params.update(
            init_learnable_tract_params(
                tract_key,
                num_shells=K,
                num_tracts=T,
                surface_dim=s_dim,
                rank=int(getattr(config, "shortcut_rank", 0) or 0),
            )
        )

    # V6 strictly uses outward-only (src < dst) axonal tracts — zero bidirectional/inward bypasses.
    src_idx, dst_idx = generate_small_world_indices(K, T, bidirectional=False, max_span=0, outward_only=True)
    buffers = (src_idx, dst_idx)
    return params, buffers


def encode_image_stem(
    params: Dict[str, jnp.ndarray],
    images: jnp.ndarray,
    patch_size: int = 16,
) -> jnp.ndarray:
    """
    2D Convolutional Patchify Stem:
    images: [B, 3, H, W] -> [B, P, visual_dim]
    """
    w_conv = params["image_stem.conv.weight"]  # [v_dim, 3, p_size, p_size] (OIHW)
    out = lax.conv_general_dilated(
        lhs=images.astype(w_conv.dtype),
        rhs=w_conv,
        window_strides=(patch_size, patch_size),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )
    B, C, H, W = out.shape
    h = out.reshape(B, C, H * W).swapaxes(1, 2)  # [B, P, v_dim]
    return rms_norm(h, params["image_stem.norm.weight"])


def encode_audio_stem(
    params: Dict[str, jnp.ndarray],
    audio: jnp.ndarray,
    kernel_size: int = 400,
    stride: int = 160,
) -> jnp.ndarray:
    """
    1D Convolutional Acoustic Stem:
    audio: [B, T_samples] or [B, 1, T_samples] -> [B, T_frames, audio_dim]
    """
    if audio.ndim == 2:
        audio = audio[:, None, :]  # [B, 1, T]
    w_conv = params["audio_stem.conv.weight"]  # [audio_dim, 1, kernel_size] (OIW)
    pad = kernel_size // 2
    out = lax.conv_general_dilated(
        lhs=audio.astype(w_conv.dtype),
        rhs=w_conv,
        window_strides=(stride,),
        padding=[(pad, pad)],
        dimension_numbers=("NCW", "OIW", "NCW"),
    )
    h = out.swapaxes(1, 2)  # [B, T_frames, audio_dim]
    return rms_norm(h, params["audio_stem.norm.weight"])


def encode_video_stem(
    params: Dict[str, jnp.ndarray],
    video: jnp.ndarray,
    patch_size: int = 16,
) -> jnp.ndarray:
    """
    Video Frame Patchify Stem with learned temporal frame position embeddings:
    video: [B, T_frames, 3, H, W] -> [B, T_frames * P_per_frame, visual_dim]
    """
    B, T_f, C, H, W = video.shape
    flat = video.reshape(B * T_f, C, H, W)
    toks = encode_image_stem(params, flat, patch_size=patch_size)  # [B*T_f, P, v_dim]
    P, D_v = toks.shape[1], toks.shape[2]
    toks_btpd = toks.reshape(B, T_f, P, D_v)
    if "video_stem.temporal_pos" in params:
        max_f = params["video_stem.temporal_pos"].shape[0]
        f_idx = jnp.minimum(jnp.arange(T_f, dtype=jnp.int32), max_f - 1)
        t_pos = params["video_stem.temporal_pos"][f_idx].astype(toks_btpd.dtype)  # [T_f, D_v]
        toks_btpd = toks_btpd + t_pos[None, :, None, :]
    return toks_btpd.reshape(B, T_f * P, D_v)


def v6_full_forward_jax(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    token_ids: jnp.ndarray,
    config: ModelConfigV6,
    *,
    images: Optional[jnp.ndarray] = None,
    audio: Optional[jnp.ndarray] = None,
    video: Optional[jnp.ndarray] = None,
    valid_mask: Optional[jnp.ndarray] = None,
    loop_budget: Optional[int] = None,
    loop_budget_dynamic: Optional[jnp.ndarray] = None,
    is_training: bool = True,
    max_chunks: Optional[int] = None,
    prefix_len: Optional[int] = None,
    prefix_len_dynamic: Optional[jnp.ndarray] = None,
    use_remat: Optional[bool] = None,
    engram_specs: Optional[Any] = None,
    engram_shell_target_frac: float = 0.10,
    engram_fast_dc_hash: bool = False,
    jepa_key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Native end-to-end CerebroSpheroid V6 forward pass uniting all pillars:

    1. Byte embedding (`vocab_size=288`)
    2. H-Net Dynamic Byte Chunking (`dc.*`) -> static `[B, C_max, D]` chunks + `dc_ratio_loss`
    3. Optional trimodal/video stem fusion (`image_stem.*`, `audio_stem.*`, `encode_video_stem`)
    4. Unified Causal Sensory Encoder (`is_causal=True`)
    5. Concentric Spheroid Core (`0..K-1`, 100% unlocked) with:
       - Elastic Latent Recurrence + Pass Specialization (`loop.*`, `C in 1..8`)
       - DP-SBA Paged KV Book + Pathway 2 open-book verification (`sba.*`)
    6. Symmetric H-Net De-Chunking back to `[B, L, D]`
    7. Affine-tied motor logits `[B, L, vocab_size]`
    """
    bsz, seq_len = token_ids.shape
    st_dtype = params["sensory.embedding.weight"].dtype
    if valid_mask is None:
        pad_id = 256 if config.vocab_size <= 512 else 0
        valid_mask = (token_ids != pad_id).astype(jnp.float32)

    # 1. Byte-level embedding lookup
    byte_emb = params["sensory.embedding.weight"][token_ids]  # [B, L, D]

    # 2. H-Net Dynamic Byte Chunking (DC)
    use_dc = bool(getattr(config, "use_hnet_dc", False)) and ("dc.down_proj.weight" in params)
    if use_dc:
        from .hnet_chunking import dechunk_to_bytes_jax, encode_bytes_to_chunks_jax
        c_emb, c_mask, c_ids, b_probs, _b_ste, dc_aux = encode_bytes_to_chunks_jax(
            params,
            byte_emb,
            valid_mask=valid_mask,
            max_chunks=max_chunks,
            max_patch_len=int(getattr(config, "dc_max_patch_len", 0)),
            target_ratio=float(getattr(config, "dc_target_ratio", 8.0)),
            threshold=float(getattr(config, "dc_boundary_threshold", 0.5)),
        )
        dc_ratio_loss = dc_aux["dc_ratio_loss"]
        obs_ratio = dc_aux["observed_compression_ratio"]
    else:
        c_emb = byte_emb
        c_mask = valid_mask
        c_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
        b_probs = jnp.ones((bsz, seq_len), dtype=jnp.float32)
        dc_ratio_loss = jnp.array(0.0, dtype=jnp.float32)
        obs_ratio = jnp.array(1.0, dtype=jnp.float32)

    # 3. Optional Vision / Audio / Video stem fusion via project_perceptual + H-Net DC
    prefix_parts: List[jnp.ndarray] = []
    prefix_masks: List[jnp.ndarray] = []
    vis_dc_ratio_loss = jnp.array(0.0, dtype=jnp.float32)
    vis_obs_ratio = jnp.array(1.0, dtype=jnp.float32)
    aud_dc_ratio_loss = jnp.array(0.0, dtype=jnp.float32)
    aud_obs_ratio = jnp.array(1.0, dtype=jnp.float32)
    jepa_loss = jnp.array(0.0, dtype=jnp.float32)
    _use_jepa = is_training and ("jepa.pred_proj1.weight" in params)
    _jepa_base_key = jepa_key if jepa_key is not None else jax.random.PRNGKey(6004)
    _dc_max_patch = int(getattr(config, "dc_max_patch_len", 0))
    _dc_target_r = float(getattr(config, "dc_target_ratio", 8.0))
    _dc_thresh = float(getattr(config, "dc_boundary_threshold", 0.5))
    if getattr(config, "enable_multimodal", False) and ("perceptual.linear.weight" in params):
        if _use_jepa:
            from .jepa_loss import compute_jepa_latent_loss_jax
        if images is not None and "image_stem.conv.weight" in params:
            vis_toks = project_perceptual(params, encode_image_stem(params, images, patch_size=int(getattr(config, "image_patch_size", 16))))
            if use_dc and ("vis_dc.down_proj.weight" in params) and vis_toks.shape[1] > 1:
                vis_toks, vis_mask, _, _, _, vis_dc_aux = encode_bytes_to_chunks_jax(
                    params,
                    vis_toks.astype(c_emb.dtype),
                    max_chunks=(min((vis_toks.shape[1] + 1) // 2, int(max_chunks)) if max_chunks is not None else None),
                    max_patch_len=_dc_max_patch,
                    target_ratio=_dc_target_r,
                    threshold=_dc_thresh,
                    prefix="vis_dc",
                )
                vis_dc_ratio_loss = vis_dc_aux["dc_ratio_loss"]
                vis_obs_ratio = vis_dc_aux["observed_compression_ratio"]
            else:
                vis_mask = jnp.ones((bsz, vis_toks.shape[1]), dtype=jnp.float32)
            if _use_jepa:
                jepa_loss = jepa_loss + compute_jepa_latent_loss_jax(
                    params, vis_toks, jax.random.fold_in(_jepa_base_key, 1), valid_mask=vis_mask
                )
            prefix_parts.append(vis_toks)
            prefix_masks.append(vis_mask)
        if audio is not None and "audio_stem.conv.weight" in params:
            aud_toks = project_perceptual(params, encode_audio_stem(params, audio))
            if use_dc and ("aud_dc.down_proj.weight" in params) and aud_toks.shape[1] > 1:
                aud_toks, aud_mask, _, _, _, aud_dc_aux = encode_bytes_to_chunks_jax(
                    params,
                    aud_toks.astype(c_emb.dtype),
                    max_chunks=(min((aud_toks.shape[1] + 1) // 2, int(max_chunks)) if max_chunks is not None else None),
                    max_patch_len=_dc_max_patch,
                    target_ratio=_dc_target_r,
                    threshold=_dc_thresh,
                    prefix="aud_dc",
                )
                aud_dc_ratio_loss = aud_dc_aux["dc_ratio_loss"]
                aud_obs_ratio = aud_dc_aux["observed_compression_ratio"]
            else:
                aud_mask = jnp.ones((bsz, aud_toks.shape[1]), dtype=jnp.float32)
            if _use_jepa:
                jepa_loss = jepa_loss + compute_jepa_latent_loss_jax(
                    params, aud_toks, jax.random.fold_in(_jepa_base_key, 2), valid_mask=aud_mask
                )
            prefix_parts.append(aud_toks)
            prefix_masks.append(aud_mask)
        if video is not None and "image_stem.conv.weight" in params:
            vid_toks = project_perceptual(params, encode_video_stem(params, video, patch_size=int(getattr(config, "image_patch_size", 16))))
            if use_dc and ("vis_dc.down_proj.weight" in params) and vid_toks.shape[1] > 1:
                vid_toks, vid_mask, _, _, _, vid_dc_aux = encode_bytes_to_chunks_jax(
                    params,
                    vid_toks.astype(c_emb.dtype),
                    max_chunks=(min((vid_toks.shape[1] + 1) // 2, int(max_chunks)) if max_chunks is not None else None),
                    max_patch_len=_dc_max_patch,
                    target_ratio=_dc_target_r,
                    threshold=_dc_thresh,
                    prefix="vis_dc",
                )
                vis_dc_ratio_loss = vis_dc_ratio_loss + vid_dc_aux["dc_ratio_loss"]
                vis_obs_ratio = vid_dc_aux["observed_compression_ratio"]
            else:
                vid_mask = jnp.ones((bsz, vid_toks.shape[1]), dtype=jnp.float32)
            prefix_parts.append(vid_toks)
            prefix_masks.append(vid_mask)

    dc_ratio_loss = dc_ratio_loss + vis_dc_ratio_loss + aud_dc_ratio_loss

    if prefix_parts:
        mm_prefix = jnp.concatenate(prefix_parts, axis=1)
        mm_len = mm_prefix.shape[1]
        enc_in = jnp.concatenate([mm_prefix.astype(c_emb.dtype), c_emb], axis=1)
        mm_mask = jnp.concatenate(prefix_masks, axis=1)
        enc_mask = jnp.concatenate([mm_mask, c_mask], axis=1)
    else:
        mm_len = 0
        enc_in = c_emb
        enc_mask = c_mask

    # 4. Unified Causal Sensory Encoder (always is_causal=True in V6)
    attn_mask = (enc_mask > 0.5)[:, None, None, :]
    sensory_flux, sensory_kv = encode_sensory(
        params,
        enc_in,
        config=config,
        attn_mask=attn_mask,
        is_causal=True,
    )
    chunk_flux = sensory_flux[:, mm_len:, :]  # [B, C_max, D]

    # 5. Strictly Causal Per-Position Concentric Spheroid Core (ALL K shells unlocked)
    #    Uses sharp per-token chunk_flux[t] (no cumulative-mean blurring, zero future leak!).
    _use_dyn_budget = loop_budget_dynamic is not None
    _max_budget = max(int(b) for b in getattr(config, "loop_budget_choices", (int(getattr(config, "max_thinking_cycles", 8)),)))
    eff_budget = int(loop_budget) if loop_budget is not None else int(getattr(config, "thinking_cycles", 2))
    _eff_budget_out = jnp.asarray(loop_budget_dynamic, dtype=jnp.int32) if _use_dyn_budget else jnp.array(eff_budget, dtype=jnp.int32)
    _c_len = chunk_flux.shape[1]
    init_state = jnp.broadcast_to(
        chunk_flux.reshape(bsz * _c_len, 1, config.surface_dim),
        (bsz * _c_len, config.num_shells, config.surface_dim),
    ).astype(st_dtype)
    # 5a. Growable Engram Shell Access (ONLY Engram in V6; sensory encoding is Engram-free).
    #     Single O(1) lookup broadcast to all K unlocked shells with learned per-shell gates
    #     so ~10% specialize as lookup readers while the rest operate on their outputs.
    _eg_sparsity_loss = jnp.array(0.0, dtype=jnp.float32)
    _eg_shell_gates = jax.nn.sigmoid(
        params.get("gengram.shell_gate_logits", jnp.full((config.num_shells,), -2.0, dtype=jnp.float32)).astype(jnp.float32)
    )
    _eg_last_idx = jnp.zeros((bsz, token_ids.shape[1]), dtype=jnp.int32)
    if engram_specs and ("gengram.s0.table" in params):
        from .growable_engram import (
            apply_growable_engram_to_shells_jax,
            lookup_growable_engram_jax,
        )
        _eg_specs_list = list(engram_specs)
        _eg_raw, _eg_aux = lookup_growable_engram_jax(
            params,
            token_ids,
            _eg_specs_list,
            chunk_boundaries=(_b_ste if use_dc else None),
            fast_dc_hash=engram_fast_dc_hash,
        )  # [B, L, D]
        _eg_last_idx = _eg_aux[f"s{_eg_specs_list[-1].shard_id}_idx"]
        if _eg_raw.shape[1] == _c_len:
            _eg_aligned = _eg_raw
        else:
            # Strictly causal position mapping (every chunk c reads only bytes <= c * L / C_len)
            _src_l = _eg_raw.shape[1]
            _c_idx = jnp.clip((jnp.arange(_c_len, dtype=jnp.int32) * _src_l) // _c_len, 0, _src_l - 1)
            _eg_aligned = _eg_raw[:, _c_idx, :]
        init_state_4d, _eg_sparsity_loss, _eg_shell_gates = apply_growable_engram_to_shells_jax(
            params,
            init_state.reshape(bsz, _c_len, config.num_shells, config.surface_dim),
            _eg_aligned,
            target_frac=engram_shell_target_frac,
        )
        init_state = init_state_4d.reshape(bsz * _c_len, config.num_shells, config.surface_dim).astype(st_dtype)
    _auto_remat = bool(is_training and _c_len >= 64) if use_remat is None else bool(use_remat)
    core_state, ponder_cost, energy_loss = deliberate_cycles_jax(
        params,
        init_state,
        buffers,
        config=config,
        is_training=is_training,
        sensory_kv=None,
        return_energy=True,
        use_remat=_auto_remat,
        total_cycles_override=(None if _use_dyn_budget else eff_budget),
        total_cycles_dynamic=(_eff_budget_out if _use_dyn_budget else None),
        max_cycles_dynamic=(_max_budget if _use_dyn_budget else None),
    )
    # Prevent exponential ~1.9x^C RMS blowup across C=1..8 before tract recirculation & readout
    _init_rms = jnp.sqrt(jnp.mean(jnp.square(init_state.astype(jnp.float32)), axis=(1, 2), keepdims=True) + 1e-8)
    _core_rms = jnp.sqrt(jnp.mean(jnp.square(core_state.astype(jnp.float32)), axis=(1, 2), keepdims=True) + 1e-8)
    core_state = (core_state.astype(jnp.float32) * jnp.minimum(1.0, (1.5 * _init_rms) / _core_rms)).astype(st_dtype)
    # Learnable strictly outward-only axonal tract loop recirculation (zero 0->K-1 wraparound)
    if bool(getattr(config, "use_learnable_tracts", False)) and ("tract.src_logits" in params):
        from .learnable_tracts import learnable_tract_loop_step_jax
        _tract_only = bool(getattr(config, "use_tract_only_loop", True))
        core_state, _ = learnable_tract_loop_step_jax(
            params,
            core_state,
            num_cycles=(_eff_budget_out if (_use_dyn_budget and _tract_only) else (eff_budget if _tract_only else 1)),
            max_cycles=(_max_budget if (_use_dyn_budget and _tract_only) else None),
            temperature=float(getattr(config, "tract_temperature", 1.0)),
            mix_max=float(getattr(config, "shortcut_mix_max", 0.20)),
        )
    core_state = core_state.reshape(bsz, _c_len, config.num_shells, config.surface_dim)
    # Multi-shell readout summary fused per-position (all K shells contribute, zero future leak)
    shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32))  # [K]
    shell_summary = jnp.einsum(
        "k,btkd->btd",
        shell_weights.astype(core_state.dtype),
        core_state,
        preferred_element_type=jnp.float32,
    ).astype(chunk_flux.dtype)
    _core_scale = params.get("motor.shell_scale", jnp.array(0.5, dtype=jnp.float32)).astype(chunk_flux.dtype)
    chunk_out = chunk_flux + _core_scale * shell_summary

    # Optional Gated Bidirectional Input -> KV -> Output builder on prefix_len
    if (
        prefix_len_dynamic is not None
        and bool(getattr(config, "use_gated_bidirectional_kv", False))
        and ("kv_bi.gate_logits" in params)
    ):
        from .gated_kv_attention import gated_prefix_self_attn_jax
        _p_dyn = jnp.asarray(prefix_len_dynamic, dtype=jnp.int32)
        _num_h_kv = int(getattr(config, "num_heads", 8))
        chunk_out = lax.cond(
            (_p_dyn > 0) & (_p_dyn < _c_len),
            lambda x: gated_prefix_self_attn_jax(params, x, num_heads=_num_h_kv, prefix_len=_p_dyn),
            lambda x: x,
            chunk_out,
        )
    elif (
        prefix_len is not None
        and 0 < int(prefix_len) < _c_len
        and bool(getattr(config, "use_gated_bidirectional_kv", False))
        and ("kv_bi.gate_logits" in params)
    ):
        from .gated_kv_attention import gated_input_to_kv_jax, kv_to_output_causal_jax
        _p_len = int(prefix_len)
        _num_h_kv = int(getattr(config, "num_heads", 8))
        _in_h, _k_bank, _v_bank = gated_input_to_kv_jax(params, chunk_out[:, :_p_len, :], num_heads=_num_h_kv)
        _out_h = kv_to_output_causal_jax(params, chunk_out[:, _p_len:, :], _k_bank, _v_bank, num_heads=_num_h_kv)
        chunk_out = jnp.concatenate([_in_h, _out_h], axis=1)

    # Strictly causal per-position DP-SBA verification residual (j <= t only; live sba.* grads)
    if bool(getattr(config, "use_dp_sba", False)) and ("sba.q_proj.weight" in params):
        _s_k, _s_v = sensory_kv
        _s_len = _s_k.shape[2]
        _num_h = _s_k.shape[1]
        _h_dim = _s_k.shape[3]
        _q_sba = jnp.einsum("btd,df->btf", chunk_out, params["sba.q_proj.weight"].astype(chunk_out.dtype))
        _q_sba = _q_sba.reshape(bsz, _c_len, _num_h, _h_dim).swapaxes(1, 2)  # [B, H, C, Dh]
        _s_logits = jnp.einsum("bhqd,bhkd->bhqk", _q_sba, _s_k.astype(_q_sba.dtype), preferred_element_type=jnp.float32) / math.sqrt(float(_h_dim))
        # Causal mask: chunk query i sees multimodal prefix (0..mm_len-1) + past/current chunks (<= mm_len + i)
        _qi = jnp.arange(_c_len, dtype=jnp.int32)[:, None] + mm_len
        _kj = jnp.arange(_s_len, dtype=jnp.int32)[None, :]
        _s_logits = jnp.where((_kj <= _qi)[None, None, :, :], _s_logits, -1e9)
        _s_attn = jax.nn.softmax(_s_logits, axis=-1)
        _s_ctx = jnp.einsum("bhqk,bhkd->bhqd", _s_attn.astype(_s_v.dtype), _s_v, preferred_element_type=jnp.float32)
        _s_ctx = _s_ctx.swapaxes(1, 2).reshape(bsz, _c_len, config.surface_dim).astype(chunk_out.dtype)
        _s_out = jnp.einsum("btd,df->btf", _s_ctx, params["sba.o_proj.weight"].astype(chunk_out.dtype))
        _s_gate = jax.nn.sigmoid(params["sba.verify_gate"]).astype(chunk_out.dtype)
        chunk_out = chunk_out + _s_gate * _s_out

    # 6. Symmetric H-Net De-Chunking back to byte positions (causal_shift=True -> ZERO future leak!)
    if use_dc:
        byte_hidden = dechunk_to_bytes_jax(params, chunk_out, c_ids, byte_emb, b_probs, causal_shift=True)
    else:
        byte_hidden = chunk_out

    # 7. Affine-tied motor logits
    byte_norm = rms_norm(byte_hidden, params["sensory.norm_out.weight"])
    if getattr(config, "use_tied_embeddings", True) or ("motor.head.weight" not in params):
        logits = jnp.matmul(byte_norm, params["sensory.embedding.weight"].T)
    else:
        logits = jnp.matmul(byte_norm, params["motor.head.weight"].T)

    _tract_div_loss = jnp.array(0.0, dtype=jnp.float32)
    if bool(getattr(config, "use_learnable_tracts", False)) and ("tract.src_logits" in params):
        from .learnable_tracts import compute_tract_endpoint_diversity_loss_jax
        _tract_div_loss = compute_tract_endpoint_diversity_loss_jax(
            params, temperature=float(getattr(config, "tract_temperature", 1.0))
        )

    aux = {
        "dc_ratio_loss": dc_ratio_loss,
        "observed_compression_ratio": obs_ratio,
        "vis_dc_ratio_loss": vis_dc_ratio_loss,
        "vis_compression_ratio": vis_obs_ratio,
        "aud_dc_ratio_loss": aud_dc_ratio_loss,
        "aud_compression_ratio": aud_obs_ratio,
        "jepa_loss": jepa_loss,
        "ponder_cost": ponder_cost,
        "energy_loss": energy_loss,
        "shell_balance_loss": _compute_shell_balance_loss(params, config),
        "tract_diversity_loss": _tract_div_loss,
        "engram_shell_sparsity_loss": _eg_sparsity_loss,
        "engram_shell_gates": _eg_shell_gates,
        "engram_last_idx": _eg_last_idx,
        "loop_budget": _eff_budget_out,
    }
    return logits, aux


def project_perceptual(
    params: Dict[str, jnp.ndarray],
    perceptual_flux: jnp.ndarray,
) -> jnp.ndarray:
    """
    Projects raw perceptual tokens [B, P_total, v_dim] into surface_dim space:
    RMSNorm(v_dim) -> Linear(v_dim, s_dim) -> SwiGLU(s_dim) -> RMSNorm(s_dim)
    """
    h = rms_norm(perceptual_flux, params["perceptual.norm_in.weight"])
    w_lin = params["perceptual.linear.weight"]
    h_lin = jnp.matmul(h.astype(w_lin.dtype), w_lin.T)
    h_swiglu = swiglu(
        h_lin,
        params["perceptual.swiglu.fc_gate.weight"],
        params["perceptual.swiglu.fc_val.weight"],
        params["perceptual.swiglu.fc_down.weight"],
    )
    return rms_norm(h_swiglu, params["perceptual.norm_out.weight"])


def _chunked_mha_jax(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    attn_mask: Optional[jnp.ndarray] = None,
    is_causal: bool = False,
    query_pos_offset: Union[int, jnp.ndarray] = 0,
    top_k_res: int = 0,
    chunk_size: int = 512,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
) -> jnp.ndarray:
    """Memory-bounded multi-head attention with XLA fused dot_product_attention fast path and 2D GSPMD sharding."""
    if mesh is not None:
        q = constrain_sharding(q, ("fsdp", "mp", None, None), mesh)
        k = constrain_sharding(k, ("fsdp", "mp", None, None), mesh)
        v = constrain_sharding(v, ("fsdp", "mp", None, None), mesh)
    B, H, Q_len, Dh = q.shape
    K_len = k.shape[2]
    can_use_dpa_mask = (attn_mask is None) or _DPA_SUPPORTS_MASK
    is_std_causal_or_bi = (not is_causal) or (
        isinstance(query_pos_offset, int) and query_pos_offset == 0 and Q_len == K_len
    )
    # Keep offset-causal explicit-mask DPA restricted to short aligned sequences (<= 1024);
    # for long/offset sequences (e.g. SFT Q=1792, K=2048 or shifted pretrain Q=2048, K=2049),
    # left-pad Q by query_pos_offset (and right-pad to 128 when needed) so dot_product_attention
    # runs natively with is_causal=True and ZERO 4D bool masks on TPU FlashAttention!
    max_offset_dpa_len = 1024
    is_left_pad_causal_dpa = (
        is_causal
        and (not is_std_causal_or_bi)
        and isinstance(query_pos_offset, int)
        and (query_pos_offset > 0)
        and (K_len == query_pos_offset + Q_len)
        and (K_len >= 128 or K_len > max_offset_dpa_len)
    )
    is_offset_causal_dpa = (
        is_causal
        and _DPA_SUPPORTS_MASK
        and (not is_std_causal_or_bi)
        and (not is_left_pad_causal_dpa)
        and Q_len <= max_offset_dpa_len
        and K_len <= max_offset_dpa_len
        and (K_len % 8 == 0 or K_len <= 256)
    )
    is_tpu_backend = False
    try:
        is_tpu_backend = jax.default_backend() == "tpu"
    except Exception:
        is_tpu_backend = False

    can_use_tpu_flash = (
        is_tpu_backend
        and (_tpu_flash_attention is not None)
        and (os.environ.get("CEREBRO_DISABLE_TPU_FLASH_ATTN", "0") != "1")
        and (top_k_res == 0)
        and (Dh % 128 == 0)
        and (is_std_causal_or_bi or is_left_pad_causal_dpa)
        and (
            attn_mask is None
            or (attn_mask.ndim == 4 and attn_mask.shape[1] == 1 and attn_mask.shape[2] == 1)
        )
        and _is_tpu_flash_attention_supported()
    )
    if can_use_tpu_flash:
        eff_q_len = (int(query_pos_offset) + Q_len + ((128 - (K_len % 128)) % 128 if K_len >= 128 else 0)) if is_left_pad_causal_dpa else Q_len
        eff_k_len = (K_len + ((128 - (K_len % 128)) % 128 if K_len >= 128 else 0)) if is_left_pad_causal_dpa else K_len
        if (eff_q_len % 128 != 0) or (eff_k_len % 128 != 0):
            can_use_tpu_flash = False
        elif mesh is not None:
            if _SHARD_MAP is None or _PartitionSpec is None:
                can_use_tpu_flash = False
            else:
                _fsdp_sz, _mp_sz = get_mesh_axis_sizes(mesh)
                if (B % max(1, _fsdp_sz) != 0) or (H % max(1, _mp_sz) != 0):
                    can_use_tpu_flash = False

    if can_use_tpu_flash:
        sm_scale = 1.0 / math.sqrt(Dh)
        if is_left_pad_causal_dpa:
            q_off = int(query_pos_offset)
            pad_tail = (128 - (K_len % 128)) % 128 if K_len >= 128 else 0
            q_parts = [jnp.zeros((B, H, q_off, Dh), dtype=q.dtype), q]
            if pad_tail > 0:
                q_parts.append(jnp.zeros((B, H, pad_tail, Dh), dtype=q.dtype))
            q_fa = jnp.concatenate(q_parts, axis=2)
            k_fa = jnp.concatenate([k, jnp.zeros((B, H, pad_tail, Dh), dtype=k.dtype)], axis=2) if pad_tail > 0 else k
            v_fa = jnp.concatenate([v, jnp.zeros((B, H, pad_tail, Dh), dtype=v.dtype)], axis=2) if pad_tail > 0 else v
            causal_fa = True
        else:
            pad_tail = 0
            q_off = 0
            q_fa, k_fa, v_fa = q, k, v
            causal_fa = bool(is_causal)

        if attn_mask is not None or pad_tail > 0:
            if attn_mask is not None:
                m_kv = attn_mask[:, 0, 0, :].astype(jnp.bool_)
                if m_kv.shape[0] == 1 and B > 1:
                    m_kv = jnp.broadcast_to(m_kv, (B, K_len))
            else:
                m_kv = jnp.ones((B, K_len), dtype=jnp.bool_)
            if pad_tail > 0:
                m_kv = jnp.concatenate([m_kv, jnp.zeros((B, pad_tail), dtype=jnp.bool_)], axis=1)
            q_seg = jnp.ones((B, q_fa.shape[2]), dtype=jnp.int32)
            if pad_tail > 0:
                q_valid = jnp.arange(q_fa.shape[2], dtype=jnp.int32) < (q_off + Q_len)
                q_seg = jnp.where(q_valid[None, :], q_seg, jnp.int32(2))
            kv_seg = jnp.where(m_kv, jnp.int32(1), jnp.int32(0))
        else:
            q_seg = None
            kv_seg = None

        def _call_flash(q_in, k_in, v_in, q_s, kv_s):
            seg = _tpu_flash_attention.SegmentIds(q=q_s, kv=kv_s) if (q_s is not None and kv_s is not None) else None
            return _tpu_flash_attention.flash_attention(
                q_in,
                k_in,
                v_in,
                segment_ids=seg,
                causal=causal_fa,
                sm_scale=sm_scale,
            )

        if mesh is not None:
            _fsdp_sz, _mp_sz = get_mesh_axis_sizes(mesh)
            _mesh_shape = getattr(mesh, "shape", {}) or {}
            _fsdp_sz = max(1, int(_fsdp_sz), int(_mesh_shape.get("fsdp", 1)))
            _mp_sz = max(1, int(_mp_sz), int(_mesh_shape.get("mp", 1)))
            _can_shard_fa = (
                (_SHARD_MAP is not None)
                and (_PartitionSpec is not None)
                and (q_fa.shape[0] >= _fsdp_sz)
                and (q_fa.shape[0] % _fsdp_sz == 0)
                and (q_fa.shape[1] >= _mp_sz)
                and (q_fa.shape[1] % _mp_sz == 0)
                and (q_seg is None or (q_seg.shape[0] % _fsdp_sz == 0))
                and (kv_seg is None or (kv_seg.shape[0] % _fsdp_sz == 0))
            )
            if not _can_shard_fa:
                can_use_tpu_flash = False
            else:
                _qkv_spec = _PartitionSpec("fsdp", "mp", None, None)
                _seg_spec = _PartitionSpec("fsdp", None) if (q_seg is not None) else None
                if q_seg is not None:
                    _sm_fn = _SHARD_MAP(
                        _call_flash,
                        mesh=mesh,
                        in_specs=(_qkv_spec, _qkv_spec, _qkv_spec, _seg_spec, _seg_spec),
                        out_specs=_qkv_spec,
                        check_vma=False,
                    )
                    out_fa = _sm_fn(q_fa, k_fa, v_fa, q_seg, kv_seg)
                else:
                    _sm_fn = _SHARD_MAP(
                        lambda qi, ki, vi: _call_flash(qi, ki, vi, None, None),
                        mesh=mesh,
                        in_specs=(_qkv_spec, _qkv_spec, _qkv_spec),
                        out_specs=_qkv_spec,
                        check_vma=False,
                    )
                    out_fa = _sm_fn(q_fa, k_fa, v_fa)
        else:
            out_fa = _call_flash(q_fa, k_fa, v_fa, q_seg, kv_seg)

        if can_use_tpu_flash:
            if is_left_pad_causal_dpa:
                out_fa = out_fa[:, :, q_off : q_off + Q_len, :]
            out_bthd = jnp.swapaxes(out_fa, 1, 2)
            out_flat = out_bthd.reshape(B, Q_len, H * Dh)
            return constrain_sharding(out_flat, ("fsdp", None, "mp"), mesh)

    if top_k_res == 0 and hasattr(jax.nn, "dot_product_attention") and can_use_dpa_mask and (is_std_causal_or_bi or is_left_pad_causal_dpa or is_offset_causal_dpa):
        q_bthd = jnp.swapaxes(q, 1, 2)
        k_bthd = jnp.swapaxes(k, 1, 2)
        v_bthd = jnp.swapaxes(v, 1, 2)
        # FlashAttention already uses O(N) custom VJP HBM; only checkpoint huge long-context calls.
        _remat_dpa = bool(use_remat and (B * max(Q_len, K_len) > 65536))
        if is_std_causal_or_bi:
            def _run_std_dpa(qb, kb, vb):
                dpa_kwargs: Dict[str, Any] = {"is_causal": is_causal}
                if attn_mask is not None:
                    dpa_kwargs["mask"] = attn_mask.astype(jnp.bool_)
                return jax.nn.dot_product_attention(qb, kb, vb, **dpa_kwargs)

            out_bthd = (jax.checkpoint(_run_std_dpa) if _remat_dpa else _run_std_dpa)(q_bthd, k_bthd, v_bthd)
        elif is_left_pad_causal_dpa:
            q_off = int(query_pos_offset)
            pad_tail = (128 - (K_len % 128)) % 128 if K_len >= 128 else 0
            q_pad = jnp.concatenate(
                [
                    jnp.zeros((B, q_off, H, Dh), dtype=q_bthd.dtype),
                    q_bthd,
                    jnp.zeros((B, pad_tail, H, Dh), dtype=q_bthd.dtype),
                ],
                axis=1,
            ) if pad_tail > 0 else jnp.concatenate([jnp.zeros((B, q_off, H, Dh), dtype=q_bthd.dtype), q_bthd], axis=1)
            k_pad = jnp.concatenate([k_bthd, jnp.zeros((B, pad_tail, H, Dh), dtype=k_bthd.dtype)], axis=1) if pad_tail > 0 else k_bthd
            v_pad = jnp.concatenate([v_bthd, jnp.zeros((B, pad_tail, H, Dh), dtype=v_bthd.dtype)], axis=1) if pad_tail > 0 else v_bthd
            if attn_mask is not None:
                m_base = attn_mask.astype(jnp.bool_)
                m_pad = (
                    jnp.concatenate([m_base, jnp.zeros((m_base.shape[0], 1, 1, pad_tail), dtype=jnp.bool_)], axis=-1)
                    if pad_tail > 0
                    else m_base
                )
            else:
                m_pad = None

            def _run_left_pad_dpa(qb, kb, vb):
                dpa_kwargs: Dict[str, Any] = {"is_causal": True}
                if m_pad is not None:
                    dpa_kwargs["mask"] = m_pad
                return jax.nn.dot_product_attention(qb, kb, vb, **dpa_kwargs)

            out_full = (jax.checkpoint(_run_left_pad_dpa) if _remat_dpa else _run_left_pad_dpa)(q_pad, k_pad, v_pad)
            out_bthd = out_full[:, q_off : q_off + Q_len, :, :]
        else:
            def _run_offset_dpa(qb, kb, vb):
                q_pos = query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)
                k_pos = jnp.arange(K_len, dtype=jnp.int32)[None, :]
                c_mask = (k_pos <= q_pos[:, None])[None, None, :, :]
                comb_mask = c_mask if attn_mask is None else (c_mask & attn_mask.astype(jnp.bool_))
                return jax.nn.dot_product_attention(qb, kb, vb, mask=comb_mask, is_causal=False)

            out_bthd = (jax.checkpoint(_run_offset_dpa) if use_remat else _run_offset_dpa)(q_bthd, k_bthd, v_bthd)
        out_flat = out_bthd.reshape(B, Q_len, H * Dh)
        return constrain_sharding(out_flat, ("fsdp", None, "mp"), mesh)
    k_t = jnp.swapaxes(k, -1, -2)
    scale = 1.0 / math.sqrt(Dh)

    def _attend_block(q_blk, q_pos_blk):
        scores = jnp.matmul(q_blk, k_t) * scale
        if attn_mask is not None:
            scores = jnp.where(attn_mask, scores, -1e4)
        if is_causal:
            k_pos = jnp.arange(K_len, dtype=jnp.int32)[None, :]
            c_mask = (k_pos <= q_pos_blk[:, None])[None, None, :, :]
            scores = jnp.where(c_mask, scores, -1e4)
        if top_k_res > 0 and K_len > top_k_res:
            top_vals, _ = lax.top_k(scores, top_k_res)
            scores = jnp.where(scores >= top_vals[..., -1:], scores, -1e4)
        attn_w = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(q.dtype)
        return jnp.matmul(attn_w, v)

    c_sz = chunk_size if (Q_len > chunk_size and Q_len % chunk_size == 0) else next(
        (c for c in (chunk_size, 384, 256, 192, 128) if Q_len > c and Q_len % c == 0),
        Q_len,
    )
    if c_sz >= Q_len:
        q_pos = query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)
        out = _attend_block(q, q_pos)
        return jnp.swapaxes(out, 1, 2).reshape(B, Q_len, H * Dh)

    n_chunks = Q_len // c_sz
    q_chunks = jnp.swapaxes(q.reshape(B, H, n_chunks, c_sz, Dh), 0, 2)  # [n_chunks, H, B, c_sz, Dh]
    q_chunks = jnp.swapaxes(q_chunks, 1, 2)  # [n_chunks, B, H, c_sz, Dh]
    q_pos_all = (query_pos_offset + jnp.arange(Q_len, dtype=jnp.int32)).reshape(n_chunks, c_sz)

    blk_fn = jax.checkpoint(_attend_block) if use_remat else _attend_block
    _, out_chunks = lax.scan(lambda _, inp: (None, blk_fn(inp[0], inp[1])), None, (q_chunks, q_pos_all))
    # out_chunks: [n_chunks, B, H, c_sz, Dh] -> [B, H, Q_len, Dh]
    out = jnp.swapaxes(jnp.swapaxes(out_chunks, 0, 1), 1, 2).reshape(B, H, Q_len, Dh)
    return jnp.swapaxes(out, 1, 2).reshape(B, Q_len, H * Dh)


def encode_sensory(
    params: Dict[str, jnp.ndarray],
    input_tokens_or_emb: jnp.ndarray,
    config: Optional[ModelConfigV6] = None,
    pos_offset: Union[int, jnp.ndarray] = 0,
    is_causal: bool = False,
    attn_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
    return_layer_kv: bool = False,
    prefix_tokens: Optional[jnp.ndarray] = None,
    engram_token_ids: Optional[jnp.ndarray] = None,
):
    """Encodes sensory input tokens into Arcuate KV pairs and position-aware representations.

    When `return_layer_kv=True`, always runs all sensory self-attention layers (including
    when `L == 1`, so slot 0 / BOS populates the sensory KV cache) and additionally returns
    `(layer_k, layer_v)` of shape `[num_sens_layers, B, H, L, head_dim]` with pre-rotated keys.
    """
    w_emb = params["sensory.embedding.weight"]
    if input_tokens_or_emb.dtype in (jnp.int32, jnp.int64):
        x = w_emb[input_tokens_or_emb]
    else:
        x = input_tokens_or_emb

    is_2d = x.ndim == 2
    if is_2d:
        x = x[:, None, :]
    x = constrain_sharding(x, ("fsdp", None, None), mesh)

    B, L, D = x.shape
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads

    pos_off_arr = jnp.asarray(pos_offset, dtype=jnp.int32)
    sens_pos = (
        jnp.arange(L, dtype=jnp.int32)[None, :] + pos_off_arr[:, None]
        if pos_off_arr.ndim == 1
        else jnp.arange(L, dtype=jnp.int32) + pos_off_arr
    )

    # Additive zero-init positional encoding (preserves legacy weights identically at step 0 of transfer)
    if "sensory.pos_embed.weight" in params:
        pos_tbl = params["sensory.pos_embed.weight"]
        max_p = pos_tbl.shape[0]
        # Do not alias position 0 with 1024, 2048, ... .  RoPE supplies
        # position information outside this learned-table training range.
        pos_ids = jnp.clip(sens_pos, 0, max_p - 1)
        in_table = (sens_pos < max_p).astype(pos_tbl.dtype)[..., None]
        pos_enc = pos_tbl[pos_ids] * in_table
        if pos_enc.ndim == 2:
            pos_enc = pos_enc[None, :, :]
        x = x + pos_enc.astype(x.dtype)

    _mp_sens = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
    _fuse_sens = _mp_sens <= 1
    h = rms_norm(x, params["sensory.norm_in.weight"])
    h_swiglu = swiglu(
        h,
        params["sensory.swiglu.fc_gate.weight"],
        params["sensory.swiglu.fc_val.weight"],
        params["sensory.swiglu.fc_down.weight"],
        use_swiglu=getattr(config, "use_swiglu", True),
        fuse_gv=_fuse_sens,
    )
    flux = constrain_sharding(rms_norm(x + h_swiglu, params["sensory.norm_out.weight"]), ("fsdp", None, None), mesh)

    layer_ks: List[jnp.ndarray] = []
    layer_vs: List[jnp.ndarray] = []
    run_self_attn = (L > 1) or return_layer_kv

    # Contextual Inter-Token Multi-Head Self-Attention (zero-init residual)
    if run_self_attn and "sensory.out_self.weight" in params and getattr(config, "use_sensory_self_attn", True):
        h_ctx = rms_norm(flux, params["sensory.ctx_norm.weight"])
        if _fuse_sens:
            w_qkv_s = jnp.concatenate(
                [params["sensory.q_self.weight"], params["sensory.k_self.weight"], params["sensory.v_self.weight"]],
                axis=0,
            ).T
            qkv_s = jnp.matmul(h_ctx, w_qkv_s).reshape(B, L, 3, num_heads, head_dim)
            q_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
            k_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
            v_s = constrain_sharding(jnp.swapaxes(qkv_s[:, :, 2], 1, 2), ("fsdp", "mp", None, None), mesh)
        else:
            q_s = jnp.matmul(h_ctx, params["sensory.q_self.weight"].T).reshape(B, L, num_heads, head_dim)
            q_s = constrain_sharding(jnp.swapaxes(q_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
            k_s = jnp.matmul(h_ctx, params["sensory.k_self.weight"].T).reshape(B, L, num_heads, head_dim)
            k_s = constrain_sharding(jnp.swapaxes(k_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
            v_s = jnp.matmul(h_ctx, params["sensory.v_self.weight"].T).reshape(B, L, num_heads, head_dim)
            v_s = constrain_sharding(jnp.swapaxes(v_s, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]

        if config is not None and getattr(config, "use_rope", True):
            q_s = apply_rope(q_s, sens_pos, theta=config.rope_theta)
            k_s = apply_rope(k_s, sens_pos, theta=config.rope_theta)

        if return_layer_kv:
            layer_ks.append(k_s)
            layer_vs.append(v_s)

        ctx = _chunked_mha_jax(
            q_s, k_s, v_s,
            attn_mask=attn_mask,
            is_causal=is_causal,
            query_pos_offset=0,
            chunk_size=256 if use_remat else 512,
            use_remat=use_remat,
            mesh=mesh,
        )
        flux = constrain_sharding(flux + jnp.matmul(ctx, params["sensory.out_self.weight"].T), ("fsdp", None, None), mesh)
    elif return_layer_kv:
        z_kv = jnp.zeros((B, num_heads, L, head_dim), dtype=flux.dtype)
        layer_ks.append(z_kv)
        layer_vs.append(z_kv)

    # Sensory encoding is strictly Engram-free in V6.
    # Growable Engram lookup happens once and enters the concentric core shells via learned per-shell gates.

    # Stacked extra sensory layers (if num_sensory_layers > 1)
    num_sens_layers = getattr(config, "num_sensory_layers", 1) if config is not None else 1
    if run_self_attn and num_sens_layers > 1:
        use_rope_extra = bool(config is not None and getattr(config, "use_rope", True))
        rope_theta_extra = config.rope_theta if config is not None else 500000.0
        use_swiglu_extra = getattr(config, "use_swiglu", True)
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            if f"{pfx}norm1.weight" not in params:
                pfx = f"sensory.extra_layers.{idx}."
            if f"{pfx}norm1.weight" in params:
                def _extra_layer(flx, _pfx=pfx):
                    h_l = rms_norm(flx, params[f"{_pfx}norm1.weight"])
                    if _fuse_sens:
                        w_qkv_l = jnp.concatenate(
                            [params[f"{_pfx}q_proj.weight"], params[f"{_pfx}k_proj.weight"], params[f"{_pfx}v_proj.weight"]],
                            axis=0,
                        ).T
                        qkv_l = jnp.matmul(h_l, w_qkv_l).reshape(B, L, 3, num_heads, head_dim)
                        q_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
                        k_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
                        v_l = constrain_sharding(jnp.swapaxes(qkv_l[:, :, 2], 1, 2), ("fsdp", "mp", None, None), mesh)
                    else:
                        q_l = jnp.matmul(h_l, params[f"{_pfx}q_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        q_l = constrain_sharding(jnp.swapaxes(q_l, 1, 2), ("fsdp", "mp", None, None), mesh)
                        k_l = jnp.matmul(h_l, params[f"{_pfx}k_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        k_l = constrain_sharding(jnp.swapaxes(k_l, 1, 2), ("fsdp", "mp", None, None), mesh)
                        v_l = jnp.matmul(h_l, params[f"{_pfx}v_proj.weight"].T).reshape(B, L, num_heads, head_dim)
                        v_l = constrain_sharding(jnp.swapaxes(v_l, 1, 2), ("fsdp", "mp", None, None), mesh)

                    if use_rope_extra:
                        q_l = apply_rope(q_l, sens_pos, theta=rope_theta_extra)
                        k_l = apply_rope(k_l, sens_pos, theta=rope_theta_extra)

                    ctx_l = _chunked_mha_jax(
                        q_l, k_l, v_l,
                        attn_mask=attn_mask,
                        is_causal=is_causal,
                        query_pos_offset=0,
                        chunk_size=256 if use_remat else 512,
                        use_remat=False,
                        mesh=mesh,
                    )
                    flx = flx + jnp.matmul(ctx_l, params[f"{_pfx}out_proj.weight"].T)

                    h2 = rms_norm(flx, params[f"{_pfx}norm2.weight"])
                    h2_swiglu = swiglu(
                        h2,
                        params[f"{_pfx}swiglu.fc_gate.weight"],
                        params[f"{_pfx}swiglu.fc_val.weight"],
                        params[f"{_pfx}swiglu.fc_down.weight"],
                        use_swiglu=use_swiglu_extra,
                        fuse_gv=_fuse_sens,
                    )
                    out_flx = constrain_sharding(flx + h2_swiglu, ("fsdp", None, None), mesh)
                    if return_layer_kv:
                        return out_flx, k_l, v_l
                    return out_flx

                if return_layer_kv:
                    flux, k_l_out, v_l_out = _extra_layer(flux)
                    layer_ks.append(k_l_out)
                    layer_vs.append(v_l_out)
                else:
                    flux = jax.checkpoint(_extra_layer)(flux) if use_remat else _extra_layer(flux)
            elif return_layer_kv:
                z_kv = jnp.zeros((B, num_heads, L, head_dim), dtype=flux.dtype)
                layer_ks.append(z_kv)
                layer_vs.append(z_kv)
        flux = rms_norm(flux, params["sensory.norm_out.weight"])

    if _fuse_sens:
        w_kv_out = jnp.concatenate([params["sensory.k_proj.weight"], params["sensory.v_proj.weight"]], axis=0).T
        kv_out = jnp.matmul(flux, w_kv_out).reshape(B, L, 2, num_heads, head_dim)
        k = constrain_sharding(jnp.swapaxes(kv_out[:, :, 0], 1, 2), ("fsdp", "mp", None, None), mesh)
        v = constrain_sharding(jnp.swapaxes(kv_out[:, :, 1], 1, 2), ("fsdp", "mp", None, None), mesh)
    else:
        k = jnp.matmul(flux, params["sensory.k_proj.weight"].T).reshape(B, L, num_heads, head_dim)
        k = constrain_sharding(jnp.swapaxes(k, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]
        v = jnp.matmul(flux, params["sensory.v_proj.weight"].T).reshape(B, L, num_heads, head_dim)
        v = constrain_sharding(jnp.swapaxes(v, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, L, head_dim]

    if is_2d:
        flux = flux.squeeze(1)

    if return_layer_kv:
        sens_layer_k = jnp.stack([lk.astype(flux.dtype) for lk in layer_ks], axis=0)
        sens_layer_v = jnp.stack([lv.astype(flux.dtype) for lv in layer_vs], axis=0)
        return flux, (k, v), (sens_layer_k, sens_layer_v)

    return flux, (k, v)


try:
    from .v6_tracts_mot import (
        _effective_sync_inward_alphas,
        _effective_shell_gains,
        _unit_rms_norm,
        _softcap_shortcut_logits,
        _route_dynamic_mot_simplex,
        _compute_fast_exit_gate,
        _apply_fast_exit_axon,
        _project_shell_pool,
        _effective_shortcut_mix_scale,
        _effective_shortcut_gate,
        _cap_shortcut_conductances,
        _apply_shortcut_tract_dropout,
        _resolve_mot_top_k,
        _compute_mot_balance_loss,
        _contract_shortcut_tracts,
        _compute_shell_balance_loss,
        _apply_shortcut_tracts,
    )
except ImportError:
    from src.jax.v6_tracts_mot import (
        _effective_sync_inward_alphas,
        _effective_shell_gains,
        _unit_rms_norm,
        _softcap_shortcut_logits,
        _route_dynamic_mot_simplex,
        _compute_fast_exit_gate,
        _apply_fast_exit_axon,
        _project_shell_pool,
        _effective_shortcut_mix_scale,
        _effective_shortcut_gate,
        _cap_shortcut_conductances,
        _apply_shortcut_tract_dropout,
        _resolve_mot_top_k,
        _compute_mot_balance_loss,
        _contract_shortcut_tracts,
        _compute_shell_balance_loss,
        _apply_shortcut_tracts,
    )


def deliberate_step(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV6] = None,
    mesh: Optional[Any] = None,
    use_remat: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    allow_fast_exit_skip: bool = False,
) -> jnp.ndarray:
    """Executes a single subconscious deliberation step across all concentric laminae with fused 3D tensor contractions."""
    state = constrain_sharding(state, ("fsdp", None, None), mesh)
    B, K, D = state.shape
    src_idx, dst_idx = buffers
    st_dtype = state.dtype

    if getattr(config, "use_sync_inward_cascade", False) and ("core.sync_inward_alpha" in params) and K >= 2:
        # Full K-1 -> 0 inward cascade within a single thinking cycle, followed by axonal shortcut links:
        # M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
        # Executed via lax.scan (+ jax.checkpoint when use_remat=True) so XLA compiles 1 shell body
        # instead of unrolling K-1 copies and streams FSDP parameter slices 1 shell at a time.
        alphas = _effective_sync_inward_alphas(params, config, st_dtype)
        betas = jax.nn.sigmoid(params["core.sync_inward_beta"]).astype(st_dtype)
        s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
        use_swiglu = bool(getattr(config, "use_swiglu", True))
        use_convex_inward = bool(getattr(config, "use_convex_inward_cascade", False))

        sync_inward_norm_w = params["core.sync_inward_norm.weight"]
        phi_w_gate = params["core.sync_inward_phi.w_gate"]
        phi_w_val = params["core.sync_inward_phi.w_val"]
        phi_w_down = params["core.sync_inward_phi.w_down"]
        intra_norms_w = params["core.intra_norms.weight"]
        intra_w_gate = params["core.intra_swiglu.w_gate"]
        intra_w_val = params["core.intra_swiglu.w_val"]
        intra_w_down = params["core.intra_swiglu.w_down"]
        shell_gains = _effective_shell_gains(params, config, st_dtype)
        _mp_ds = get_mesh_axis_sizes(mesh)[1] if mesh is not None else 1
        _fuse_ds_gv = (_mp_ds <= 1) and use_swiglu
        phi_gv_ds = jnp.concatenate([phi_w_gate, phi_w_val], axis=-1) if _fuse_ds_gv else phi_w_gate
        intra_gv_ds = jnp.concatenate([intra_w_gate, intra_w_val], axis=-1) if _fuse_ds_gv else intra_w_gate

        s_top = state[:, K - 1, :]
        s_top_f32 = s_top.astype(jnp.float32)
        v_top = jnp.mean(jnp.square(s_top_f32), axis=-1, keepdims=True)
        h_top = (s_top_f32 * jax.lax.rsqrt(v_top + 1e-6) * intra_norms_w[K - 1][None, :].astype(jnp.float32)).astype(st_dtype)
        if _fuse_ds_gv:
            g_top_raw, val_top = jnp.split(jnp.matmul(h_top, intra_gv_ds[K - 1]), 2, axis=-1)
            down_top = jnp.matmul(jax.nn.silu(g_top_raw) * val_top, intra_w_down[K - 1])
        else:
            g_top = jax.nn.silu(jnp.matmul(h_top, intra_w_gate[K - 1]))
            down_top = jnp.matmul(g_top * jnp.matmul(h_top, intra_w_val[K - 1]), intra_w_down[K - 1]) if use_swiglu else jnp.matmul(g_top, intra_w_down[K - 1])
        s_top_out = constrain_sharding(s_top + down_top * shell_gains[K - 1], ("fsdp", None), mesh)

        def _cascade_shell_step(x_kp1, xs):
            s_k_in, a_k, b_k, phi_g_k, phi_v_k, phi_d_k, intra_n_k, intra_g_k, intra_v_k, intra_d_k, gain_k = xs
            x_kp1 = constrain_sharding(x_kp1, ("fsdp", None), mesh)
            s_k_in = constrain_sharding(s_k_in, ("fsdp", None), mesh)
            normed_kp1 = rms_norm(x_kp1, sync_inward_norm_w)
            if _fuse_ds_gv:
                pg_raw, phi_v = jnp.split(jnp.matmul(normed_kp1, phi_g_k), 2, axis=-1)
                phi_k = jnp.matmul(jax.nn.silu(pg_raw) * phi_v, phi_d_k)
            else:
                phi_g = constrain_sharding(jax.nn.silu(jnp.matmul(normed_kp1, phi_g_k)), ("fsdp", "mp"), mesh)
                phi_v = constrain_sharding(jnp.matmul(normed_kp1, phi_v_k), ("fsdp", "mp"), mesh)
                phi_k = jnp.matmul(phi_g * phi_v, phi_d_k)
            msg_k = a_k * (b_k * x_kp1 + (1.0 - b_k) * phi_k)
            s_k = ((1.0 - a_k) * s_k_in + msg_k) if use_convex_inward else (s_k_in + msg_k)

            s_f32 = s_k.astype(jnp.float32)
            v_k = jnp.mean(jnp.square(s_f32), axis=-1, keepdims=True)
            h_k = (s_f32 * jax.lax.rsqrt(v_k + 1e-6) * intra_n_k[None, :].astype(jnp.float32)).astype(st_dtype)
            if _fuse_ds_gv:
                gk_raw, val_k = jnp.split(jnp.matmul(h_k, intra_g_k), 2, axis=-1)
                down_k = jnp.matmul(jax.nn.silu(gk_raw) * val_k, intra_d_k)
            else:
                g_k = constrain_sharding(jax.nn.silu(jnp.matmul(h_k, intra_g_k)), ("fsdp", "mp"), mesh)
                down_k = jnp.matmul(g_k * constrain_sharding(jnp.matmul(h_k, intra_v_k), ("fsdp", "mp"), mesh), intra_d_k) if use_swiglu else jnp.matmul(g_k, intra_d_k)
            s_k_out = constrain_sharding(s_k + down_k * gain_k, ("fsdp", None), mesh)
            return s_k_out, s_k_out

        cascade_body = jax.checkpoint(_cascade_shell_step) if use_remat else _cascade_shell_step
        s_in_rev = jnp.swapaxes(state[:, :-1, :], 0, 1)[::-1]  # [K - 1, B, D]
        cascade_xs = (
            s_in_rev, alphas[::-1], betas[::-1], phi_gv_ds[::-1], phi_w_val[::-1], phi_w_down[::-1],
            intra_norms_w[:-1][::-1], intra_gv_ds[:-1][::-1], intra_w_val[:-1][::-1], intra_w_down[:-1][::-1], shell_gains[:-1][::-1],
        )
        use_fast_exit = (
            bool(getattr(config, "use_shortcut_fast_exit", False))
            and ("core.shortcut_fast_gate.weight" in params)
            and ("core.shortcut_fast_down" in params)
            and ("core.shortcut_fast_up" in params)
        )
        if use_fast_exit:
            h_top = rms_norm(s_top_out, params["core.radial_norm.weight"])
            fast_drop_key = jax.random.fold_in(shortcut_dropout_key, 777) if shortcut_dropout_key is not None else None
            p_easy_eff, _ = _compute_fast_exit_gate(h_top, params, config, dropout_key=fast_drop_key)
            fast_vec = _apply_fast_exit_axon(s_top_out, h_top, params)

            def _deep_cascade_and_blend(_):
                _, updated_rev = lax.scan(cascade_body, s_top_out, cascade_xs)
                updated_inner = jnp.swapaxes(updated_rev[::-1], 0, 1)  # [B, K - 1, D]
                work = constrain_sharding(
                    jnp.concatenate([updated_inner, s_top_out[:, None, :]], axis=1),
                    ("fsdp", None, None),
                    mesh,
                )
                h_rad = rms_norm(work, params["core.radial_norm.weight"])
                work_tracts = _apply_shortcut_tracts(
                    work,
                    h_rad,
                    params,
                    src_idx,
                    dst_idx,
                    s_mix,
                    st_dtype,
                    config,
                    shortcut_dropout_key=shortcut_dropout_key,
                    cond_scale=(1.0 - p_easy_eff),
                )
                p_b11 = p_easy_eff[:, None, None].astype(st_dtype)
                blended = ((1.0 - p_b11) * work_tracts + p_b11 * fast_vec[:, None, :]).astype(st_dtype)
                return constrain_sharding(blended, ("fsdp", None, None), mesh)

            def _fast_exit_skip(_):
                # True 1-shell fast output on easy tokens: bypasses all K-1 deep cascade shells & all T cortical tracts.
                fast_state = jnp.broadcast_to(fast_vec[:, None, :], (B, K, D)).astype(st_dtype)
                return constrain_sharding(fast_state, ("fsdp", None, None), mesh)

            fast_thresh = float(getattr(config, "shortcut_fast_exit_threshold", 0.75)) if config is not None else 0.75
            if allow_fast_exit_skip and (shortcut_dropout_key is None) and (fast_thresh > 0.0):
                return lax.cond(
                    jnp.all(p_easy_eff >= fast_thresh),
                    _fast_exit_skip,
                    _deep_cascade_and_blend,
                    operand=None,
                )
            return _deep_cascade_and_blend(None)

        _, updated_rev = lax.scan(cascade_body, s_top_out, cascade_xs)
        updated_inner = jnp.swapaxes(updated_rev[::-1], 0, 1)  # [B, K - 1, D]
        work = constrain_sharding(
            jnp.concatenate([updated_inner, s_top_out[:, None, :]], axis=1),
            ("fsdp", None, None),
            mesh,
        )

        h_rad = rms_norm(work, params["core.radial_norm.weight"])
        return _apply_shortcut_tracts(work, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key)

    if getattr(config, "use_sequential_cascade", False):
        # Sequential K-1 -> 0 Transformer-like shell cascade: each shell feeds directly into the next inward shell
        # in the same pass so all K shells receive direct O(1) gradient, followed by vectorized outward/shortcut flux.
        K = state.shape[1]
        r_mix = jnp.clip(params.get("core.radial_mix_scale", jnp.array(0.1, dtype=jnp.float32)), 0.01, 1.0).astype(st_dtype)
        s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
        seq_shell_gains = _effective_shell_gains(params, config, st_dtype)
        w_up_out = params.get("core.radial_up_out.weight", params["core.radial_up.weight"])
        use_laminar = getattr(config, "use_laminar_transport", True) and ("core.laminar_in_gate" in params)
        if use_laminar:
            tau_in_all = 2.0 * jax.nn.sigmoid(params["core.laminar_in_gate"]).astype(st_dtype) * r_mix
            tau_out_all = 2.0 * jax.nn.sigmoid(params["core.laminar_out_gate"]).astype(st_dtype) * r_mix

        work = state
        for k in range(K - 1, -1, -1):
            s_k = work[:, k, :]
            if k < K - 1:
                h_prev = rms_norm(work[:, k + 1, :], params["core.radial_norm.weight"])
                rad_in = jnp.matmul(h_prev, params["core.radial_in_proj.weight"].T)
                in_flux = jnp.matmul(rad_in, params["core.w_radial_in"][k])
                in_up = jnp.matmul(in_flux, params["core.radial_up.weight"].T)
                t_in = tau_in_all[k] if use_laminar else r_mix
                s_k = s_k + (0.7071 * work[:, k + 1, :]) + (t_in * in_up)

            s_f32 = s_k.astype(jnp.float32)
            v_k = jnp.mean(jnp.square(s_f32), axis=-1, keepdims=True)
            h_k = (s_f32 * jax.lax.rsqrt(v_k + 1e-6) * params["core.intra_norms.weight"][k][None, :].astype(jnp.float32)).astype(st_dtype)
            g_k = jax.nn.silu(jnp.matmul(h_k, params["core.intra_swiglu.w_gate"][k]))
            if getattr(config, "use_swiglu", True):
                val_k = jnp.matmul(h_k, params["core.intra_swiglu.w_val"][k])
                down_k = jnp.matmul(g_k * val_k, params["core.intra_swiglu.w_down"][k])
            else:
                down_k = jnp.matmul(g_k, params["core.intra_swiglu.w_down"][k])
            s_k_out = s_k + down_k * seq_shell_gains[k]
            work = work.at[:, k, :].set(s_k_out)

        h_rad = rms_norm(work, params["core.radial_norm.weight"])
        rad_out = jnp.matmul(h_rad[:, :-1, :], params["core.radial_out_proj.weight"].T)
        out_flux = jnp.einsum("bkd,kde->bke", rad_out, params["core.w_radial_out"])
        out_up = jnp.matmul(out_flux, w_up_out.T)
        if use_laminar:
            state_radial = work.at[:, 1:, :].add(tau_out_all[None, :, None] * out_up)
        else:
            state_radial = work.at[:, 1:, :].add(r_mix * out_up)

        return _apply_shortcut_tracts(
            state_radial, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key
        )

    # 1. Batched Intra-shell Pre-Norm across all K shells simultaneously (float32 accumulation)
    state_f32 = state.astype(jnp.float32)
    var = jnp.mean(jnp.square(state_f32), axis=-1, keepdims=True)
    h = (state_f32 * jax.lax.rsqrt(var + 1e-6) * params["core.intra_norms.weight"][None, :, :].astype(jnp.float32)).astype(st_dtype)

    # 2. Batched 3D SwiGLU: Single systolic tensor contraction across all K shells in parallel
    gate = constrain_sharding(
        jax.nn.silu(jnp.einsum("bkd,kde->bke", h, params["core.intra_swiglu.w_gate"])),
        ("fsdp", None, "mp"),
        mesh,
    )
    if getattr(config, "use_swiglu", True):
        val = constrain_sharding(
            jnp.einsum("bkd,kde->bke", h, params["core.intra_swiglu.w_val"]),
            ("fsdp", None, "mp"),
            mesh,
        )
        down = jnp.einsum("bke,ked->bkd", gate * val, params["core.intra_swiglu.w_down"])
    else:
        down = jnp.einsum("bke,ked->bkd", gate, params["core.intra_swiglu.w_down"])
    eff_gains = _effective_shell_gains(params, config, st_dtype)
    state_intra = constrain_sharding(
        state + down * eff_gains[None, :, None],
        ("fsdp", None, None),
        mesh,
    )

    # 3. Pre-Norm before radial convection & shortcuts (eliminates global RMSNorm shell collapse)
    h_rad = rms_norm(state_intra, params["core.radial_norm.weight"])

    # Learnable radial and shortcut mixing scales (initialized to 0.1 and 0.05)
    r_mix = jnp.clip(params.get("core.radial_mix_scale", jnp.array(0.1, dtype=jnp.float32)), 0.01, 1.0).astype(st_dtype)
    s_mix = _effective_shortcut_mix_scale(params, config, st_dtype)
    w_up_out = params.get("core.radial_up_out.weight", params["core.radial_up.weight"])

    # Inter-shell bi-directional radial wave propagation with decoupled inward/outward projections
    rad_in = jnp.matmul(h_rad[:, 1:, :], params["core.radial_in_proj.weight"].T)
    in_flux = jnp.einsum("bkd,kde->bke", rad_in, params["core.w_radial_in"])
    in_up = jnp.matmul(in_flux, params["core.radial_up.weight"].T)

    rad_out = jnp.matmul(h_rad[:, :-1, :], params["core.radial_out_proj.weight"].T)
    out_flux = jnp.einsum("bkd,kde->bke", rad_out, params["core.w_radial_out"])
    out_up = jnp.matmul(out_flux, w_up_out.T)

    if getattr(config, "use_laminar_transport", True) and "core.laminar_in_gate" in params:
        tau_in = 2.0 * jax.nn.sigmoid(params["core.laminar_in_gate"])[None, :, None].astype(st_dtype) * r_mix
        tau_out = 2.0 * jax.nn.sigmoid(params["core.laminar_out_gate"])[None, :, None].astype(st_dtype) * r_mix
        state_radial = state_intra.at[:, :-1, :].add(tau_in * in_up)
        state_radial = state_radial.at[:, 1:, :].add(tau_out * out_up)
    else:
        state_radial = state_intra.at[:, :-1, :].add(r_mix * in_up)
        state_radial = state_radial.at[:, 1:, :].add(r_mix * out_up)

    # 4. Small-world hierarchical axonal shortcut tracts in 1 vectorized step
    return _apply_shortcut_tracts(
        state_radial, h_rad, params, src_idx, dst_idx, s_mix, st_dtype, config, shortcut_dropout_key=shortcut_dropout_key
    )


def _per_token_delib_cycles_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV6] = None,
    mesh: Optional[Any] = None,
    use_remat: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    allow_fast_exit_skip: bool = False,
    is_training: bool = False,
) -> jnp.ndarray:
    """Executes `thinking_cycles` recurrent deliberate_step passes per token, sharing the exact
    thinking-cycle controls (`thinking_bptt_cycles`, `use_contractive_deliberation` /
    `contractive_delib_decay`, `preserve_shell_norm_clamp`, `use_adaptive_thinking` /
    `use_confidence_thinking`, `thinking_halt_threshold`, `min_thinking_cycles`).

    When `thinking_cycles <= 1`, dispatches straight to `deliberate_step` with zero overhead.
    """
    n_cycles = max(1, int(getattr(config, "thinking_cycles", 1))) if config is not None else 1
    if n_cycles <= 1:
        return deliberate_step(
            params,
            state,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=use_remat,
            shortcut_dropout_key=shortcut_dropout_key,
            allow_fast_exit_skip=allow_fast_exit_skip,
        )

    st_dtype = state.dtype
    use_sync_cascade = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    use_contract = (not use_sync_cascade) and (bool(getattr(config, "use_contractive_deliberation", True)) if config is not None else False)
    delib_decay = float(getattr(config, "contractive_delib_decay", 0.75)) if config is not None else 0.75
    norm_clamp = bool(getattr(config, "preserve_shell_norm_clamp", True)) if (config is not None and use_contract) else False
    target_scale = (
        jnp.sqrt(jnp.sum(jnp.square(state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
        if norm_clamp
        else None
    )
    raw_bptt = int(getattr(config, "thinking_bptt_cycles", 0))
    bptt_cutoff = (n_cycles - raw_bptt) if (is_training and 0 < raw_bptt < n_cycles) else 0

    def _step_once(curr_s: jnp.ndarray, step_idx: jnp.ndarray) -> jnp.ndarray:
        step_drop_key = jax.random.fold_in(shortcut_dropout_key, step_idx) if shortcut_dropout_key is not None else None
        raw_next = deliberate_step(
            params,
            curr_s,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=False,
            shortcut_dropout_key=step_drop_key,
            allow_fast_exit_skip=allow_fast_exit_skip,
        )
        if use_contract:
            alpha = (delib_decay ** step_idx).astype(st_dtype)
            updated = curr_s + alpha * (raw_next - curr_s)
            if norm_clamp and target_scale is not None:
                norm_up = jnp.sqrt(jnp.sum(jnp.square(updated.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
                updated = ((updated / norm_up) * target_scale).astype(st_dtype)
        else:
            updated = raw_next
        return updated.astype(st_dtype)

    has_gate = ("core.halting_gate.weight" in params) and ("core.halting_gate.bias" in params)
    use_adaptive = (
        bool(getattr(config, "use_adaptive_thinking", False))
        or bool(getattr(config, "use_confidence_thinking", False))
    ) and has_gate
    if use_adaptive and (not is_training) and allow_fast_exit_skip:
        threshold = float(getattr(config, "thinking_halt_threshold", 0.75))
        min_cycles = max(1, min(n_cycles, int(getattr(config, "min_thinking_cycles", 1))))
        w_gate = params["core.halting_gate.weight"].astype(jnp.float32)
        b_gate = params["core.halting_gate.bias"].astype(jnp.float32)
        use_core_halt = bool(getattr(config, "use_core_halting", True))
        B_st = state.shape[0]

        def _compute_halt_prob(ns: jnp.ndarray) -> jnp.ndarray:
            core_s = ns[:, 0, :].astype(jnp.float32) if use_core_halt else jnp.mean(ns.astype(jnp.float32), axis=1)
            logit = jnp.squeeze(jnp.matmul(core_s, w_gate.T), axis=-1) + b_gate[0]
            return jax.nn.sigmoid(logit)

        def _cond_fn(carry):
            step_idx, _, _, halted_mask = carry
            return (step_idx < n_cycles) & (~jnp.all(halted_mask))

        def _body_fn(carry):
            step_idx, curr_s, latched_s, halted_mask = carry
            next_s = _step_once(curr_s, step_idx)
            conf_prob = _compute_halt_prob(next_s)
            can_halt = (step_idx + 1) >= min_cycles
            newly_halted = (~halted_mask) & ((can_halt & (conf_prob >= threshold)) | (step_idx == n_cycles - 1))
            next_latched = jnp.where(newly_halted[:, None, None], next_s, latched_s).astype(st_dtype)
            return (step_idx + jnp.int32(1), next_s, next_latched, halted_mask | newly_halted)

        init_carry = (jnp.int32(0), state, state, jnp.zeros((B_st,), dtype=jnp.bool_))
        _, _, final_state, _ = lax.while_loop(_cond_fn, _body_fn, init_carry)
        return final_state

    # Checkpoint each thinking cycle individually when use_remat=True (zero double-remat, ~C x lower HBM).
    _step_fn_mc = jax.checkpoint(_step_once) if use_remat else _step_once

    def _scan_body(curr_s: jnp.ndarray, step_idx: jnp.ndarray):
        return _step_fn_mc(curr_s, step_idx), None

    cur_state = state
    if bptt_cutoff > 0:
        cur_state = lax.stop_gradient(
            lax.scan(_scan_body, cur_state, jnp.arange(bptt_cutoff, dtype=jnp.int32))[0]
        )
    final_state, _ = lax.scan(_scan_body, cur_state, jnp.arange(bptt_cutoff, n_cycles, dtype=jnp.int32))
    return final_state


def deliberate_cycles_jax(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV6] = None,
    is_training: bool = False,
    sensory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    return_energy: bool = False,
    mesh: Optional[Any] = None,
    keys_pre_rotated: bool = False,
    return_halt_logits: bool = False,
    shortcut_dropout_key: Optional[jax.Array] = None,
    attn_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
    total_cycles_override: Optional[int] = None,
    total_cycles_dynamic: Optional[jnp.ndarray] = None,
    max_cycles_dynamic: Optional[int] = None,
) -> Union[
    Tuple[jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]],
]:
    """
    Executes subconscious deliberation cycles across concentric laminae with:
      1. Fixed static cycles (pretraining / non-adaptive mode).
      2. Static-iteration ACT / PonderNet deliberation during training (TPU/XLA friendly).
      3. True confidence-gated dynamic early-exit (`jax.lax.while_loop`) during inference
         when `use_confidence_thinking=True`, allowing easy prompts to exit at 1-2 cycles
         while uncertain/reasoning prompts deliberate up to `max_thinking_cycles`.

    Returns:
        (final_state, ponder_cost)
        or (final_state, ponder_cost, energy_loss) when return_energy=True
        or (final_state, ponder_cost, energy_loss, halt_logits_bc) when return_halt_logits=True
    """
    B, K, D = state.shape
    st_dtype = state.dtype
    init_scale = jnp.sqrt(jnp.sum(jnp.square(state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
    preserve_shell_clamp = bool(getattr(config, "preserve_shell_norm_clamp", True)) if config is not None else True
    target_scale = init_scale if preserve_shell_clamp else jnp.mean(init_scale, axis=1, keepdims=True)
    use_sync_cascade = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    use_contract = (not use_sync_cascade) and (bool(getattr(config, "use_contractive_deliberation", True)) if config is not None else False)
    delib_decay = float(getattr(config, "contractive_delib_decay", 0.75)) if config is not None else 0.75
    if config is None:
        use_conf_think = False
        use_adapt = False
        cycles = 4
        min_cycles = 1
        bptt_cutoff = 0
    else:
        has_gate = ("core.halting_gate.weight" in params) and ("core.halting_gate.bias" in params)
        use_conf_think = bool(getattr(config, "use_confidence_thinking", False)) and has_gate
        use_adapt = (bool(getattr(config, "use_adaptive_thinking", False)) or use_conf_think) and has_gate
        cycles = max(
            1,
            int(total_cycles_override)
            if total_cycles_override is not None
            else (
                int(getattr(config, "max_thinking_cycles", getattr(config, "thinking_cycles", 4)))
                if use_adapt
                else int(getattr(config, "thinking_cycles", 4))
            ),
        )
        min_cycles = max(1, min(cycles, int(getattr(config, "min_thinking_cycles", 1))))
        raw_bptt = int(getattr(config, "thinking_bptt_cycles", 0))
        bptt_cutoff = (cycles - raw_bptt) if (is_training and 0 < raw_bptt < cycles) else 0

    # Pre-rotate probe keys once outside the thinking-cycle loop (avoids cycles x redundant RoPE).
    _probe_active = (
        sensory_kv is not None
        and "core.deliberation_probe.weight" in params
        and getattr(config, "use_deliberation_probe", False)
    )
    _probe_keys_r = None
    _probe_values = None
    _probe_L_kv = 0
    if _probe_active:
        _p_keys, _probe_values = sensory_kv
        _probe_L_kv = _p_keys.shape[2]
        if getattr(config, "use_rope", True) and (not keys_pre_rotated) and (_probe_L_kv > 1):
            _probe_keys_r = apply_rope(_p_keys, jnp.arange(_probe_L_kv, dtype=jnp.int32), theta=config.rope_theta)
        else:
            _probe_keys_r = _p_keys

    def _apply_probe(curr_s, step_idx):
        if _probe_active:
            L_kv = _probe_L_kv
            # Fast-path L_kv == 1 (unmasked BOS-only pretraining): 1-key softmax is identically [1.0],
            # so probe_q projection/RoPE/matmul is mathematically vacuous.
            if L_kv == 1 and attn_mask is None:
                retrieved = _probe_values[:, :, 0, :].astype(curr_s.dtype).reshape(B, D)
            else:
                num_h = _probe_keys_r.shape[1]
                h_dim = _probe_keys_r.shape[3]
                if getattr(config, "use_core_inquiry", True):
                    query_vec = curr_s[:, 0, :]
                else:
                    query_vec = jnp.mean(curr_s, axis=1)
                probe_q = jnp.matmul(query_vec, params["core.deliberation_probe.weight"].T).reshape(B, 1, num_h, h_dim)
                probe_q = jnp.swapaxes(probe_q, 1, 2)
                if getattr(config, "use_rope", True):
                    probe_q = apply_rope(probe_q, step_idx, theta=config.rope_theta)
                scores = jnp.matmul(probe_q, jnp.swapaxes(_probe_keys_r, -1, -2)) / math.sqrt(h_dim)
                if attn_mask is not None and attn_mask.shape[-1] == L_kv:
                    scores = jnp.where(attn_mask, scores, -1e4)
                top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
                if top_k_res > 0 and L_kv > top_k_res:
                    topk_v, _ = lax.top_k(scores, top_k_res)
                    scores = jnp.where(scores >= topk_v[..., -1:], scores, -1e4)
                attn_p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(curr_s.dtype)
                retrieved = jnp.matmul(attn_p, _probe_values)
                retrieved = jnp.swapaxes(retrieved, 1, 2).reshape(B, D)
            retrieved_normed = rms_norm(retrieved, params["core.deliberation_probe_norm.weight"])
            if getattr(config, "use_dual_evidence_grounding", True) and "core.evidence_core_gate" in params:
                beta_core = jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(curr_s.dtype)
                scale = float(getattr(config, "sensory_evidence_core_scale", 0.05))
                state_core = curr_s[:, :1, :] + beta_core * scale * retrieved_normed[:, None, :]
                state_mantle = curr_s[:, -1:, :] + scale * retrieved_normed[:, None, :]
                if K > 2:
                    return jnp.concatenate([state_core, curr_s[:, 1:-1, :], state_mantle], axis=1)
                else:
                    return jnp.concatenate([state_core, state_mantle], axis=1)
            else:
                state_mantle = curr_s[:, -1:, :] + 0.1 * retrieved_normed[:, None, :]
                return jnp.concatenate([curr_s[:, :-1, :], state_mantle], axis=1)
        return curr_s

    # CerebroSpheroid V6: Pre-build DP-SBA Paged KV Book once outside the thinking-cycle scan
    _sba_active = (
        sensory_kv is not None
        and "sba.toc_score_w" in params
        and bool(getattr(config, "use_dp_sba", False))
    )
    _sba_book = None
    if _sba_active:
        from .dp_sba import build_paged_kv_book_jax, compute_salience_scores_jax
        _sk, _sv = sensory_kv
        _s_len = _sk.shape[2]
        _s_mask = None
        if attn_mask is not None:
            _s_mask = attn_mask.reshape(B, -1)[:, :_s_len].astype(jnp.float32)
        # Lightweight salience from mean-pooled key norm proxy (zero extra encoder pass)
        _k_energy = jnp.mean(jnp.linalg.norm(_sk.astype(jnp.float32), axis=-1), axis=1)  # [B, L]
        _h_proxy = jnp.broadcast_to(jnp.mean(state.astype(jnp.float32), axis=1, keepdims=True), (B, _s_len, D))
        _salience = compute_salience_scores_jax(params, _h_proxy, entropy=_k_energy, valid_mask=_s_mask)
        _sba_book = build_paged_kv_book_jax(
            params,
            _sk,
            _sv,
            _salience,
            page_size=int(getattr(config, "sba_page_size", 32)),
            valid_mask=_s_mask,
        )

    _loop_cond_active = (
        "loop.idx_emb" in params
        and bool(getattr(config, "use_loop_conditioning", False))
    )
    _use_pass_spec = bool(getattr(config, "use_pass_specialization", True))
    if _loop_cond_active:
        from .elastic_recurrence import loop_shell_modulation as _loop_shell_mod
    if _sba_active:
        from .dp_sba import open_book_verify_jax as _open_book_verify

    _dyn_cycles = jnp.asarray(total_cycles_dynamic, dtype=jnp.int32) if total_cycles_dynamic is not None else None
    _eff_total_cycles = _dyn_cycles if (_dyn_cycles is not None and not use_adapt) else jnp.asarray(cycles, dtype=jnp.int32)

    def _single_cycle(curr_s, step_idx):
        probed_state = _apply_probe(curr_s, step_idx)
        # V6 Pillar: DP-SBA Pathway 2 On-Demand Open-Book Verification
        if _sba_active and _sba_book is not None:
            q_sba = probed_state[:, :1, :]  # Shell 0 subcortical inquiry [B, 1, D]
            v_delta, _ = _open_book_verify(
                params,
                q_sba,
                _sba_book,
                top_m_pages=int(getattr(config, "sba_top_m_pages", 4)),
                num_heads=int(_sba_book["k_pages"].shape[3]),
            )
            # Only inject on verify/critique passes (step_idx >= 1), keeping step 0 as fast gist draft
            sba_on = jnp.where(_eff_total_cycles > 1, (step_idx >= 1).astype(st_dtype), jnp.array(1.0, dtype=st_dtype))
            v_delta = (sba_on * v_delta.astype(st_dtype))
            s0 = probed_state[:, :1, :] + v_delta
            if K > 2:
                probed_state = jnp.concatenate([s0, probed_state[:, 1:-1, :], probed_state[:, -1:, :] + v_delta], axis=1)
            elif K == 2:
                probed_state = jnp.concatenate([s0, probed_state[:, -1:, :] + v_delta], axis=1)
            else:
                probed_state = s0

        # V6 Pillar: Elastic Latent Recurrence e_loop(i, C) + Pass Specialization across all K unlocked shells
        if _loop_cond_active:
            l_delta = _loop_shell_mod(params, step_idx, _eff_total_cycles).astype(st_dtype)  # [K, D]
            probed_state = probed_state + l_delta[None, :, :]

        step_drop_key = jax.random.fold_in(shortcut_dropout_key, step_idx) if shortcut_dropout_key is not None else None
        raw_next = deliberate_step(
            params,
            probed_state,
            buffers,
            config=config,
            mesh=mesh,
            use_remat=use_remat,
            shortcut_dropout_key=step_drop_key,
        )
        # Scale-invariant relative step energy so uncontracted deep loops (C=4..8)
        # never drown out CE loss with ~3.6^C exponential RMS growth.
        _p_f32 = probed_state.astype(jnp.float32)
        _r_f32 = raw_next.astype(jnp.float32)
        _ref_ms = jnp.mean(jnp.square(_p_f32)) + 1e-6
        step_energy = jnp.mean(jnp.square(_r_f32 - _p_f32)) / _ref_ms
        if use_contract:
            alpha = (delib_decay ** step_idx).astype(st_dtype)
            updated = probed_state + alpha * (raw_next - probed_state)
            norm_up = jnp.sqrt(jnp.sum(jnp.square(updated.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
            next_state = ((updated / norm_up) * target_scale).astype(st_dtype)
        else:
            # Bound per-cycle RMS to prevent exponential ~1.9x^C growth across C=1..8
            _init_rms_t = jnp.sqrt(jnp.mean(jnp.square(state.astype(jnp.float32)), axis=(1, 2), keepdims=True) + 1e-8)
            _cur_rms = jnp.sqrt(jnp.mean(jnp.square(_r_f32), axis=(1, 2), keepdims=True) + 1e-8)
            next_state = (_r_f32 * jnp.minimum(1.0, (1.5 * _init_rms_t) / _cur_rms)).astype(st_dtype)
        return next_state, step_energy

    def _format_return(final_s, p_cost, tot_energy, h_logits=None):
        if return_halt_logits:
            return final_s, p_cost, tot_energy, h_logits
        if return_energy:
            return final_s, p_cost, tot_energy
        return final_s, p_cost

    _dyn_raw_bptt = int(getattr(config, "thinking_bptt_cycles", 0)) if (config is not None and is_training) else 0
    if _dyn_cycles is not None and not use_adapt:
        max_c = max(1, int(max_cycles_dynamic) if max_cycles_dynamic is not None else max(int(b) for b in getattr(config, "loop_budget_choices", (cycles,))))
        _dyn_cutoff = jnp.maximum(0, _dyn_cycles - _dyn_raw_bptt) if _dyn_raw_bptt > 0 else jnp.int32(0)

        def _dyn_step_fn(carry, step_idx):
            curr_state, cum_energy = carry

            def _run_grad(inp):
                ns, se = _single_cycle(inp[0], step_idx)
                return ns, inp[1] + se

            def _run_sg(inp):
                ns, se = _single_cycle(inp[0], step_idx)
                return lax.stop_gradient(ns), lax.stop_gradient(inp[1] + se)

            def _run_active(inp):
                if _dyn_raw_bptt > 0:
                    return lax.cond(step_idx < _dyn_cutoff, _run_sg, _run_grad, inp)
                return _run_grad(inp)

            out_carry = lax.cond(step_idx < _dyn_cycles, _run_active, lambda inp: inp, (curr_state, cum_energy))
            return out_carry, None

        (final_state, total_energy), _ = lax.scan(
            _dyn_step_fn,
            (state, jnp.array(0.0, dtype=jnp.float32)),
            jnp.arange(max_c, dtype=jnp.int32),
        )
        mean_energy = total_energy / jnp.maximum(_dyn_cycles.astype(jnp.float32), 1.0)
        return _format_return(final_state, jnp.array(0.0, dtype=jnp.float32), mean_energy, None)

    if not use_adapt:
        def step_fn(carry, step_idx):
            curr_state, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            return (next_state, cum_energy + step_energy), None

        init_fixed_carry = (state, jnp.array(0.0, dtype=jnp.float32))
        if bptt_cutoff > 0:
            init_fixed_carry = lax.stop_gradient(
                lax.scan(
                    step_fn,
                    init_fixed_carry,
                    jnp.arange(bptt_cutoff, dtype=jnp.int32),
                )[0]
            )
        (final_state, total_energy), _ = lax.scan(
            step_fn,
            init_fixed_carry,
            jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
        )
        mean_energy = total_energy / float(max(1, cycles))
        return _format_return(final_state, jnp.array(0.0, dtype=jnp.float32), mean_energy, None)

    threshold = float(getattr(config, "thinking_halt_threshold", 0.75))
    w_gate = params["core.halting_gate.weight"].astype(jnp.float32)
    b_gate = params["core.halting_gate.bias"].astype(jnp.float32)
    use_core_halt = bool(getattr(config, "use_core_halting", True))

    def _compute_halt_logit(next_state):
        if use_core_halt:
            core_state = next_state[:, 0, :].astype(jnp.float32)
        else:
            core_state = jnp.mean(next_state.astype(jnp.float32), axis=1)
        return jnp.squeeze(jnp.matmul(core_state, w_gate.T), axis=-1) + b_gate[0]

    if use_conf_think and (not is_training) and (not return_halt_logits):
        def _cond_fn(carry):
            step_idx, _, _, halted_mask, _, _ = carry
            return (step_idx < cycles) & (~jnp.all(halted_mask))

        def _body_fn(carry):
            step_idx, curr_state, latched_state, halted_mask, cycles_used, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            halt_logit = _compute_halt_logit(next_state)
            conf_prob = jax.nn.sigmoid(halt_logit)
            can_halt = (step_idx + 1) >= min_cycles
            newly_halted = (~halted_mask) & ((can_halt & (conf_prob >= threshold)) | (step_idx == cycles - 1))
            next_latched = jnp.where(newly_halted[:, None, None], next_state, latched_state).astype(st_dtype)
            next_halted = halted_mask | newly_halted
            next_cycles_used = cycles_used + (~halted_mask).astype(jnp.float32)
            return (
                step_idx + jnp.int32(1),
                next_state,
                next_latched,
                next_halted,
                next_cycles_used,
                cum_energy + step_energy,
            )

        init_carry = (
            jnp.int32(0),
            state,
            state,
            jnp.zeros((B,), dtype=jnp.bool_),
            jnp.zeros((B,), dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )
        _, _, final_state, _, cycles_used, total_energy = lax.while_loop(_cond_fn, _body_fn, init_carry)
        avg_cycles_executed = jnp.mean(cycles_used)
        return _format_return(final_state, avg_cycles_executed, total_energy, None)

    init_accum = jnp.zeros_like(state)
    init_cum_p = jnp.zeros((B,), dtype=jnp.float32)
    init_ponder = jnp.zeros((B,), dtype=jnp.float32)
    init_survive = jnp.ones((B,), dtype=jnp.float32)

    if use_conf_think:
        def conf_scan_body(carry, step_idx):
            curr_state, accum_state, survive_p, cum_energy = carry
            next_state, step_energy = _single_cycle(curr_state, step_idx)
            halt_logit = _compute_halt_logit(next_state)
            halt_prob = jax.nn.sigmoid(halt_logit)
            is_last = (step_idx == cycles - 1)
            can_halt = (step_idx + 1) >= min_cycles
            eff_halt_p = jnp.where(can_halt, halt_prob, jnp.zeros_like(halt_prob))
            step_weight = jnp.where(is_last, survive_p, survive_p * eff_halt_p)
            next_survive_p = jnp.where(is_last, jnp.zeros_like(survive_p), survive_p * (1.0 - eff_halt_p))
            accum_state = (accum_state + step_weight[:, None, None].astype(st_dtype) * next_state).astype(st_dtype)
            return (next_state, accum_state, next_survive_p, cum_energy + step_energy), (halt_logit, step_weight)

        init_conf_carry = (state, init_accum, init_survive, jnp.array(0.0, dtype=jnp.float32))
        if bptt_cutoff > 0:
            init_conf_carry, (w_halt_logits_cb, w_exit_probs_cb) = lax.stop_gradient(
                lax.scan(
                    conf_scan_body,
                    init_conf_carry,
                    jnp.arange(bptt_cutoff, dtype=jnp.int32),
                )
            )
            (_, final_state, _, total_energy), (t_halt_logits_cb, t_exit_probs_cb) = lax.scan(
                conf_scan_body,
                init_conf_carry,
                jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
            )
            halt_logits_cb = jnp.concatenate([w_halt_logits_cb, t_halt_logits_cb], axis=0)
            exit_probs_cb = jnp.concatenate([w_exit_probs_cb, t_exit_probs_cb], axis=0)
        else:
            (_, final_state, _, total_energy), (halt_logits_cb, exit_probs_cb) = lax.scan(
                conf_scan_body,
                init_conf_carry,
                jnp.arange(cycles, dtype=jnp.int32),
            )
        if use_contract:
            norm_final = jnp.sqrt(jnp.sum(jnp.square(final_state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
            final_state = ((final_state / norm_final) * target_scale).astype(st_dtype)

        halt_logits_bc = jnp.swapaxes(halt_logits_cb, 0, 1)
        exit_probs_bc = jnp.swapaxes(exit_probs_cb, 0, 1)
        target_avg = max(float(min_cycles), float(getattr(config, "thinking_target_avg_cycles", 2.5)))
        lam_prior = min(0.95, max(0.05, 1.0 / max(1.0, target_avg - float(min_cycles - 1))))
        idx_c = jnp.arange(cycles, dtype=jnp.float32)
        shifted_idx = jnp.maximum(0.0, idx_c - float(min_cycles - 1))
        q_raw = jnp.where(
            idx_c >= float(min_cycles - 1),
            jnp.power(1.0 - lam_prior, shifted_idx) * lam_prior,
            0.0,
        )
        q_tail = jnp.maximum(0.0, 1.0 - jnp.sum(q_raw))
        q_prior = q_raw.at[cycles - 1].add(q_tail)
        active_mask = (idx_c >= float(min_cycles - 1)).astype(jnp.float32)[None, :]
        p_safe = jnp.clip(exit_probs_bc, 1e-7, 1.0)
        q_safe = jnp.clip(q_prior[None, :], 1e-7, 1.0)
        kl_per_sample = jnp.sum(active_mask * exit_probs_bc * (jnp.log(p_safe) - jnp.log(q_safe)), axis=-1)
        ponder_kl = jnp.mean(jnp.maximum(0.0, kl_per_sample))
        return _format_return(final_state, ponder_kl, total_energy, halt_logits_bc)

    def scan_body(carry, step_idx):
        curr_state, accum_state, cum_p, cum_ponder, cum_energy = carry
        next_state, step_energy = _single_cycle(curr_state, step_idx)
        halt_logit = _compute_halt_logit(next_state)
        halt_prob = jax.nn.sigmoid(halt_logit)
        is_last = (step_idx == cycles - 1)
        rem_p = jnp.maximum(0.0, 1.0 - cum_p)
        step_weight = jnp.where(is_last, rem_p, jnp.minimum(halt_prob, rem_p))
        new_cum_p = cum_p + step_weight
        accum_state = (accum_state + step_weight[:, None, None].astype(st_dtype) * next_state).astype(st_dtype)
        cum_ponder = cum_ponder + rem_p
        return (next_state, accum_state, new_cum_p, cum_ponder, cum_energy + step_energy), halt_logit

    init_act_carry = (state, init_accum, init_cum_p, init_ponder, jnp.array(0.0, dtype=jnp.float32))
    if bptt_cutoff > 0:
        init_act_carry, w_halt_logits_cb = lax.stop_gradient(
            lax.scan(
                scan_body,
                init_act_carry,
                jnp.arange(bptt_cutoff, dtype=jnp.int32),
            )
        )
        (_, final_accum, final_cum_p, cum_ponder, total_energy), t_halt_logits_cb = lax.scan(
            scan_body,
            init_act_carry,
            jnp.arange(bptt_cutoff, cycles, dtype=jnp.int32),
        )
        halt_logits_cb = jnp.concatenate([w_halt_logits_cb, t_halt_logits_cb], axis=0)
    else:
        (_, final_accum, final_cum_p, cum_ponder, total_energy), halt_logits_cb = lax.scan(
            scan_body,
            init_act_carry,
            jnp.arange(cycles, dtype=jnp.int32),
        )

    norm_factor = jnp.maximum(final_cum_p[:, None, None], 1e-6)
    final_state = (final_accum / norm_factor).astype(st_dtype)
    if use_contract:
        norm_final = jnp.sqrt(jnp.sum(jnp.square(final_state.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-8).astype(st_dtype)
        final_state = ((final_state / norm_final) * target_scale).astype(st_dtype)

    ponder_cost = jnp.mean(cum_ponder)
    halt_logits_bc = jnp.swapaxes(halt_logits_cb, 0, 1)
    return _format_return(final_state, ponder_cost, total_energy, halt_logits_bc)


def _compute_calibrated_thinking_confidence_loss(
    halt_logits_bc: jnp.ndarray,
    per_sample_ce: jnp.ndarray,
    targets: jnp.ndarray,
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Calibrated BCE supervision for `core.halting_gate` during SFT."""
    B, C = halt_logits_bc.shape
    target_ce_pivot = float(getattr(config, "thinking_confidence_target_ce", 2.0)) if config is not None else 2.0
    ease = lax.stop_gradient(jax.nn.sigmoid((target_ce_pivot - per_sample_ce.astype(jnp.float32))))
    th_id = int(getattr(config, "think_token_id", None) or 29) if config is not None else 29
    act_id = int((getattr(config, "tool_token_id", None) or getattr(config, "act_token_id", None) or 31)) if config is not None else 31
    is_reasoning = lax.stop_gradient(
        (jnp.any(targets == th_id, axis=-1) | jnp.any(targets == act_id, axis=-1)).astype(jnp.float32)
    )
    cycle_frac = jnp.linspace(0.0, 1.0, C, dtype=jnp.float32)[None, :] if C > 1 else jnp.ones((1, 1), dtype=jnp.float32)
    ramp_chat = 0.75 + 0.25 * cycle_frac
    ramp_reason = 0.25 + 0.75 * cycle_frac
    ramp = is_reasoning[:, None] * ramp_reason + (1.0 - is_reasoning[:, None]) * ramp_chat
    target_conf = jnp.clip(ease[:, None] * ramp, 0.02, 0.98)
    logits_f32 = halt_logits_bc.astype(jnp.float32)
    bce = jnp.maximum(logits_f32, 0.0) - logits_f32 * target_conf + jnp.log1p(jnp.exp(-jnp.abs(logits_f32)))

    min_c = max(1, min(C, int(getattr(config, "min_thinking_cycles", 1)))) if config is not None else 1
    if min_c > 1 and min_c <= C:
        c_mask = (jnp.arange(C, dtype=jnp.int32) >= (min_c - 1)).astype(jnp.float32)[None, :]
        return jnp.sum(bce * c_mask) / jnp.maximum(jnp.sum(c_mask) * float(B), 1.0)
    return jnp.mean(bce)

def _compute_radial_profile_jax(
    num_shells: int,
    config: Optional[ModelConfigV6] = None,
    dtype: Any = jnp.float32,
) -> jnp.ndarray:
    """Computes [1, K, 1] radial depth taper; uses balanced [0.5 .. 1.0] for synchronous inward cascade."""
    use_sync_inward = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    if use_sync_inward and num_shells > 1:
        prof = 0.5 + 0.5 * (jnp.arange(num_shells, dtype=jnp.float32) / float(num_shells - 1))
    else:
        prof = jnp.arange(1, num_shells + 1, dtype=jnp.float32) / float(max(1, num_shells))
    return prof[None, :, None].astype(dtype)


def _extract_surface_readout_jax(
    state: jnp.ndarray,
    config: Optional[ModelConfigV6] = None,
    encephalization_alpha: float = 1.0,
    shell_score: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Extracts motor surface vector [B, D], reading post-cascade inner shells [1..K//2) when sync inward cascade is active."""
    K = state.shape[1]
    use_sync_inward = bool(getattr(config, "use_sync_inward_cascade", False)) if config is not None else False
    if use_sync_inward and K >= 2:
        inner_end = max(2, K // 2)
        inner_shells = state[:, 1:inner_end, :].astype(jnp.float32)
        if shell_score is not None and shell_score.shape[0] >= inner_end:
            inner_w = jax.nn.softmax(shell_score[1:inner_end].astype(jnp.float32), axis=0)
            return jnp.sum(inner_shells * inner_w[None, :, None], axis=1).astype(state.dtype)
        return jnp.mean(inner_shells, axis=1).astype(state.dtype)
    if K > 16:
        return (1.0 - encephalization_alpha) * state[:, 15, :] + encephalization_alpha * state[:, -1, :]
    return state[:, -1, :]


def emit_step(
    params: Dict[str, jnp.ndarray],
    state: jnp.ndarray,
    sensory_kv: Tuple[jnp.ndarray, jnp.ndarray],
    plan: jnp.ndarray,
    refractory_trace: Optional[jnp.ndarray],
    step_idx: Union[int, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: Optional[ModelConfigV6] = None,
    auditory_feedback: Optional[jnp.ndarray] = None,
    repetition_penalty: float = 1.25,
    attn_mask: Optional[jnp.ndarray] = None,
    return_hidden: bool = False,
    encephalization_alpha: float = 1.0,
    query_position: Optional[Union[int, jnp.ndarray]] = None,
    affine_scale: Optional[jnp.ndarray] = None,
    keys_pre_rotated: bool = False,
    mesh: Optional[Any] = None,
) -> Union[
    Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray, jnp.ndarray],
]:
    """Single motor emission step with affine-tied dictionary projection and progressive encephalization."""
    B, K, D = state.shape
    st_dtype = state.dtype
    base_state = state
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads
    top_k_res = getattr(config, "top_k_resonance", 0) if config is not None else 0
    q_pos = step_idx if query_position is None else query_position
    step_idx_arr = jnp.asarray(step_idx, dtype=jnp.int32)
    q_pos_arr = jnp.asarray(q_pos, dtype=jnp.int32)
    q_pos_rope = q_pos_arr[:, None] if q_pos_arr.ndim == 1 else q_pos_arr

    keys, values = sensory_kv
    keys = constrain_sharding(keys, ("fsdp", "mp", None, None), mesh)
    values = constrain_sharding(values, ("fsdp", "mp", None, None), mesh)
    if config is not None and config.use_rope and not keys_pre_rotated:
        keys = apply_rope(keys, jnp.arange(keys.shape[2], dtype=jnp.int32), theta=config.rope_theta)

    if getattr(config, "use_sensory_core_coupling", False) and auditory_feedback is not None:
        rad_prof = _compute_radial_profile_jax(K, config=config, dtype=st_dtype)
        coupled_s = base_state + (0.1 * auditory_feedback[:, None, :].astype(st_dtype) * rad_prof)
        if (
            getattr(config, "use_deliberation_probe", False)
            and ("core.deliberation_probe.weight" in params)
            and ("core.deliberation_probe_norm.weight" in params)
        ):
            probe_in = coupled_s[:, 0, :] if getattr(config, "use_core_inquiry", True) else jnp.mean(coupled_s, axis=1)
            q_probe = jnp.matmul(probe_in, params["core.deliberation_probe.weight"].T).reshape(B, 1, num_heads, head_dim)
            q_probe = constrain_sharding(jnp.swapaxes(q_probe, 1, 2), ("fsdp", "mp", None, None), mesh)
            if config is not None and config.use_rope:
                q_probe = apply_rope(q_probe, q_pos_rope, theta=config.rope_theta)
            p_scores = jnp.matmul(q_probe, jnp.swapaxes(keys, -1, -2)) / math.sqrt(head_dim)
            if attn_mask is not None:
                p_scores = jnp.where(attn_mask, p_scores, -1e4)
            if top_k_res > 0 and p_scores.shape[-1] > top_k_res:
                p_top, _ = lax.top_k(p_scores, top_k_res)
                p_scores = jnp.where(p_scores >= p_top[..., -1:], p_scores, -1e4)
            p_weights = jax.nn.softmax(p_scores.astype(jnp.float32), axis=-1).astype(st_dtype)
            p_ret = jnp.matmul(p_weights, values)
            p_ret = constrain_sharding(jnp.swapaxes(p_ret, 1, 2).reshape(B, D), ("fsdp", "mp"), mesh)
            p_normed = rms_norm(p_ret, params["core.deliberation_probe_norm.weight"])
            if getattr(config, "use_dual_evidence_grounding", True) and "core.evidence_core_gate" in params:
                beta_core = jnp.tanh(params.get("core.evidence_core_gate", jnp.zeros(1, dtype=jnp.float32))).astype(st_dtype)
                ev_scale = float(getattr(config, "sensory_evidence_core_scale", 0.05))
                c_core = coupled_s[:, :1, :] + beta_core * ev_scale * p_normed[:, None, :]
                c_mantle = coupled_s[:, -1:, :] + ev_scale * p_normed[:, None, :]
                coupled_s = (
                    jnp.concatenate([c_core, coupled_s[:, 1:-1, :], c_mantle], axis=1)
                    if K > 2
                    else jnp.concatenate([c_core, c_mantle], axis=1)
                )
            else:
                c_mantle = coupled_s[:, -1:, :] + 0.1 * p_normed[:, None, :]
                coupled_s = jnp.concatenate([coupled_s[:, :-1, :], c_mantle], axis=1)
        state = _per_token_delib_cycles_jax(
            params,
            coupled_s,
            buffers,
            config=config,
            mesh=mesh,
            allow_fast_exit_skip=True,
            is_training=False,
        )
    core = state[:, 0, :]
    surface = _extract_surface_readout_jax(
        state, config=config, encephalization_alpha=encephalization_alpha, shell_score=params.get("motor.shell_score")
    )

    # 1. Learnable Scaled Phase Injection
    max_phase = params["motor.phase_embed.weight"].shape[0]
    p_idx = jnp.clip(step_idx_arr, 0, max_phase - 1)
    phase = params["motor.phase_embed.weight"][p_idx].astype(jnp.float32)
    p_norm = jnp.maximum(jnp.linalg.norm(phase, axis=-1, keepdims=True), 1e-6)
    p_scale_val = jnp.clip(params.get("motor.phase_scale", jnp.array(2.0, dtype=jnp.float32)), 0.05, 5.0).astype(jnp.float32)
    p_scaled = (phase * (p_scale_val / p_norm)).astype(st_dtype)

    use_cent_readout = getattr(config, "use_centralized_readout", True) if config is not None else False
    eff_core = transform_spectral_core_jax(core, params, config) if use_cent_readout else core
    if use_cent_readout:
        core_phase = eff_core + p_scaled
        query_surface = (core_phase + auditory_feedback.astype(st_dtype)) if auditory_feedback is not None else core_phase
        motor_surface = jnp.zeros_like(query_surface)
    else:
        motor_surface = surface + p_scaled
        query_surface = (motor_surface + auditory_feedback.astype(st_dtype)) if auditory_feedback is not None else motor_surface

    # 2. Multi-Head Arcuate Fasciculus Cross-Resonance with Causal Prefix (O(1) RoPE when keys_pre_rotated=True)
    q = jnp.matmul(query_surface, params["motor.q_proj.weight"].T).reshape(B, 1, num_heads, head_dim)
    q = constrain_sharding(jnp.swapaxes(q, 1, 2), ("fsdp", "mp", None, None), mesh)  # [B, H, 1, head_dim]
    if config is not None and config.use_rope:
        q = apply_rope(q, q_pos_rope, theta=config.rope_theta)
    scores = jnp.matmul(q, jnp.swapaxes(keys, -1, -2)) / math.sqrt(head_dim)
    if attn_mask is not None:
        scores = jnp.where(attn_mask, scores, -1e4)
    if top_k_res > 0 and scores.shape[-1] > top_k_res:
        top_vals, _ = lax.top_k(scores, top_k_res)
        min_top = top_vals[..., -1:]
        scores = jnp.where(scores >= min_top, scores, -1e4)
    attn_weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(st_dtype)
    res_heads = jnp.matmul(attn_weights, values)  # [B, H, 1, head_dim]
    res_heads = constrain_sharding(jnp.swapaxes(res_heads, 1, 2).reshape(B, D), ("fsdp", "mp"), mesh)
    resonance = rms_norm(jnp.matmul(res_heads, params["motor.out_proj.weight"].T), params["motor.resonance_norm.weight"])

    # 3. Multi-Shell Softmax Pooling
    if getattr(config, "use_shell_tap", True) and (not use_cent_readout):
        shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0)[None, :, None].astype(st_dtype)
        if bool(getattr(config, "use_balanced_shell_readout", False)):
            sp_pre_emit = jnp.sum(shell_weights * state, axis=1)
            sp_proj_emit = jnp.matmul(sp_pre_emit, params["motor.shell_proj.weight"].T)
            shell_pool = (_unit_rms_norm(sp_proj_emit) * params["motor.shell_scale"].astype(st_dtype)).astype(st_dtype)
        else:
            shell_proj = jnp.matmul(state, params["motor.shell_proj.weight"].T)
            norm_factor = math.sqrt(float(state.shape[1]))
            shell_pool = (jnp.sum(shell_weights * shell_proj, axis=1) * (params["motor.shell_scale"].astype(st_dtype) * norm_factor)).astype(st_dtype)
    else:
        shell_pool = jnp.zeros((B, D), dtype=st_dtype)

    # 4. Gated Deep Motor Integration via SwiGLU (per-source learnable importance gating)
    use_plan = getattr(config, "use_plan", True)
    use_par_plan = bool(getattr(config, "use_parallel_plan_scan", False)) and (not bool(getattr(config, "use_per_token_efference", False)))
    ig = jnp.clip(params.get("motor.input_gate", jnp.ones(5, dtype=jnp.float32)), -5.0, 5.0).astype(st_dtype)
    fused_in = jnp.concatenate([
        ig[0] * motor_surface,
        ig[1] * eff_core,
        ig[2] * resonance,
        ig[3] * shell_pool,
        jnp.zeros_like(plan) if use_par_plan else (ig[4] * (plan if use_plan else jnp.zeros_like(plan))),
    ], axis=-1)
    fused = rms_norm(fused_in, params["motor.fused_norm.weight"])
    h_pre = rms_norm(
        swiglu(
            fused,
            params["motor.swiglu.fc_gate.weight"],
            params["motor.swiglu.fc_val.weight"],
            params["motor.swiglu.fc_down.weight"],
            use_swiglu=getattr(config, "use_swiglu", True),
        ),
        params["motor.norm_mid.weight"],
    )

    # 5. Premotor Recurrent Executive Plan Update
    if use_plan:
        phase_batch = jnp.broadcast_to(p_scaled[None, :], (B, D)) if p_scaled.ndim == 1 else p_scaled
        plan_input = jnp.concatenate([h_pre, phase_batch], axis=-1)
        p_gate = jax.nn.sigmoid(
            jnp.matmul(plan_input, params["motor.plan_gate.weight"].T) + params["motor.plan_gate.bias"].astype(st_dtype)
        )
        plan_decay = jnp.clip(params["motor.plan_decay"].astype(jnp.float32), 0.0, 0.92).astype(st_dtype)
        plan_write = params["motor.plan_write"].astype(st_dtype)
        plan_update = jnp.matmul(plan_input, params["motor.plan_update.weight"].T)
        next_plan = jnp.clip(
            plan_decay * plan + plan_write * p_gate * plan_update,
            -50.0,
            50.0,
        ).astype(st_dtype)
        h = rms_norm(h_pre + ig[4] * plan, params["motor.norm_mid.weight"]) if use_par_plan else h_pre
    else:
        next_plan = plan
        h = h_pre

    # 6. Affine-Tied (or Untied) Dictionary Projection (W_motor = gamma * W_sensory or W_motor)
    # Memory-optimal: Scale hidden vector [B, D] instead of vocabulary matrix [V, D]
    temp = jnp.clip(params["motor.temperature_scale"].astype(jnp.float32), 0.1, 5.0).astype(st_dtype)
    active_affine = affine_scale if affine_scale is not None else params["motor.affine_scale"][None, :].astype(st_dtype)
    h_scaled = (h * active_affine) / temp
    w_out = params.get("motor.head.weight", params["sensory.embedding.weight"])
    raw_logits = constrain_sharding(jnp.matmul(h_scaled, w_out.T), ("fsdp", "mp"), mesh)

    # 7. Two-Tier Refractory Adaptation
    if refractory_trace is not None:
        alpha = jnp.clip(params.get("motor.refractory_strength", jnp.array(1.2, dtype=jnp.float32)).astype(jnp.float32), 0.1, 5.0)
        tier1_penalty = 3.0 * alpha * refractory_trace.astype(jnp.float32)

        active_mask = (refractory_trace > 0.02).astype(jnp.float32)
        raw_f32 = raw_logits.astype(jnp.float32)
        rep_scale = jnp.where(raw_f32 > 0, 1.0 / repetition_penalty, repetition_penalty)
        scaled_logits = raw_f32 * (1.0 - active_mask) + (raw_f32 * rep_scale) * active_mask
        adapted_logits = (scaled_logits - tier1_penalty).astype(st_dtype)

        decay = jax.nn.sigmoid(params.get("motor.refractory_decay", jnp.array(0.75, dtype=jnp.float32)).astype(jnp.float32))
        current_prob = lax.stop_gradient(jax.nn.softmax(raw_f32, axis=-1))
        top1_idx = jnp.argmax(adapted_logits, axis=-1)
        top1_pulse = lax.stop_gradient(jax.nn.one_hot(top1_idx, raw_logits.shape[-1]))
        next_trace = lax.stop_gradient(decay * refractory_trace.astype(jnp.float32) + (1.0 - decay) * current_prob + 1.0 * top1_pulse).astype(st_dtype)
    else:
        adapted_logits, next_trace = raw_logits, None

    # 8. Vectorized Depth-Decayed Efference Update across all concentric shells (O(1) overhead)
    if getattr(config, "use_per_token_efference", False) and ("motor.efference_proj.weight" in params) and ("core.efference_gate.weight" in params):
        efference = jnp.matmul(h, params["motor.efference_proj.weight"].T)
        eff_projected = jnp.matmul(jax.nn.silu(efference), params["core.efference_gate.weight"].T)
        eff_normed = rms_norm(eff_projected, params["core.radial_norm.weight"]).astype(st_dtype)

        K = state.shape[1]
        if K > 1:
            gamma_0 = 0.15
            gamma_end = 0.02
            decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(K - 2, 1)))
            gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(K - 1)] + [0.0]
            if K > 16:
                gamma_vals[15] = 0.0
            gammas = jnp.array(gamma_vals, dtype=jnp.float32)[None, :, None].astype(st_dtype)
            next_state = ((1.0 - gammas) * state + gammas * eff_normed[:, None, :]).astype(st_dtype)
        else:
            new_core = (0.85 * core + 0.15 * eff_normed).astype(st_dtype)
            next_state = state.at[:, 0, :].set(new_core)
    else:
        # Preserve unmutated base_state when sensory-core coupling is used without per-token efference
        # so autoregressive decode matches parallel teacher-forcing (zero multi-token state drift).
        next_state = base_state

    if return_hidden:
        return adapted_logits, next_state, next_trace, next_plan, h
    return adapted_logits, next_state, next_trace, next_plan


def _compute_token_ce_and_z_loss(
    ce_c: jnp.ndarray,
    lse: jnp.ndarray,
    mask_c: jnp.ndarray,
    eff_w: jnp.ndarray,
    config: Optional[ModelConfigV6],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Computes per-token weighted CE (with optional noise-capped selective weighting) and optional Z-loss."""
    use_sel = bool(getattr(config, "use_selective_loss", False)) if config is not None else False
    if use_sel:
        gamma = float(getattr(config, "selective_focal_gamma", 0.5))
        noise_cap = float(getattr(config, "selective_noise_cap", 8.5))
        p_t = jax.lax.stop_gradient(jnp.exp(-jnp.clip(ce_c, 0.0, 20.0)))
        focal_w = jnp.power(jnp.maximum(1.0 - p_t, 1e-4), gamma)
        noise_w = jnp.minimum(1.0, noise_cap / jnp.maximum(ce_c, 1e-4))
        sel_w = jax.lax.stop_gradient(focal_w * noise_w)
        sel_mean = jnp.sum(sel_w * mask_c) / jnp.maximum(jnp.sum(mask_c), 1.0)
        sel_w = sel_w / jnp.maximum(sel_mean, 1e-4)
        opt_w = eff_w * sel_w
    else:
        opt_w = eff_w

    loss_c = ce_c * opt_w
    z_w = float(getattr(config, "z_loss_weight", 0.0)) if config is not None else 0.0
    if z_w > 0.0:
        loss_c = loss_c + (z_w * jnp.square(lse) * eff_w)
    return loss_c, opt_w


KV_CACHE_BUCKETS: Tuple[int, ...] = (
    64, 128, 256, 512, 1024, 2048,
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
)
MEMORY_KV_BUCKETS: Tuple[int, ...] = (0, 64, 128, 192, 256, 512, 1024, 2048, 4096)


def _select_static_bucket(length: int, buckets: Optional[Tuple[int, ...]]) -> int:
    """Rounds `length` up to the smallest static bucket to avoid XLA recompilation."""
    if not buckets:
        return int(length)
    return next((int(b) for b in buckets if int(b) >= int(length) and int(b) > 0), int(length))


def pack_sensory_memory_kv_jax(
    params: Dict[str, jnp.ndarray],
    memory_ids: jnp.ndarray,
    config: Optional[ModelConfigV6] = None,
    pad_id: int = 0,
    memory_buckets: Optional[Tuple[int, ...]] = MEMORY_KV_BUCKETS,
    pre_rotate: bool = True,
    mesh: Optional[Any] = None,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Pre-encodes and optionally pre-rotates a Pillar 2 `memory_ids` fact pack into a
    static-bucketed `(k_mem, v_mem)` prefix (`[B, H, L_bucket, head_dim]`) and boolean
    `memory_valid_mask` (`[B, 1, 1, L_bucket]`).

    Pass the returned pair to `generate_causal_prefill_jax` or `build_fast_generate_fn`
    with `memory_keys_pre_rotated=pre_rotate` to reuse the prefix across requests without
    re-running `encode_sensory` or re-rotating keys.
    """
    m_ids = jnp.asarray(memory_ids, dtype=jnp.int32)
    if m_ids.ndim == 1:
        m_ids = m_ids[None, :]
    B, Lm = m_ids.shape
    bucket_len = _select_static_bucket(Lm, memory_buckets) if memory_buckets else Lm
    if bucket_len > Lm:
        pad_blk = jnp.full((B, bucket_len - Lm), pad_id, dtype=jnp.int32)
        m_ids = jnp.concatenate([m_ids, pad_blk], axis=1)
    m_valid = (m_ids != pad_id)[:, None, None, :]
    m_2d = m_valid[:, 0, 0, :]
    safe_m = jnp.where(jnp.any(m_2d, axis=1, keepdims=True), m_2d, jnp.ones_like(m_2d))[:, None, None, :]
    _, (k_mem, v_mem) = encode_sensory(
        params,
        m_ids,
        config=config,
        pos_offset=0,
        is_causal=False,
        attn_mask=safe_m,
        mesh=mesh,
    )
    if pre_rotate and config is not None and getattr(config, "use_rope", True):
        k_mem = apply_rope(k_mem, jnp.arange(bucket_len, dtype=jnp.int32), theta=config.rope_theta)
    z_mask = jnp.swapaxes(m_valid, 2, 3).astype(k_mem.dtype)
    return (k_mem * z_mask, v_mem * z_mask), m_valid


def _prepare_sensory_memory_prefix_jax(
    params: Dict[str, jnp.ndarray],
    batch_size: int,
    config: Optional[ModelConfigV6] = None,
    pad_id: int = 0,
    memory_ids: Optional[jnp.ndarray] = None,
    memory_kv: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None,
    memory_valid_mask: Optional[jnp.ndarray] = None,
    use_remat: bool = False,
    mesh: Optional[Any] = None,
) -> Tuple[Optional[Tuple[jnp.ndarray, jnp.ndarray]], Optional[jnp.ndarray], int]:
    """
    Prepares (K_mem, V_mem) of shape [B, H, L_mem, head_dim] and boolean
    memory_valid_mask [B, 1, 1, L_mem] for direct Arcuate Fasciculus Resonance injection in JAX.
    """
    if memory_kv is not None:
        k_mem, v_mem = memory_kv
        if k_mem.shape[0] == 1 and batch_size > 1:
            k_mem = jnp.broadcast_to(k_mem, (batch_size,) + k_mem.shape[1:])
            v_mem = jnp.broadcast_to(v_mem, (batch_size,) + v_mem.shape[1:])
        L_mem = int(k_mem.shape[2])
        if memory_valid_mask is not None:
            m_v = jnp.asarray(memory_valid_mask, dtype=jnp.bool_)
            if m_v.ndim == 2:
                m_v = m_v[:, None, None, :]
            elif m_v.ndim == 1:
                m_v = m_v[None, None, None, :]
            if m_v.shape[0] == 1 and batch_size > 1:
                m_v = jnp.broadcast_to(m_v, (batch_size, 1, 1, L_mem))
        else:
            m_v = jnp.ones((batch_size, 1, 1, L_mem), dtype=jnp.bool_)
        z_mask = jnp.swapaxes(m_v, 2, 3).astype(k_mem.dtype)  # [B, 1, L_mem, 1]
        return (k_mem * z_mask, v_mem * z_mask), m_v, L_mem

    if memory_ids is not None and memory_ids.size > 0:
        m_ids = jnp.asarray(memory_ids, dtype=jnp.int32)
        if m_ids.ndim == 1:
            m_ids = m_ids[None, :]
        if m_ids.shape[0] == 1 and batch_size > 1:
            m_ids = jnp.broadcast_to(m_ids, (batch_size, m_ids.shape[1]))
        L_mem = int(m_ids.shape[1])
        if memory_valid_mask is not None:
            m_v = jnp.asarray(memory_valid_mask, dtype=jnp.bool_)
            if m_v.ndim == 2:
                m_v = m_v[:, None, None, :]
            elif m_v.ndim == 1:
                m_v = m_v[None, None, None, :]
            if m_v.shape[0] == 1 and batch_size > 1:
                m_v = jnp.broadcast_to(m_v, (batch_size, 1, 1, L_mem))
        else:
            m_v = (m_ids != pad_id)[:, None, None, :]
        m_2d = m_v[:, 0, 0, :]
        safe_m = jnp.where(jnp.any(m_2d, axis=1, keepdims=True), m_2d, jnp.ones_like(m_2d))[:, None, None, :]
        _, (k_mem, v_mem) = encode_sensory(
            params,
            m_ids,
            config=config,
            pos_offset=0,
            is_causal=False,
            attn_mask=safe_m,
            use_remat=use_remat,
            mesh=mesh,
        )
        z_mask = jnp.swapaxes(m_v, 2, 3).astype(k_mem.dtype)
        return (k_mem * z_mask, v_mem * z_mask), m_v, L_mem

    return None, None, 0


def compute_manifold_diagnostics_jax(state: jnp.ndarray) -> Dict[str, Any]:
    """
    Computes geometric diagnostics across all concentric spheroid shells in JAX.
    Tracks:
    - Shell RMS energy propagation (thalamic core -> cortical surface)
    - Inter-shell cosine similarity (radial wave convection smoothness)
    """
    state_f = state.astype(jnp.float32)
    num_shells = state.shape[1]
    rms_per_shell = [float(jnp.sqrt(jnp.mean(jnp.square(state_f[:, k, :])))) for k in range(num_shells)]
    adjacent_cosines = []
    for k in range(num_shells - 1):
        s_curr = state_f[:, k, :]
        s_next = state_f[:, k + 1, :]
        cos = jnp.mean(
            jnp.sum(s_curr * s_next, axis=-1)
            / (jnp.linalg.norm(s_curr, axis=-1) * jnp.linalg.norm(s_next, axis=-1) + 1e-6)
        )
        adjacent_cosines.append(float(cos))

    return {
        "mean_shell_rms": float(sum(rms_per_shell) / len(rms_per_shell)),
        "shell_rms": rms_per_shell,
        "mean_adjacent_cosine": float(sum(adjacent_cosines) / len(adjacent_cosines)) if adjacent_cosines else 1.0,
        "adjacent_cosines": adjacent_cosines,
    }


def _encode_sensory_cached_step(
    params: Dict[str, jnp.ndarray],
    tok_ids: jnp.ndarray,
    pos_offset: Union[int, jnp.ndarray],
    sens_k_buf: jnp.ndarray,
    sens_v_buf: jnp.ndarray,
    valid_mask: jnp.ndarray,
    config: Optional[ModelConfigV6] = None,
    cache_slot: Optional[Union[int, jnp.ndarray]] = None,
    engram_ctx_tokens: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray, jnp.ndarray]:
    """Single-token sensory forward pass with causal KV cache over prior sensory tokens."""
    w_emb = params["sensory.embedding.weight"]
    x = w_emb[tok_ids]  # [B, 1, D]
    B, _, D = x.shape
    num_heads = config.num_heads if config is not None else 8
    head_dim = D // num_heads

    pos_off_arr = jnp.asarray(pos_offset, dtype=jnp.int32)
    rope_pos = pos_off_arr[:, None] if pos_off_arr.ndim == 1 else pos_off_arr

    if "sensory.pos_embed.weight" in params:
        pos_tbl = params["sensory.pos_embed.weight"]
        max_p = pos_tbl.shape[0]
        pos_id = jnp.clip(pos_off_arr, 0, max_p - 1)
        in_table = (pos_off_arr < max_p).astype(pos_tbl.dtype)
        if pos_off_arr.ndim == 1:
            pos_vec = (pos_tbl[pos_id] * in_table[:, None])[:, None, :]
        else:
            pos_vec = (pos_tbl[pos_id] * in_table)[None, None, :]
        x = x + pos_vec.astype(x.dtype)

    h = rms_norm(x, params["sensory.norm_in.weight"])
    h_swiglu = swiglu(
        h,
        params["sensory.swiglu.fc_gate.weight"],
        params["sensory.swiglu.fc_val.weight"],
        params["sensory.swiglu.fc_down.weight"],
        use_swiglu=getattr(config, "use_swiglu", True),
    )
    flux = rms_norm(x + h_swiglu, params["sensory.norm_out.weight"])
    use_rope_cfg = bool(config is not None and getattr(config, "use_rope", True))
    rope_theta = config.rope_theta if config is not None else 500000.0
    slot_raw = pos_off_arr if cache_slot is None else jnp.asarray(cache_slot, dtype=jnp.int32)
    slot = jnp.clip(slot_raw, 0, sens_k_buf.shape[3] - 1)

    if "sensory.out_self.weight" in params and getattr(config, "use_sensory_self_attn", True):
        h_ctx = rms_norm(flux, params["sensory.ctx_norm.weight"])
        q_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.q_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        k_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.k_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        v_s = jnp.swapaxes(jnp.matmul(h_ctx, params["sensory.v_self.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
        if use_rope_cfg:
            q_s = apply_rope(q_s, rope_pos, theta=rope_theta)
            k_s = apply_rope(k_s, rope_pos, theta=rope_theta)
        if slot.ndim == 1:
            b_idx = jnp.arange(B, dtype=jnp.int32)
            kb0 = sens_k_buf[0].at[b_idx, :, slot, :].set(k_s[:, :, 0, :].astype(sens_k_buf.dtype))
            vb0 = sens_v_buf[0].at[b_idx, :, slot, :].set(v_s[:, :, 0, :].astype(sens_v_buf.dtype))
        else:
            kb0 = lax.dynamic_update_slice(sens_k_buf[0], k_s.astype(sens_k_buf.dtype), (0, 0, slot, 0))
            vb0 = lax.dynamic_update_slice(sens_v_buf[0], v_s.astype(sens_v_buf.dtype), (0, 0, slot, 0))
        sens_k_buf = sens_k_buf.at[0].set(kb0)
        sens_v_buf = sens_v_buf.at[0].set(vb0)
        scores = jnp.matmul(q_s, jnp.swapaxes(kb0, -1, -2)) / math.sqrt(head_dim)
        scores = jnp.where(valid_mask, scores, -1e4)
        attn_w = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(flux.dtype)
        ctx = jnp.swapaxes(jnp.matmul(attn_w, vb0), 1, 2).reshape(B, 1, D)
        flux = flux + jnp.matmul(ctx, params["sensory.out_self.weight"].T)

    if "engram.table.weight" in params and (config is None or getattr(config, "use_engram", True)):
        eg_step = compute_engram_step_jax(params, tok_ids, engram_ctx_tokens, config=config)
        flux = flux + eg_step.astype(flux.dtype)

    num_sens_layers = getattr(config, "num_sensory_layers", 1) if config is not None else 1
    if num_sens_layers > 1:
        for idx in range(num_sens_layers - 1):
            pfx = f"sensory_dnn.extra_layers.{idx}."
            if f"{pfx}norm1.weight" not in params:
                pfx = f"sensory.extra_layers.{idx}."
            if f"{pfx}norm1.weight" in params:
                h_l = rms_norm(flux, params[f"{pfx}norm1.weight"])
                q_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}q_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                k_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}k_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                v_l = jnp.swapaxes(jnp.matmul(h_l, params[f"{pfx}v_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
                if use_rope_cfg:
                    q_l = apply_rope(q_l, rope_pos, theta=rope_theta)
                    k_l = apply_rope(k_l, rope_pos, theta=rope_theta)
                if slot.ndim == 1:
                    b_idx = jnp.arange(B, dtype=jnp.int32)
                    kbi = sens_k_buf[idx + 1].at[b_idx, :, slot, :].set(k_l[:, :, 0, :].astype(sens_k_buf.dtype))
                    vbi = sens_v_buf[idx + 1].at[b_idx, :, slot, :].set(v_l[:, :, 0, :].astype(sens_v_buf.dtype))
                else:
                    kbi = lax.dynamic_update_slice(sens_k_buf[idx + 1], k_l.astype(sens_k_buf.dtype), (0, 0, slot, 0))
                    vbi = lax.dynamic_update_slice(sens_v_buf[idx + 1], v_l.astype(sens_v_buf.dtype), (0, 0, slot, 0))
                sens_k_buf = sens_k_buf.at[idx + 1].set(kbi)
                sens_v_buf = sens_v_buf.at[idx + 1].set(vbi)
                scores_l = jnp.matmul(q_l, jnp.swapaxes(kbi, -1, -2)) / math.sqrt(head_dim)
                scores_l = jnp.where(valid_mask, scores_l, -1e4)
                attn_w_l = jax.nn.softmax(scores_l.astype(jnp.float32), axis=-1).astype(flux.dtype)
                ctx_l = jnp.swapaxes(jnp.matmul(attn_w_l, vbi), 1, 2).reshape(B, 1, D)
                flux = flux + jnp.matmul(ctx_l, params[f"{pfx}out_proj.weight"].T)
                h2 = rms_norm(flux, params[f"{pfx}norm2.weight"])
                flux = flux + swiglu(
                    h2,
                    params[f"{pfx}swiglu.fc_gate.weight"],
                    params[f"{pfx}swiglu.fc_val.weight"],
                    params[f"{pfx}swiglu.fc_down.weight"],
                    use_swiglu=getattr(config, "use_swiglu", True),
                )
        flux = rms_norm(flux, params["sensory.norm_out.weight"])

    k = jnp.swapaxes(jnp.matmul(flux, params["sensory.k_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
    v = jnp.swapaxes(jnp.matmul(flux, params["sensory.v_proj.weight"].T).reshape(B, 1, num_heads, head_dim), 1, 2)
    return flux, (k, v), sens_k_buf, sens_v_buf


# ---------------------------------------------------------------------------
# Lazy backward-compatible re-exports from `src.jax.kv_generation` (PEP 562)
# Avoids circular imports regardless of whether callers import `v6_model`
# or `kv_generation` first.
# ---------------------------------------------------------------------------
_KV_GENERATION_EXPORTS: Tuple[str, ...] = (
    "_broadcast_prefill_to_n",
    "_extract_normalized_answer_text",
    "_parse_skeleton_points",
    "_prefill_single_prompt_jax",
    "_propose_mtp_draft_jax",
    "_sample_per_stream_with_logprob",
    "_speculative_accept_step",
    "build_fast_generate_fn",
    "compute_temporal_gates_jax",
    "emit_tri_head_logits_jax",
    "generate_best_of_n_speculative_jax",
    "generate_causal_prefill_jax",
    "generate_closed_loop_tool_jax",
    "generate_skeleton_of_thought_jax",
    "generate_text_jax",
    "generate_tri_stream_jax",
)


def __getattr__(name: str) -> Any:
    if name == "training_rollout":
        try:
            from . import v6_training_rollout as _v6_tr
        except ImportError:
            from src.jax import v6_training_rollout as _v6_tr
        globals()["training_rollout"] = _v6_tr.training_rollout
        return _v6_tr.training_rollout
    if name in _KV_GENERATION_EXPORTS:
        try:
            from . import kv_generation as _kv_gen
        except ImportError:
            from src.jax import kv_generation as _kv_gen
        for _sym in _KV_GENERATION_EXPORTS:
            if hasattr(_kv_gen, _sym):
                globals()[_sym] = getattr(_kv_gen, _sym)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(_KV_GENERATION_EXPORTS) | {"training_rollout"})
