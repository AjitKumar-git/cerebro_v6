"""
CerebroSpheroid V6: Shortcut Tracts, Dynamic MoT & Shell Balance (`src/jax/v6_tracts_mot.py`)
=============================================================================================

Standalone helper module extracted verbatim from `src/jax/v6_model.py`.
All symbols are re-exported from `src.jax.v6_model` for full backward compatibility.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import lax

try:
    from ..v6_config import ModelConfigV6
except ImportError:
    from src.v6_config import ModelConfigV6


def _effective_sync_inward_alphas(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
    dtype: Any,
) -> jnp.ndarray:
    """Clamps core.sync_inward_alpha logits above sync_inward_alpha_min before sigmoid so inward shells stay open."""
    alpha_min = float(getattr(config, "sync_inward_alpha_min", -0.5)) if config is not None else -0.5
    raw_alpha = params["core.sync_inward_alpha"].astype(jnp.float32)
    return jax.nn.sigmoid(jnp.maximum(raw_alpha, alpha_min)).astype(dtype)


def _effective_shell_gains(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
    dtype: Any,
) -> jnp.ndarray:
    """Clamps core.shell_gains above shell_gain_min with STE so gradients stay alive at the floor."""
    gain_min = float(getattr(config, "shell_gain_min", 0.20)) if config is not None else 0.20
    g_raw = params["core.shell_gains"].astype(jnp.float32)
    g_clamped = jnp.maximum(g_raw, gain_min)
    return (g_raw + lax.stop_gradient(g_clamped - g_raw)).astype(dtype)


def _unit_rms_norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Parameter-free float32 unit-RMS normalization for scale-invariant branch balancing."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype)


def _softcap_shortcut_logits(
    logits_f32: jnp.ndarray,
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Smooth Gemma-2 tanh soft-capping on shortcut router logits (bounded with non-zero gradient everywhere)."""
    cap = float(getattr(config, "shortcut_logit_softcap", 4.0)) if config is not None else 4.0
    if cap <= 0.0:
        return logits_f32
    return cap * jnp.tanh(logits_f32 / cap)


def _route_dynamic_mot_simplex(
    raw_logits_f32: jnp.ndarray,
    config: Optional[ModelConfigV6],
    dropout_key: Optional[jax.Array],
    is_low_rank: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Routes per-token dynamic MoT on the exact probability simplex (sum(tok_gates) == 1.0).

    Uses smooth tanh logit soft-capping, logit-space tract dropout (no variance spikes), and
    renormalized Top-k softmax so total shortcut conductance is invariant to k_tok and T and
    matches the Switch-style load-balancing softmax distribution identically.
    """
    t_total = int(raw_logits_f32.shape[-1])
    soft_logits = _softcap_shortcut_logits(raw_logits_f32, config)
    route_logits = soft_logits
    if dropout_key is not None and config is not None:
        drop_p = float(getattr(config, "shortcut_dropout_rate", 0.0))
        if 0.0 < drop_p < 1.0 and t_total > 1:
            keep_p = 1.0 - drop_p
            mask_shape = (1,) * max(0, soft_logits.ndim - 1) + (t_total,)
            keep_mask = jax.random.bernoulli(dropout_key, p=keep_p, shape=mask_shape)
            any_kept = jnp.any(keep_mask, axis=-1, keepdims=True)
            keep_mask = jnp.where(any_kept, keep_mask, jnp.ones_like(keep_mask))
            route_logits = jnp.where(keep_mask, soft_logits, -1e4)
    if config is not None and getattr(config, "use_sparse_mot", False):
        k_tok, m_blk = _resolve_mot_top_k(t_total, config, is_low_rank=is_low_rank)
        if k_tok < t_total:
            _, topk_idx = lax.top_k(route_logits, k_tok)
            tok_mask = jnp.sum(jax.nn.one_hot(topk_idx, t_total, dtype=jnp.float32), axis=-2)
            masked_logits = jnp.where(tok_mask > 0.0, route_logits, -1e9)
            tok_gates = jax.nn.softmax(masked_logits, axis=-1) * tok_mask
        else:
            tok_mask = jnp.ones_like(soft_logits)
            tok_gates = jax.nn.softmax(route_logits, axis=-1)
    else:
        m_blk = t_total
        tok_mask = jnp.ones_like(soft_logits)
        tok_gates = jax.nn.softmax(route_logits, axis=-1)
    return tok_gates, tok_mask, soft_logits, m_blk


def _compute_fast_exit_gate(
    h_top: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
    dropout_key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Computes per-token conditional easy-token activation probability p_easy in (0, 1) from outer Shell K-1.

    Easy tokens drive p_easy -> 1 (activating the 1-shell fast-output reflex axon and attenuating deep cortical
    axonal links); hard tokens keep p_easy -> 0 (forcing full K-shell cascade + full bounded-span cortical tracts).
    During training (dropout_key is not None), randomly zeroes p_easy on a small fraction of tokens without
    rescaling above 1.0 so deep middle shells remain calibrated on all token types.
    """
    d_dim = float(h_top.shape[-1])
    w_gate = params["core.shortcut_fast_gate.weight"].astype(h_top.dtype)
    b_gate = params["core.shortcut_fast_gate.bias"].astype(jnp.float32)
    raw_logit = (jnp.einsum("...d,d->...", h_top, w_gate, preferred_element_type=jnp.float32) / math.sqrt(d_dim)) + b_gate[0]
    logit = _softcap_shortcut_logits(raw_logit, config)
    p_easy = jax.nn.sigmoid(logit)
    if dropout_key is not None and config is not None:
        drop_p = min(0.25, max(0.0, float(getattr(config, "shortcut_dropout_rate", 0.15))))
        if 0.0 < drop_p < 1.0:
            keep = jax.random.bernoulli(dropout_key, p=(1.0 - drop_p), shape=p_easy.shape).astype(jnp.float32)
            p_easy = p_easy * keep
    return p_easy, logit


def _apply_fast_exit_axon(
    s_top_out: jnp.ndarray,
    h_top: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """Low-rank 1-shell fast-output reflex axon projecting outer mantle state directly into readout space."""
    w_down = params["core.shortcut_fast_down"]
    w_up = params["core.shortcut_fast_up"]
    delta = jnp.matmul(jnp.matmul(h_top, w_down), w_up)
    return (s_top_out + delta).astype(s_top_out.dtype)


def _project_shell_pool(
    sp_pre: jnp.ndarray,
    w_shell_t: jnp.ndarray,
    w_shell_scaled: jnp.ndarray,
    shell_scale_dt: jnp.ndarray,
    use_balanced: bool,
) -> jnp.ndarray:
    """Projects multi-shell pool into motor space, optionally RMS-balanced to match core & resonance variance."""
    if use_balanced:
        return (_unit_rms_norm(jnp.matmul(sp_pre, w_shell_t)) * shell_scale_dt).astype(sp_pre.dtype)
    return jnp.matmul(sp_pre, w_shell_scaled)


def _effective_shortcut_mix_scale(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
    dtype: Any,
) -> jnp.ndarray:
    """Smoothly bounds core.shortcut_mix_scale below shortcut_mix_max via tanh ceiling (non-zero gradient everywhere)."""
    mix_max = max(0.01, float(getattr(config, "shortcut_mix_max", 0.20)) if config is not None else 0.20)
    raw_s = jnp.maximum(
        params.get("core.shortcut_mix_scale", jnp.array(0.05, dtype=jnp.float32)).astype(jnp.float32),
        0.005,
    )
    return (mix_max * jnp.tanh(raw_s / mix_max)).astype(dtype)


def _effective_shortcut_gate(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Clips static core.shortcut_gate logits into [shortcut_gate_min, shortcut_gate_max] so tracts stay unsaturated."""
    g_min = float(getattr(config, "shortcut_gate_min", -2.5)) if config is not None else -2.5
    g_max = float(getattr(config, "shortcut_gate_max", 2.0)) if config is not None else 2.0
    return jnp.clip(params["core.shortcut_gate"].astype(jnp.float32), g_min, max(g_min + 0.1, g_max))


def _cap_shortcut_conductances(
    gates_f32: jnp.ndarray,
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Caps total active shortcut conductance per token along axis -1 at shortcut_flux_cap (exact pass-through below cap)."""
    flux_cap = float(getattr(config, "shortcut_flux_cap", 4.0)) if config is not None else 4.0
    if flux_cap <= 0.0:
        return gates_f32
    total = jnp.sum(gates_f32, axis=-1, keepdims=True)
    scale = jnp.minimum(1.0, flux_cap / jnp.maximum(total, 1e-6))
    return gates_f32 * scale


def _apply_shortcut_tract_dropout(
    cond_f32: jnp.ndarray,
    config: Optional[ModelConfigV6],
    dropout_key: Optional[jax.Array],
) -> jnp.ndarray:
    """Applies per-tract inverted Bernoulli dropout along axis -1 during training so dominant shortcuts cannot bypass middle shells."""
    if dropout_key is None or config is None:
        return cond_f32
    drop_p = float(getattr(config, "shortcut_dropout_rate", 0.0))
    if drop_p <= 0.0 or drop_p >= 1.0:
        return cond_f32
    keep_p = 1.0 - drop_p
    mask_shape = (1,) * max(0, cond_f32.ndim - 1) + (cond_f32.shape[-1],)
    keep_mask = jax.random.bernoulli(dropout_key, p=keep_p, shape=mask_shape).astype(jnp.float32)
    return cond_f32 * (keep_mask / keep_p)


def _resolve_mot_top_k(
    num_tracts: int,
    config: Optional[ModelConfigV6],
    is_low_rank: bool = False,
) -> Tuple[int, int]:
    """Resolves (k_tok, m_blk) for input-conditioned dynamic MoT."""
    t_total = max(1, int(num_tracts))
    top_k_cfg = int(getattr(config, "top_k_tracts", 16) or 16) if config is not None else 16
    tok_cfg = int(getattr(config, "mot_token_top_k", 0) or 0) if config is not None else 0
    if tok_cfg > 0:
        k_tok = min(t_total, tok_cfg)
    else:
        k_tok = min(t_total, max(1, min(top_k_cfg, max(4, top_k_cfg // 2))))
    blk_cfg = int(getattr(config, "mot_block_top_k", 0) or 0) if config is not None else 0
    if blk_cfg > 0:
        m_blk = min(t_total, max(k_tok, blk_cfg))
    elif is_low_rank:
        # Low-rank D/8 tracts are 4x cheaper than full-rank: run all T<=64 densely, or >=64 candidates for T>=128
        m_blk = t_total if t_total <= 64 else min(t_total, max(top_k_cfg * 2, 64))
    else:
        m_blk = min(t_total, max(k_tok, top_k_cfg, int(round(top_k_cfg * 1.5))))
    return k_tok, m_blk


def _compute_mot_balance_loss(
    logits_f32: jnp.ndarray,
    tok_mask_f32: jnp.ndarray,
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Switch-style load-balancing regularizer T * sum(stop_grad(f_m) * P_m) - 1 over all T tracts."""
    if config is None:
        return jnp.array(0.0, dtype=jnp.float32)
    w = float(getattr(config, "mot_balance_loss_weight", 0.0))
    t_tracts = int(logits_f32.shape[-1])
    if w <= 0.0 or t_tracts < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    probs = jax.nn.softmax(logits_f32, axis=-1)
    reduce_axes = tuple(range(logits_f32.ndim - 1))
    p_mean = jnp.mean(probs, axis=reduce_axes)
    tok_frac = tok_mask_f32 / jnp.maximum(jnp.sum(tok_mask_f32, axis=-1, keepdims=True), 1.0)
    f_mean = lax.stop_gradient(jnp.mean(tok_frac, axis=reduce_axes))
    load_bal = jnp.maximum(float(t_tracts) * jnp.sum(f_mean * p_mean) - 1.0, 0.0)
    return jnp.asarray(w, dtype=jnp.float32) * load_bal


def _contract_shortcut_tracts(
    src_acts: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    tract_idx: Optional[jnp.ndarray] = None,
    token_major: bool = False,
) -> jnp.ndarray:
    """Contracts shortcut tracts using either low-rank [T,D,r]+[T,r,D] or canonical full-rank [T,D,D] weights.
    When `token_major=True`, expects `src_acts` of shape `[M, N_tok, D]` and lowers directly to M batched
    contiguous `[N_tok, D] @ [D, E]` MXU matmuls with zero 4D HBM transposes."""
    if "core.shortcut_down" in params and "core.shortcut_up" in params:
        w_down = params["core.shortcut_down"] if tract_idx is None else params["core.shortcut_down"][tract_idx]
        w_up = params["core.shortcut_up"] if tract_idx is None else params["core.shortcut_up"][tract_idx]
        if token_major:
            return jnp.matmul(jnp.matmul(src_acts, w_down), w_up)
        if src_acts.ndim == 4:
            mid = jnp.einsum("bmtd,mdr->bmtr", src_acts, w_down)
            return jnp.einsum("bmtr,mrd->bmtd", mid, w_up)
        mid = jnp.einsum("btd,tdr->btr", src_acts, w_down)
        return jnp.einsum("btr,trd->btd", mid, w_up)
    w_full = params["core.shortcut_weight"] if tract_idx is None else params["core.shortcut_weight"][tract_idx]
    if token_major:
        return jnp.matmul(src_acts, w_full)
    if src_acts.ndim == 4:
        return jnp.einsum("bmtd,mde->bmte", src_acts, w_full)
    return jnp.einsum("btd,tde->bte", src_acts, w_full)


def _compute_shell_balance_loss(
    params: Dict[str, jnp.ndarray],
    config: Optional[ModelConfigV6],
) -> jnp.ndarray:
    """Normalized reverse-KL anti-starvation regularizer on motor.shell_score (0 when uniform, >0 when shells starve)."""
    if config is None:
        return jnp.array(0.0, dtype=jnp.float32)
    w = float(getattr(config, "shell_balance_loss_weight", 0.0))
    if w <= 0.0 or "motor.shell_score" not in params:
        return jnp.array(0.0, dtype=jnp.float32)
    scores = params["motor.shell_score"].astype(jnp.float32)
    k_shells = int(scores.shape[0])
    if k_shells < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    log_probs = jax.nn.log_softmax(scores, axis=0)
    log_k = math.log(float(k_shells))
    rev_kl = jnp.maximum(-jnp.mean(log_probs) - log_k, 0.0) / max(log_k, 1e-6)
    return jnp.asarray(w, dtype=jnp.float32) * rev_kl


def _apply_shortcut_tracts(
    state_radial: jnp.ndarray,
    h_rad: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    src_idx: jnp.ndarray,
    dst_idx: jnp.ndarray,
    s_mix: jnp.ndarray,
    st_dtype: Any,
    config: Optional[ModelConfigV6],
    shortcut_dropout_key: Optional[jax.Array] = None,
    cond_scale: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Applies small-world shortcut tracts with optional source-shell input-conditioned dynamic MoT & low-rank support."""
    t_total = int(params["core.shortcut_gate"].shape[0])
    is_low_rank = ("core.shortcut_down" in params) and ("core.shortcut_up" in params)
    use_dyn_mot = (
        config is not None
        and getattr(config, "use_dynamic_mot", False)
        and ("core.shortcut_router.weight" in params)
    )
    if use_dyn_mot:
        B = h_rad.shape[0]
        D = h_rad.shape[-1]
        router_w_dt = params["core.shortcut_router.weight"].astype(st_dtype)  # [T, D]
        h_src_all = h_rad[:, src_idx, :]  # [B, T, D]
        dyn_logits = jnp.einsum("btd,td->bt", h_src_all.astype(st_dtype), router_w_dt, preferred_element_type=jnp.float32) / math.sqrt(float(D))
        raw_logits_bt = params["core.shortcut_gate"].astype(jnp.float32)[None, :] + dyn_logits  # [B, T]
        tok_gates, _, _, m_blk = _route_dynamic_mot_simplex(
            raw_logits_bt, config, shortcut_dropout_key, is_low_rank=is_low_rank
        )
        if cond_scale is not None:
            tok_gates = tok_gates * cond_scale.astype(jnp.float32)[:, None]
        if getattr(config, "use_sparse_mot", False):
            k_tok, _ = _resolve_mot_top_k(t_total, config, is_low_rank=is_low_rank)
            m_sel = k_tok if B == 1 else m_blk
            if m_sel < t_total:
                _, sel_idx = lax.top_k(jnp.sum(tok_gates, axis=0), m_sel)
                sel_src = src_idx[sel_idx]
                sel_dst = dst_idx[sel_idx]
                src_acts = h_rad[:, sel_src, :]
                sel_gates = tok_gates[:, sel_idx].astype(st_dtype)
                shortcut_flux = _contract_shortcut_tracts(src_acts, params, sel_idx) * sel_gates[:, :, None]
                return state_radial.at[:, sel_dst, :].add(s_mix * shortcut_flux).astype(st_dtype)
        shortcut_flux = _contract_shortcut_tracts(h_src_all, params, None) * tok_gates.astype(st_dtype)[:, :, None]
        return state_radial.at[:, dst_idx, :].add(s_mix * shortcut_flux).astype(st_dtype)

    cond_f32 = _apply_shortcut_tract_dropout(
        jax.nn.sigmoid(_effective_shortcut_gate(params, config)),
        config,
        shortcut_dropout_key,
    )
    if config is not None and getattr(config, "use_sparse_mot", False):
        k_val = min(int(getattr(config, "top_k_tracts", 8)), cond_f32.shape[0])
        if k_val < cond_f32.shape[0]:
            top_cond_f32, top_idx = lax.top_k(cond_f32, k_val)
            top_cond = _cap_shortcut_conductances(top_cond_f32, config).astype(st_dtype)
            sel_src = src_idx[top_idx]
            sel_dst = dst_idx[top_idx]
            src_acts = h_rad[:, sel_src, :]
            shortcut_flux = _contract_shortcut_tracts(src_acts, params, top_idx) * top_cond[None, :, None]
            if cond_scale is not None:
                shortcut_flux = shortcut_flux * cond_scale.astype(st_dtype)[:, None, None]
            return state_radial.at[:, sel_dst, :].add(s_mix * shortcut_flux).astype(st_dtype)
    conductances = _cap_shortcut_conductances(cond_f32, config).astype(st_dtype)
    src_acts = h_rad[:, src_idx, :]
    shortcut_flux = _contract_shortcut_tracts(src_acts, params, None) * conductances[None, :, None]
    if cond_scale is not None:
        shortcut_flux = shortcut_flux * cond_scale.astype(st_dtype)[:, None, None]
    return state_radial.at[:, dst_idx, :].add(s_mix * shortcut_flux).astype(st_dtype)


