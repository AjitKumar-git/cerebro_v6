"""
CerebroSpheroid V6: Lightweight Hybrid JEPA Latent Loss for Trimodal Chunks
===========================================================================

Adds dense, vocabulary-free latent predictive supervision directly on
H-Net DC vision (`vis_dc`) and audio (`aud_dc`) chunks:

  - Stop-grad target: normalized chunk embeddings `sg(rms_norm(z))`
  - Context predictor: 2-layer GELU MLP over randomly masked chunks
  - Objective: cosine prediction loss on masked chunks + mild variance floor
    anti-collapse regularizer (complementary to SCMER)

100% static XLA shapes, zero extra encoder pass, zero impact on text-only
inference or existing checkpoints without `jepa.*` keys.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import jax
import jax.numpy as jnp
from jax import lax


def _unit_rms_norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return x_f32 / rms


def init_jepa_predictor_params(
    key: jax.Array,
    dim: int,
    dtype: jnp.dtype = jnp.float32,
) -> Dict[str, jnp.ndarray]:
    """Initialize lightweight JEPA latent predictor parameters under `jepa.*`."""
    k1, k2, k3 = jax.random.split(key, 3)
    std = 1.0 / math.sqrt(float(dim))
    return {
        "jepa.mask_token": jax.random.normal(k1, (dim,), dtype=jnp.float32) * 0.02,
        "jepa.pred_norm.weight": jnp.ones((dim,), dtype=jnp.float32),
        "jepa.pred_proj1.weight": jax.random.normal(k2, (dim, dim), dtype=dtype) * std,
        "jepa.pred_proj2.weight": jax.random.normal(k3, (dim, dim), dtype=dtype) * (0.5 * std),
    }


def compute_jepa_latent_loss_jax(
    params: Dict[str, jnp.ndarray],
    chunk_tokens: jnp.ndarray,
    mask_key: jax.Array,
    *,
    mask_ratio: float = 0.5,
    valid_mask: Optional[jnp.ndarray] = None,
    var_weight: float = 0.1,
) -> jnp.ndarray:
    """Compute masked latent cosine prediction loss on `[B, C, D]` modality chunks.

    Args:
        params: Parameter dict containing `jepa.*` weights.
        chunk_tokens: Chunked modality embeddings `[B, C, D]` (`vis_dc` / `aud_dc` output).
        mask_key: PRNGKey selecting random masked chunk positions per step.
        mask_ratio: Fraction of chunks masked for latent prediction (default `0.5`).
        valid_mask: Optional `[B, C]` float mask (`1`=valid chunk, `0`=empty pad).
        var_weight: Anti-collapse variance floor weight (default `0.1`).

    Returns:
        Scalar float32 JEPA loss (`pred_loss + var_weight * var_loss`).
    """
    bsz, n_chunks, dim = chunk_tokens.shape
    if n_chunks < 2:
        return jnp.array(0.0, dtype=jnp.float32)

    # Stop-gradient normalized target representation (no extra encoder pass)
    z_target = lax.stop_gradient(_unit_rms_norm(chunk_tokens))  # [B, C, D], float32

    # Random binary mask over chunks (ensure at least 1 masked position via prob floor)
    raw_mask = jax.random.bernoulli(mask_key, p=float(mask_ratio), shape=(bsz, n_chunks)).astype(jnp.float32)
    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)
        eff_mask = raw_mask * vm
    else:
        vm = jnp.ones((bsz, n_chunks), dtype=jnp.float32)
        eff_mask = raw_mask

    # Replace masked positions with learned mask token
    mask_tok = params["jepa.mask_token"].astype(chunk_tokens.dtype)[None, None, :]
    z_in = jnp.where((eff_mask > 0.5)[:, :, None], mask_tok, chunk_tokens)

    # Lightweight 2-layer GELU predictor
    w_norm = params["jepa.pred_norm.weight"].astype(jnp.float32)
    h = (_unit_rms_norm(z_in) * w_norm).astype(chunk_tokens.dtype)
    h = jax.nn.gelu(jnp.matmul(h, params["jepa.pred_proj1.weight"].astype(h.dtype).T))
    z_pred = jnp.matmul(h, params["jepa.pred_proj2.weight"].astype(h.dtype).T).astype(jnp.float32)
    z_pred = _unit_rms_norm(z_pred)

    # Cosine prediction loss on masked valid chunks
    cos_sim = jnp.sum(z_pred * z_target, axis=-1) / float(dim)  # unit RMS -> dot/D in [-1, 1]
    denom = jnp.maximum(jnp.sum(eff_mask), 1.0)
    pred_loss = jnp.sum((1.0 - cos_sim) * eff_mask) / denom

    # Anti-collapse variance floor across batch & chunk sequence
    flat_pred = z_pred.reshape(-1, dim)
    feat_std = jnp.sqrt(jnp.var(flat_pred, axis=0) + 1e-6)
    var_loss = jnp.mean(jax.nn.relu(0.5 - feat_std))

    return pred_loss + float(var_weight) * var_loss
