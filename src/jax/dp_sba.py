"""
CerebroSpheroid V6: Dual-Pathway Selective Book-Attention (`DP-SBA`)
====================================================================

Mirrors human reading: skim filler into a compact gist (Pathway 1, O(L)), then
open the exact book page to verify critical facts verbatim on demand (Pathway 2).

1. Salience-Gated Ingestion (Filler Filtering):
   `s_t = sigmoid(w_s^T RMSNorm(h_t) + gamma * H_t + b_s)`
   Combines hidden state content with predictive entropy/surprise `H_t` so
   entities, digits, definitions, code signatures, and `<think>` conclusions
   are written as raw, unmodified `(K, V)` into a static-shaped paged **KV Book**
   (`page_size = 32`).
2. Table-of-Contents (TOC) Indexing:
   Each page stores one compact summary key `k_page` (`[B, num_pages, H, D_h]`)
   via attention-weighted pooling, compressing 64K tokens into ~200-300 pages.
3. Pathway 2 — On-Demand "Open the Book" Verification:
   Triggered inside `thinking_cycles` (Cycle 0 = fast gist; Cycle 1+ / high
   uncertainty = query TOC keys, open the top-`m` pages, and run exact full
   cross-attention over those unmodified raw `(K, V)` tokens).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp


def _rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 / rms * weight.astype(jnp.float32)).astype(x.dtype)


def init_dp_sba_params(
    key: jax.Array,
    surface_dim: int,
    num_heads: int,
    dtype: jnp.dtype = jnp.float32,
) -> Dict[str, jnp.ndarray]:
    """Initialize Dual-Pathway Selective Book-Attention (`DP-SBA`) parameters."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    head_dim = surface_dim // num_heads
    std = 1.0 / math.sqrt(float(surface_dim))
    return {
        "sba.norm.weight": jnp.ones((surface_dim,), dtype=dtype),
        "sba.salience_w": jax.random.normal(k1, (surface_dim,), dtype=dtype) * (0.1 * std),
        "sba.salience_entropy_gamma": jnp.array(0.5, dtype=jnp.float32),
        "sba.salience_bias": jnp.array(-0.5, dtype=jnp.float32),
        # Compact TOC pooling scorer over raw K within each page
        "sba.toc_score_w": jax.random.normal(k2, (head_dim,), dtype=dtype) * (0.1 / math.sqrt(float(head_dim))),
        # Verification query & output projection
        "sba.q_proj.weight": jax.random.normal(k3, (surface_dim, surface_dim), dtype=dtype) * std,
        "sba.o_proj.weight": jax.random.normal(k4, (surface_dim, surface_dim), dtype=dtype) * std,
        # Small non-zero sigmoid gate init (-2.0 => ~0.12) so upstream sba.* gets live Step-0 grads
        "sba.verify_gate": jnp.array(-2.0, dtype=jnp.float32),
    }


def compute_salience_scores_jax(
    params: Dict[str, jnp.ndarray],
    h: jnp.ndarray,
    entropy: Optional[jnp.ndarray] = None,
    valid_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Compute per-token salience scores `s_t in [0, 1]` combining hidden state + entropy.

    Args:
        params: Dict containing `sba.*` weights.
        h: Hidden states `[B, L, D]`.
        entropy: Optional predictive entropy/surprise `[B, L]` (>= 0).
        valid_mask: Optional `[B, L]` mask (1=valid, 0=pad).

    Returns:
        salience: `[B, L]` float32 scores in `[0, 1]`.
    """
    h_norm = _rms_norm(h, params["sba.norm.weight"]).astype(jnp.float32)
    logits = jnp.einsum("bld,d->bl", h_norm, params["sba.salience_w"].astype(jnp.float32))
    logits = logits + params["sba.salience_bias"].astype(jnp.float32)
    if entropy is not None:
        gamma = jnp.abs(params["sba.salience_entropy_gamma"].astype(jnp.float32))
        logits = logits + gamma * entropy.astype(jnp.float32)
    scores = jax.nn.sigmoid(logits)
    if valid_mask is not None:
        scores = scores * valid_mask.astype(jnp.float32)
    return scores


def build_paged_kv_book_jax(
    params: Dict[str, jnp.ndarray],
    k: jnp.ndarray,
    v: jnp.ndarray,
    salience: jnp.ndarray,
    page_size: int = 32,
    valid_mask: Optional[jnp.ndarray] = None,
) -> Dict[str, jnp.ndarray]:
    """Pack raw `(K, V)` into a static paged KV Book with Table-of-Contents (TOC) keys.

    Args:
        params: Dict containing `sba.toc_score_w`.
        k: Raw keys `[B, H, L, D_h]`.
        v: Raw values `[B, H, L, D_h]`.
        salience: Per-token salience `[B, L]` in `[0, 1]`.
        page_size: Tokens per page (default 32).
        valid_mask: Optional `[B, L]` mask (1=valid, 0=pad).

    Returns:
        Dict with:
          - `k_pages`: `[B, P, S, H, D_h]` unmodified raw keys per page
          - `v_pages`: `[B, P, S, H, D_h]` unmodified raw values per page
          - `salience_pages`: `[B, P, S]` per-slot salience
          - `valid_pages`: `[B, P, S]` valid slot mask
          - `toc_keys`: `[B, P, H, D_h]` compact page summary keys for O(P) lookup
          - `page_salience`: `[B, P]` max salience per page
    """
    bsz, num_heads, seq_len, head_dim = k.shape
    s = int(page_size)
    num_pages = (seq_len + s - 1) // s
    pad_len = num_pages * s - seq_len

    if valid_mask is None:
        vm = jnp.ones((bsz, seq_len), dtype=jnp.float32)
    else:
        vm = valid_mask.astype(jnp.float32)

    if pad_len > 0:
        k = jnp.pad(k, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        salience = jnp.pad(salience, ((0, 0), (0, pad_len)))
        vm = jnp.pad(vm, ((0, 0), (0, pad_len)))

    # Reshape into [B, P, S, H, D_h] preserving raw unmodified (K, V)
    k_pages = jnp.transpose(k.reshape(bsz, num_heads, num_pages, s, head_dim), (0, 2, 3, 1, 4))
    v_pages = jnp.transpose(v.reshape(bsz, num_heads, num_pages, s, head_dim), (0, 2, 3, 1, 4))
    sal_pages = salience.reshape(bsz, num_pages, s)
    val_pages = vm.reshape(bsz, num_pages, s)

    # Attention-weighted TOC summary key per page (biased by salience so needles dominate page summary)
    toc_w = params["sba.toc_score_w"].astype(jnp.float32)
    slot_scores = jnp.einsum("bpshd,d->bpsh", k_pages.astype(jnp.float32), toc_w)
    # Boost salient slots directly in the TOC summary
    slot_scores = slot_scores + 4.0 * sal_pages[:, :, :, None]
    slot_scores = jnp.where(val_pages[:, :, :, None] > 0.5, slot_scores, -1e9)
    slot_weights = jax.nn.softmax(slot_scores, axis=2)  # [B, P, S, H]
    toc_keys = jnp.einsum("bpsh,bpshd->bphd", slot_weights, k_pages.astype(jnp.float32)).astype(k.dtype)

    page_salience = jnp.max(sal_pages * val_pages, axis=-1)  # [B, P]

    return {
        "k_pages": k_pages,
        "v_pages": v_pages,
        "salience_pages": sal_pages,
        "valid_pages": val_pages,
        "toc_keys": toc_keys,
        "page_salience": page_salience,
    }


def open_book_verify_jax(
    params: Dict[str, jnp.ndarray],
    query_state: jnp.ndarray,
    book: Dict[str, jnp.ndarray],
    top_m_pages: int = 4,
    num_heads: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pathway 2: Query TOC keys, open top-`m` pages, and run exact cross-attention.

    Args:
        params: Dict containing `sba.q_proj.weight`, `sba.o_proj.weight`, `sba.verify_gate`.
        query_state: Current deliberating core/query state `[B, Q, D]`.
        book: Output dict from `build_paged_kv_book_jax`.
        top_m_pages: Number of raw book pages to open verbatim (default 4).
        num_heads: Number of attention heads matching `book["k_pages"]`.

    Returns:
        verified_delta: Gated verification update `[B, Q, D]`.
        top_page_indices: `[B, Q, m]` indices of the opened book pages.
    """
    bsz, q_len, dim = query_state.shape
    head_dim = dim // num_heads
    num_pages = book["toc_keys"].shape[1]
    page_size = book["k_pages"].shape[2]
    m = min(int(top_m_pages), int(num_pages))

    q_flat = jnp.einsum("bqd,df->bqf", query_state, params["sba.q_proj.weight"])
    q = q_flat.reshape(bsz, q_len, num_heads, head_dim)  # [B, Q, H, D_h]

    # Step 1: Compact TOC lookup over ~P pages (head-averaged cosine/dot relevance)
    toc_k = book["toc_keys"]  # [B, P, H, D_h]
    scale = 1.0 / math.sqrt(float(head_dim))
    page_logits = jnp.einsum("bqhd,bphd->bqp", q, toc_k.astype(q.dtype), preferred_element_type=jnp.float32) * (scale / math.sqrt(float(num_heads)))
    # Mild salience prior so empty/filler pages never crowd out salient needle pages
    page_valid = (jnp.sum(book["valid_pages"], axis=-1) > 0.0)  # [B, P]
    page_logits = page_logits + 0.5 * book["page_salience"][:, None, :]
    page_logits = jnp.where(page_valid[:, None, :], page_logits, -1e9)

    _, top_page_indices = jax.lax.top_k(page_logits, k=m)  # [B, Q, m]

    # Step 2: Gather raw unmodified (K, V) from the opened top-m pages
    # k_pages: [B, P, S, H, D_h] -> selected: [B, Q, m*S, H, D_h]
    def _gather_batch(kp, vp, valp, idx_q):
        # kp: [P, S, H, D_h], idx_q: [Q, m]
        sel_k = kp[idx_q]  # [Q, m, S, H, D_h]
        sel_v = vp[idx_q]
        sel_val = valp[idx_q]  # [Q, m, S]
        return (
            sel_k.reshape(q_len, m * page_size, num_heads, head_dim),
            sel_v.reshape(q_len, m * page_size, num_heads, head_dim),
            sel_val.reshape(q_len, m * page_size),
        )

    sel_k, sel_v, sel_valid = jax.vmap(_gather_batch)(
        book["k_pages"],
        book["v_pages"],
        book["valid_pages"],
        top_page_indices,
    )  # [B, Q, m*S, H, D_h]

    # Step 3: Exact full cross-attention over unmodified raw (K, V)
    attn_logits = jnp.einsum("bqhd,bqthd->bqht", q, sel_k.astype(q.dtype), preferred_element_type=jnp.float32) * scale
    attn_logits = jnp.where(sel_valid[:, :, None, :] > 0.5, attn_logits, -1e9)
    attn_weights = jax.nn.softmax(attn_logits, axis=-1)  # [B, Q, H, m*S]
    ctx = jnp.einsum("bqht,bqthd->bqhd", attn_weights.astype(sel_v.dtype), sel_v, preferred_element_type=jnp.float32)
    ctx_flat = ctx.reshape(bsz, q_len, dim).astype(query_state.dtype)

    out = jnp.einsum("bqd,df->bqf", ctx_flat, params["sba.o_proj.weight"])
    gate = jax.nn.sigmoid(params["sba.verify_gate"]).astype(out.dtype)
    return gate * out, top_page_indices
