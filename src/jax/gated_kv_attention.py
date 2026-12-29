"""
CerebroSpheroid V6: Gated Bidirectional Attention & `Input -> KV -> Output`
===========================================================================

Implements a unified single-input architecture for Text, Image, Audio & Video:

  [Unified Input (Text + Image + Audio + Video)]
        │
        ▼  (Gated Bidirectional Attention: per-head learned gate g_h in (0, 1))
  [Rich KV Memory Bank: (K_kv, V_kv)]   <-- prompt acts strictly as KV Builder
        │
        ▼  (Strictly Causal Output Cross-Resonance against KV Bank)
  [Output Tokens: <think> -> <tool_call> -> answer]

Key Properties:
- Smooth interpolation per head between pure causal (`g_h -> 0`) and full
  bidirectional (`g_h -> 1`) within the KV-Builder span.
- Zero future leakage across autoregressive output tokens (`j > i` in output
  region is strictly masked to `-1e9`).
- Works uniformly for Text, Image, Audio, and Video inside one single stream.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp


def init_gated_kv_params(
    key: jax.Array,
    surface_dim: int,
    num_heads: int,
    bi_gate_init: float = -2.0,
    dtype: jnp.dtype = jnp.float32,
) -> Dict[str, jnp.ndarray]:
    """Initialize parameters for the Gated Bidirectional `Input -> KV -> Output` builder.

    `bi_gate_init = -2.0` starts `sigmoid(-2.0) ≈ 0.12` (mostly causal at step 0
    for zero shock, letting each head learn its optimal bidirectional bandwidth).
    """
    k1, k2, k3, k4 = jax.random.split(key, 4)
    std = 1.0 / math.sqrt(float(surface_dim))
    return {
        "kv_bi.norm.weight": jnp.ones((surface_dim,), dtype=dtype),
        "kv_bi.q_proj.weight": jax.random.normal(k1, (surface_dim, surface_dim), dtype=dtype) * std,
        "kv_bi.k_proj.weight": jax.random.normal(k2, (surface_dim, surface_dim), dtype=dtype) * std,
        "kv_bi.v_proj.weight": jax.random.normal(k3, (surface_dim, surface_dim), dtype=dtype) * std,
        "kv_bi.o_proj.weight": jax.random.normal(k4, (surface_dim, surface_dim), dtype=dtype) * std,
        # Per-head learned bidirectional gate logits [H]
        "kv_bi.gate_logits": jnp.full((num_heads,), float(bi_gate_init), dtype=jnp.float32),
    }


def build_gated_bi_bias_jax(
    q_len: int,
    k_len: int,
    gate_logits: jnp.ndarray,
    prefix_len: Optional[int] = None,
    eps: float = 1e-6,
) -> jnp.ndarray:
    """Build additive attention log-bias `[1, H, Q, K]` for Gated Bidirectional attention.

    Rules:
    - Past / self (`j <= i`): `0.0` (always full attention).
    - Future (`j > i`):
      * Both `i` and `j` inside `prefix_len` (KV Builder span):
        additive bias `log(sigmoid(gate_logits[h]) + eps)`.
      * Otherwise (any output token looking forward): strictly `-1e9` (pure causal).
    """
    qi = jnp.arange(q_len, dtype=jnp.int32)[:, None]  # [Q, 1]
    kj = jnp.arange(k_len, dtype=jnp.int32)[None, :]  # [1, K]
    is_future = kj > qi  # [Q, K]

    g_h = jax.nn.sigmoid(gate_logits.astype(jnp.float32))  # [H]
    bi_bias_h = jnp.log(jnp.clip(g_h, eps, 1.0))  # [H], in (log(eps), 0]

    if prefix_len is None:
        in_prefix = jnp.ones((q_len, k_len), dtype=jnp.bool_)
    else:
        p = jnp.asarray(prefix_len, dtype=jnp.int32)
        in_prefix = (qi < p) & (kj < p)

    # Start with zeros everywhere; apply per-head soft gate to in-prefix future,
    # and hard -1e9 mask to out-of-prefix future.
    bias = jnp.zeros((gate_logits.shape[0], q_len, k_len), dtype=jnp.float32)
    soft_future = is_future & in_prefix
    hard_future = is_future & (~in_prefix)
    bias = jnp.where(soft_future[None, :, :], bi_bias_h[:, None, None], bias)
    bias = jnp.where(hard_future[None, :, :], -1e9, bias)
    return bias[None, :, :, :]  # [1, H, Q, K]


def _rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 / rms * weight.astype(jnp.float32)).astype(x.dtype)


def gated_input_to_kv_jax(
    params: Dict[str, jnp.ndarray],
    unified_input: jnp.ndarray,
    num_heads: int,
    valid_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """`Input -> KV` Builder: encode unified multimodal input with Gated Bidirectional attention.

    Args:
        params: Dict containing `kv_bi.*` weights.
        unified_input: `[B, P, D]` unified stream of text + image + audio + video tokens.
        num_heads: Number of attention heads.
        valid_mask: Optional `[B, P]` mask (1=valid, 0=pad).

    Returns:
        kv_hidden: `[B, P, D]` contextually enriched KV-builder representations.
        k_bank: `[B, H, P, D_h]` built KV Bank keys (feeds DP-SBA & output cross-attention).
        v_bank: `[B, H, P, D_h]` built KV Bank values.
    """
    bsz, p_len, dim = unified_input.shape
    head_dim = dim // num_heads
    h = _rms_norm(unified_input, params["kv_bi.norm.weight"])

    q = jnp.einsum("bpd,df->bpf", h, params["kv_bi.q_proj.weight"]).reshape(bsz, p_len, num_heads, head_dim).swapaxes(1, 2)
    k = jnp.einsum("bpd,df->bpf", h, params["kv_bi.k_proj.weight"]).reshape(bsz, p_len, num_heads, head_dim).swapaxes(1, 2)
    v = jnp.einsum("bpd,df->bpf", h, params["kv_bi.v_proj.weight"]).reshape(bsz, p_len, num_heads, head_dim).swapaxes(1, 2)

    scale = 1.0 / math.sqrt(float(head_dim))
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    logits = logits + build_gated_bi_bias_jax(p_len, p_len, params["kv_bi.gate_logits"], prefix_len=p_len)
    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)[:, None, None, :]  # [B, 1, 1, P]
        logits = jnp.where(vm > 0.5, logits, -1e9)

    attn = jax.nn.softmax(logits, axis=-1)
    ctx = jnp.einsum("bhqk,bhkd->bhqd", attn.astype(v.dtype), v, preferred_element_type=jnp.float32)
    ctx_flat = ctx.swapaxes(1, 2).reshape(bsz, p_len, dim).astype(unified_input.dtype)
    kv_hidden = unified_input + jnp.einsum("bpd,df->bpf", ctx_flat, params["kv_bi.o_proj.weight"])
    # Build the reusable KV Bank from the *contextually enriched* kv_hidden
    # (so gated bidirectional context actually flows into k_bank and v_bank!).
    h_bank = _rms_norm(kv_hidden, params["kv_bi.norm.weight"])
    k_bank = jnp.einsum("bpd,df->bpf", h_bank, params["kv_bi.k_proj.weight"]).reshape(bsz, p_len, num_heads, head_dim).swapaxes(1, 2)
    v_bank = jnp.einsum("bpd,df->bpf", h_bank, params["kv_bi.v_proj.weight"]).reshape(bsz, p_len, num_heads, head_dim).swapaxes(1, 2)
    return kv_hidden, k_bank, v_bank


def kv_to_output_causal_jax(
    params: Dict[str, jnp.ndarray],
    output_tokens_emb: jnp.ndarray,
    k_bank: jnp.ndarray,
    v_bank: jnp.ndarray,
    num_heads: int,
    bank_valid_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """`KV -> Output` Decoder: strictly causal output tokens attending to the KV Bank + past outputs.

    Args:
        params: Dict containing `kv_bi.*` weights.
        output_tokens_emb: `[B, T_out, D]` output token embeddings.
        k_bank: `[B, H, P, D_h]` keys produced by `gated_input_to_kv_jax`.
        v_bank: `[B, H, P, D_h]` values produced by `gated_input_to_kv_jax`.
        num_heads: Number of attention heads.
        bank_valid_mask: Optional `[B, P]` mask (1=valid, 0=pad).

    Returns:
        out_hidden: `[B, T_out, D]` strictly causal output hidden states.
    """
    bsz, t_out, dim = output_tokens_emb.shape
    p_len = k_bank.shape[2]
    head_dim = dim // num_heads
    h = _rms_norm(output_tokens_emb, params["kv_bi.norm.weight"])

    q = jnp.einsum("btd,df->btf", h, params["kv_bi.q_proj.weight"]).reshape(bsz, t_out, num_heads, head_dim).swapaxes(1, 2)
    k_out = jnp.einsum("btd,df->btf", h, params["kv_bi.k_proj.weight"]).reshape(bsz, t_out, num_heads, head_dim).swapaxes(1, 2)
    v_out = jnp.einsum("btd,df->btf", h, params["kv_bi.v_proj.weight"]).reshape(bsz, t_out, num_heads, head_dim).swapaxes(1, 2)

    # Concatenate reusable KV Bank prefix with output keys/values
    k_all = jnp.concatenate([k_bank, k_out], axis=2)  # [B, H, P + T_out, D_h]
    v_all = jnp.concatenate([v_bank, v_out], axis=2)

    scale = 1.0 / math.sqrt(float(head_dim))
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k_all, preferred_element_type=jnp.float32) * scale

    # Full visibility to KV Bank (0..P-1); STRICT causal mask on output span (P..P+T_out-1)
    qi = jnp.arange(t_out, dtype=jnp.int32)[:, None]
    kj_out = jnp.arange(t_out, dtype=jnp.int32)[None, :]
    out_future_mask = kj_out > qi  # [T_out, T_out]
    full_future_mask = jnp.concatenate(
        [jnp.zeros((t_out, p_len), dtype=jnp.bool_), out_future_mask],
        axis=1,
    )  # [T_out, P + T_out]
    logits = jnp.where(full_future_mask[None, None, :, :], -1e9, logits)

    if bank_valid_mask is not None:
        out_valid = jnp.ones((bsz, t_out), dtype=jnp.float32)
        all_valid = jnp.concatenate([bank_valid_mask.astype(jnp.float32), out_valid], axis=1)
        logits = jnp.where(all_valid[:, None, None, :] > 0.5, logits, -1e9)

    attn = jax.nn.softmax(logits, axis=-1)
    ctx = jnp.einsum("bhqk,bhkd->bhqd", attn.astype(v_all.dtype), v_all, preferred_element_type=jnp.float32)
    ctx_flat = ctx.swapaxes(1, 2).reshape(bsz, t_out, dim).astype(output_tokens_emb.dtype)
    return output_tokens_emb + jnp.einsum("btd,df->btf", ctx_flat, params["kv_bi.o_proj.weight"])


def gated_prefix_self_attn_jax(
    params: Dict[str, jnp.ndarray],
    hidden: jnp.ndarray,
    num_heads: int,
    prefix_len: jnp.ndarray | int,
    valid_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Single static-shape Gated Bidirectional prefix + Causal output attention.

    Supports a **dynamic** `prefix_len` JAX tracer so XLA compiles ONE graph
    across all `prefix_len` values (`0, 16, 64, ...`) with zero recompilation.
    """
    bsz, seq_len, dim = hidden.shape
    head_dim = dim // num_heads
    h = _rms_norm(hidden, params["kv_bi.norm.weight"])

    q = jnp.einsum("bpd,df->bpf", h, params["kv_bi.q_proj.weight"].astype(h.dtype)).reshape(bsz, seq_len, num_heads, head_dim).swapaxes(1, 2)
    k = jnp.einsum("bpd,df->bpf", h, params["kv_bi.k_proj.weight"].astype(h.dtype)).reshape(bsz, seq_len, num_heads, head_dim).swapaxes(1, 2)
    v = jnp.einsum("bpd,df->bpf", h, params["kv_bi.v_proj.weight"].astype(h.dtype)).reshape(bsz, seq_len, num_heads, head_dim).swapaxes(1, 2)

    scale = 1.0 / math.sqrt(float(head_dim))
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    logits = logits + build_gated_bi_bias_jax(seq_len, seq_len, params["kv_bi.gate_logits"], prefix_len=prefix_len)
    if valid_mask is not None:
        vm = valid_mask.astype(jnp.float32)[:, None, None, :]
        logits = jnp.where(vm > 0.5, logits, -1e9)

    attn = jax.nn.softmax(logits, axis=-1)
    ctx = jnp.einsum("bhqk,bhkd->bhqd", attn.astype(v.dtype), v, preferred_element_type=jnp.float32)
    ctx_flat = ctx.swapaxes(1, 2).reshape(bsz, seq_len, dim).astype(hidden.dtype)
    return hidden + jnp.einsum("bpd,df->bpf", ctx_flat, params["kv_bi.o_proj.weight"].astype(hidden.dtype))
