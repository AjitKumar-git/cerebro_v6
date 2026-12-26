"""Tests for Gated Bidirectional `Input -> KV -> Output` attention in CerebroSpheroid V6."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from src.jax.gated_kv_attention import (
    build_gated_bi_bias_jax,
    gated_input_to_kv_jax,
    init_gated_kv_params,
    kv_to_output_causal_jax,
)


def test_gated_bi_bias_interpolates_causal_to_bidirectional():
    # Closed gate -> exact causal (-inf / huge negative on future)
    b_closed = build_gated_bi_bias_jax(8, 8, jnp.array([-30.0, 30.0]), prefix_len=8)
    assert float(jnp.max(b_closed[0, 0, :4, 4:])) < -10.0  # head 0: causal
    assert float(jnp.min(b_closed[0, 1, :4, 4:])) > -1e-4  # head 1: bidirectional

    # Output span (pos >= prefix_len) is ALWAYS strictly masked on future tokens
    b_mixed = build_gated_bi_bias_jax(8, 8, jnp.array([30.0, 30.0]), prefix_len=4)
    assert float(jnp.min(b_mixed[0, 0, :2, 2:4])) > -1e-4   # inside prefix: bidirectional
    assert float(jnp.max(b_mixed[0, 0, 4:6, 6:8])) <= -1e8  # inside output: STRICT causal


def test_input_to_kv_to_output_causality_and_gate_grads():
    key = jax.random.PRNGKey(7)
    k_p, k_in, k_out = jax.random.split(key, 3)
    bsz, p_len, t_out, dim, heads = 2, 16, 12, 64, 4

    params = init_gated_kv_params(k_p, surface_dim=dim, num_heads=heads, bi_gate_init=-1.0)
    unified_in = jax.random.normal(k_in, (bsz, p_len, dim))
    out_emb = jax.random.normal(k_out, (bsz, t_out, dim))

    # 1. Input -> KV Builder allows bidirectional context enrichment when gate > 0
    in_mut = unified_in.at[:, 8:, :].set(unified_in[:, 8:, :] + 5.0)
    h1, k1, v1 = gated_input_to_kv_jax(params, unified_in, num_heads=heads)
    h2, _k2, _v2 = gated_input_to_kv_jax(params, in_mut, num_heads=heads)
    assert float(jnp.max(jnp.abs(h1[:, :8, :] - h2[:, :8, :]))) > 1e-4

    # 2. KV -> Output is STRICTLY causal on output tokens (past_max_diff == 0.0)
    cut = 6
    out_mut = out_emb.at[:, cut:, :].set(out_emb[:, cut:, :] + 5.0)
    o1 = kv_to_output_causal_jax(params, out_emb, k1, v1, num_heads=heads)
    o2 = kv_to_output_causal_jax(params, out_mut, k1, v1, num_heads=heads)
    assert float(jnp.max(jnp.abs(o1[:, :cut, :] - o2[:, :cut, :]))) == 0.0
    assert float(jnp.max(jnp.abs(o1[:, cut:, :] - o2[:, cut:, :]))) > 1e-4

    # 3. Learned per-head bi_gate receives non-zero gradients
    def loss_fn(p):
        kv_h, kb, vb = gated_input_to_kv_jax(p, unified_in, num_heads=heads)
        out_h = kv_to_output_causal_jax(p, out_emb, kb, vb, num_heads=heads)
        return jnp.mean(jnp.square(out_h)) + 0.1 * jnp.mean(jnp.square(kv_h))

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss_val)
    assert float(jnp.linalg.norm(grads["kv_bi.gate_logits"])) > 0.0
    assert float(jnp.linalg.norm(grads["kv_bi.k_proj.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["kv_bi.v_proj.weight"])) > 0.0
