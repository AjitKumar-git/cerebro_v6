"""Tests for zero-remap Growable / Append-Only Tiered Engram (`src/jax/growable_engram.py`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from src.jax.growable_engram import (
    append_growable_engram_shard,
    compute_shard_utilization,
    hash_bigrams_for_shard,
    init_growable_engram_shard,
    lookup_growable_engram_jax,
)


def test_growable_engram_appends_without_remapping_or_shock():
    key = jax.random.PRNGKey(0)
    k0, k1, kt = jax.random.split(key, 3)

    # Start tiny with only Shard 0 (1021 rows instead of 1.50B!)
    p0, s0 = init_growable_engram_shard(k0, shard_id=0, head_dim=32, num_rows=1021, gate_init=0.0)
    specs0 = [s0]
    toks = jax.random.randint(kt, (2, 24), 0, 256, dtype=jnp.int32)

    idx_before = hash_bigrams_for_shard(toks, s0)
    out_before, _ = lookup_growable_engram_jax(p0, toks, specs0)

    # Append Shard 1 with closed gate (-40.0) -> EXACT bit-identical output & ZERO remapping
    p1, specs1 = append_growable_engram_shard(p0, specs0, k1, num_rows=2039, gate_init=-40.0)
    assert len(specs1) == 2
    idx_after = hash_bigrams_for_shard(toks, specs1[0])
    assert jnp.array_equal(idx_before, idx_after)

    out_after, aux = lookup_growable_engram_jax(p1, toks, specs1)
    assert int(aux["num_shards"]) == 2
    assert float(jnp.max(jnp.abs(out_before - out_after))) == 0.0

    # Open Shard 1 gate to -4.0 -> both shards receive live non-zero gradients
    p1["gengram.s1.gate"] = jnp.array(-4.0, dtype=jnp.float32)

    def loss_fn(p):
        out, _ = lookup_growable_engram_jax(p, toks, specs1)
        return jnp.mean(jnp.square(out))

    loss_val, grads = jax.value_and_grad(loss_fn)(p1)
    assert jnp.isfinite(loss_val)
    assert float(jnp.linalg.norm(grads["gengram.s0.table"])) > 0.0
    assert float(jnp.linalg.norm(grads["gengram.s1.table"])) > 0.0
    assert float(jnp.abs(grads["gengram.s1.gate"])) > 0.0


def test_growable_engram_utilization_trigger():
    low = jnp.zeros((100,), dtype=jnp.int32).at[:30].set(1)
    frac, grow = compute_shard_utilization(low, grow_threshold=0.75)
    assert abs(frac - 0.30) < 1e-6 and grow is False

    high = jnp.zeros((100,), dtype=jnp.int32).at[:80].set(1)
    frac2, grow2 = compute_shard_utilization(high, grow_threshold=0.75)
    assert abs(frac2 - 0.80) < 1e-6 and grow2 is True
