"""Tests for learnable strictly outward-only (`src < dst`) axonal tracts in CerebroSpheroid V6."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from src.jax.learnable_tracts import (
    apply_learnable_outward_tracts_jax,
    compute_outward_pair_probs_jax,
    init_learnable_tract_params,
    learnable_tract_loop_step_jax,
)


def test_learnable_tracts_strictly_outward_and_grads():
    key = jax.random.PRNGKey(0)
    k_p, k_s = jax.random.split(key)
    bsz, num_shells, num_tracts, dim = 2, 8, 12, 32
    params = init_learnable_tract_params(k_p, num_shells=num_shells, num_tracts=num_tracts, surface_dim=dim)
    state = jax.random.normal(k_s, (bsz, num_shells, dim))

    pair_probs, src_probs, dst_probs = compute_outward_pair_probs_jax(
        params["tract.src_logits"], params["tract.dst_logits"]
    )
    # EXACT 0.0 mass on every inward (s > d) and self (s == d) pair
    inward_and_self_mask = jnp.tril(jnp.ones((num_shells, num_shells), dtype=jnp.float32))
    forbidden_mass = jnp.sum(pair_probs * inward_and_self_mask[None, :, :])
    assert float(forbidden_mass) == 0.0
    assert jnp.allclose(jnp.sum(src_probs, axis=-1), 1.0, atol=1e-5)
    assert jnp.allclose(jnp.sum(dst_probs, axis=-1), 1.0, atol=1e-5)

    def loss_fn(p):
        out, _ = apply_learnable_outward_tracts_jax(p, state, temperature=1.0)
        return jnp.mean(jnp.square(out))

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(loss_val)
    assert float(jnp.linalg.norm(grads["tract.src_logits"])) > 0.0
    assert float(jnp.linalg.norm(grads["tract.dst_logits"])) > 0.0
    assert float(jnp.linalg.norm(grads["tract.weight"])) > 0.0
    assert float(jnp.abs(grads["tract.mix_scale"])) > 0.0


def test_learnable_tracts_actually_learn_target_outward_route():
    # Plant a single ground-truth route: shell 1 -> shell 6 (strictly outward!)
    key = jax.random.PRNGKey(42)
    bsz, num_shells, num_tracts, dim = 16, 8, 1, 16
    params = init_learnable_tract_params(key, num_shells=num_shells, num_tracts=num_tracts, surface_dim=dim)
    params["tract.weight"] = jnp.eye(dim)[None, :, :]
    params["tract.mix_scale"] = jnp.array(0.5, dtype=jnp.float32)

    k_s = jax.random.PRNGKey(99)
    state = jax.random.normal(k_s, (bsz, num_shells, dim))
    # Target: shell 6 must equal state[6] + s_mix * state[1]
    s_mix = 0.20 * float(jax.nn.sigmoid(params["tract.mix_scale"]))
    target = state.at[:, 6, :].add(s_mix * state[:, 1, :])

    def loss_fn(p):
        out, aux = apply_learnable_outward_tracts_jax(p, state, temperature=0.5, mix_max=0.20)
        return jnp.mean(jnp.square(out - target)), aux["hard_endpoints"]

    # Optimize ONLY src_logits and dst_logits
    lr = 20.0
    for _ in range(120):
        (_, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        params["tract.src_logits"] = params["tract.src_logits"] - lr * grads["tract.src_logits"]
        params["tract.dst_logits"] = params["tract.dst_logits"] - lr * grads["tract.dst_logits"]

    (_, endpoints) = loss_fn(params)
    assert int(endpoints[0, 0]) == 1 and int(endpoints[0, 1]) == 6, (
        f"Expected learned route [1, 6], got {endpoints[0]}"
    )


def test_tract_driven_loop_has_no_global_wraparound():
    key = jax.random.PRNGKey(7)
    num_shells, dim = 8, 16
    params = init_learnable_tract_params(key, num_shells=num_shells, num_tracts=1, surface_dim=dim)
    # Lock tract sharply onto 2 -> 5
    params["tract.src_logits"] = jnp.full((1, num_shells), -50.0).at[0, 2].set(50.0)
    params["tract.dst_logits"] = jnp.full((1, num_shells), -50.0).at[0, 5].set(50.0)
    params["tract.weight"] = jnp.eye(dim)[None, :, :]
    params["tract.mix_scale"] = jnp.array(0.0, dtype=jnp.float32)  # s_mix = 0.10

    state = jnp.zeros((1, num_shells, dim)).at[0, 0, :].set(9.0).at[0, 2, :].set(1.0)
    out, aux = learnable_tract_loop_step_jax(params, state, num_cycles=4, temperature=0.5, mix_max=0.20)
    # Shell 7 (outermost) must stay EXACTLY 0.0 — NO blunt 0 -> K-1 wraparound!
    assert float(jnp.max(jnp.abs(out[0, 7, :]))) == 0.0
    # Shell 5 receives 4 cycles * 0.10 * 1.0 = 0.40 strictly through tract 2 -> 5
    assert jnp.allclose(out[0, 5, :], 0.40, atol=1e-4)
    assert aux["endpoints_per_cycle"].shape == (4, 1, 2)
