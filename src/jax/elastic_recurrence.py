"""
CerebroSpheroid V6: Elastic Latent Recurrence & `loop_draft`
============================================================

Solves depth-collapse on untrained loop counts (seen in V5 where `c=2` gave
PPL 13.43 while `c=3` blew up to 322.36 and `c=4` to 8,112.30):

1. Loop-Budget Conditioning `e_loop(i, C)`:
   - Compact `loop_cond_dim` (default 256D) conditioning vector encoding:
     * Current cycle index `i` (0-based)
     * Requested total loop budget `C` (1..max_loop_budget)
     * Is-final-exit indicator `I[i == C - 1]`
   - Projected via low-rank per-shell adapters into each concentric shell's
     residual/SwiGLU update (zero-init output adapter so step-0 is smooth).
2. Randomized Loop-Budget Training:
   - Samples `C ~ {1, 2, 3, 4}` per batch/step with configurable weights
     (default weighted toward `C=2` efficiency sweet spot).
3. Self-Speculative Decoding (`loop_draft`):
   - Same checkpoint weights draft tokens fast at `C=1` and verify/refine
     them in parallel at `C=verify_cycles` (default `2..4`) with zero extra
     draft-model VRAM.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp


def init_loop_conditioning_params(
    key: jax.Array,
    num_shells: int,
    surface_dim: int,
    max_loop_budget: int = 8,
    loop_cond_dim: int = 256,
    adapter_rank: int = 32,
    dtype: jnp.dtype = jnp.float32,
) -> Dict[str, jnp.ndarray]:
    """Initialize loop-budget conditioning embeddings and per-shell low-rank adapters."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    emb_std = 0.02
    a_std = 1.0 / math.sqrt(float(loop_cond_dim))
    return {
        "loop.idx_emb": jax.random.normal(k1, (max_loop_budget, loop_cond_dim), dtype=dtype) * emb_std,
        "loop.budget_emb": jax.random.normal(k2, (max_loop_budget + 1, loop_cond_dim), dtype=dtype) * emb_std,
        "loop.exit_emb": jax.random.normal(k3, (2, loop_cond_dim), dtype=dtype) * emb_std,
        # Low-rank per-shell projections: e_loop [loop_cond_dim] -> [K, rank] -> [K, surface_dim]
        "loop.shell_down": jax.random.normal(k4, (num_shells, loop_cond_dim, adapter_rank), dtype=dtype) * a_std,
        # Tiny near-zero up projection (1e-3) so Step-0 shock is negligible while upstream grads stay alive
        "loop.shell_up": jax.random.normal(
            jax.random.fold_in(key, 102), (num_shells, adapter_rank, surface_dim), dtype=dtype
        ) * 1e-3,
        "loop.shell_scale": jnp.ones((num_shells,), dtype=jnp.float32) * 0.1,
        # Stage 1 Pass Specialization: Draft (0) -> Verify (1) -> Critique (2)
        "loop.pass_role_emb": jax.random.normal(
            jax.random.fold_in(key, 101), (3, loop_cond_dim), dtype=dtype
        ) * emb_std,
    }


def resolve_pass_role_id(
    cycle_idx: int | jnp.ndarray,
    total_cycles: int | jnp.ndarray,
) -> jnp.ndarray:
    """Map `(cycle_idx, total_cycles)` to a semantic Pass Specialization role ID.

    Roles:
      - `0` (`DRAFT`)    : First pass (`i == 0`), fast gist synthesis.
      - `2` (`CRITIQUE`) : Final pass when `C >= 3` (`i == C - 1`), final critique & refinement.
      - `1` (`VERIFY`)   : Intermediate passes (or final pass when `C == 2`), DP-SBA open-book check.
    """
    i = jnp.asarray(cycle_idx, dtype=jnp.int32)
    c = jnp.asarray(total_cycles, dtype=jnp.int32)
    is_draft = (i == 0)
    is_critique = (c >= 3) & (i == (c - 1))
    return jnp.where(is_draft, 0, jnp.where(is_critique, 2, 1)).astype(jnp.int32)


def loop_conditioning_embedding(
    params: Dict[str, jnp.ndarray],
    cycle_idx: int | jnp.ndarray,
    total_cycles: int | jnp.ndarray,
    use_pass_specialization: bool = True,
) -> jnp.ndarray:
    """Compute the 256D loop-budget conditioning vector `e_loop(i, C)` with optional pass role."""
    max_idx = params["loop.idx_emb"].shape[0] - 1
    max_b = params["loop.budget_emb"].shape[0] - 1
    i = jnp.clip(jnp.asarray(cycle_idx, dtype=jnp.int32), 0, max_idx)
    c = jnp.clip(jnp.asarray(total_cycles, dtype=jnp.int32), 1, max_b)
    is_exit = (i == (c - 1)).astype(jnp.int32)
    emb = params["loop.idx_emb"][i] + params["loop.budget_emb"][c] + params["loop.exit_emb"][is_exit]
    if use_pass_specialization and "loop.pass_role_emb" in params:
        role_id = resolve_pass_role_id(i, c)
        emb = emb + params["loop.pass_role_emb"][role_id]
    return emb


def loop_shell_modulation(
    params: Dict[str, jnp.ndarray],
    cycle_idx: int | jnp.ndarray,
    total_cycles: int | jnp.ndarray,
) -> jnp.ndarray:
    """Compute per-shell additive modulation tensor `[K, D]` for `(cycle_idx, total_cycles)`."""
    e = loop_conditioning_embedding(params, cycle_idx, total_cycles)  # [C_dim]
    hidden = jax.nn.silu(jnp.einsum("c,kcr->kr", e, params["loop.shell_down"]))  # [K, R]
    delta = jnp.einsum("kr,krd->kd", hidden, params["loop.shell_up"])  # [K, D]
    return delta * params["loop.shell_scale"].astype(delta.dtype)[:, None]


def sample_loop_budget(
    key: jax.Array,
    budgets: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    probs: Sequence[float] = (0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125),
) -> jnp.ndarray:
    """Sample a randomized total loop budget `C` uniformly across `{1..8}` thinking cycles."""
    b_arr = jnp.asarray(tuple(int(b) for b in budgets), dtype=jnp.int32)
    p_arr = jnp.asarray(tuple(float(p) for p in probs), dtype=jnp.float32)
    p_arr = p_arr / jnp.maximum(jnp.sum(p_arr), 1e-8)
    idx = jax.random.categorical(key, jnp.log(jnp.maximum(p_arr, 1e-8)))
    return b_arr[idx]


def loop_draft_verify_jax(
    draft_logits: jnp.ndarray,
    verify_logits: jnp.ndarray,
    draft_tokens: jnp.ndarray,
    key: Optional[jax.Array] = None,
    temperature: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Self-speculative `loop_draft` parallel verification step.

    Compares draft predictions generated at `C=1` against full verification
    logits produced in parallel at `C=verify_cycles` using the *same* weights.

    Args:
        draft_logits: `[B, K_draft, V]` logits from fast `C=1` pass.
        verify_logits: `[B, K_draft, V]` logits from refined `C=2..4` pass.
        draft_tokens: `[B, K_draft]` token IDs sampled/argmaxed at `C=1`.
        key: Optional PRNGKey for stochastic speculative acceptance when `temperature > 0`.
        temperature: Sampling temperature (`0.0` = exact greedy match).

    Returns:
        accepted_mask: Boolean `[B, K_draft]` mask of contiguous accepted prefix.
        num_accepted: Integer `[B]` count of accepted draft tokens.
        fallback_token: Integer `[B]` corrected token at the first mismatch (or final bonus).
    """
    bsz, k_draft, _ = verify_logits.shape
    verify_argmax = jnp.argmax(verify_logits, axis=-1).astype(jnp.int32)  # [B, K]

    if temperature <= 0.0 or key is None:
        token_match = (draft_tokens.astype(jnp.int32) == verify_argmax)
    else:
        p_d = jax.nn.softmax(draft_logits.astype(jnp.float32) / float(temperature), axis=-1)
        p_v = jax.nn.softmax(verify_logits.astype(jnp.float32) / float(temperature), axis=-1)
        q_tok = jnp.take_along_axis(p_d, draft_tokens[:, :, None], axis=-1).squeeze(-1)
        p_tok = jnp.take_along_axis(p_v, draft_tokens[:, :, None], axis=-1).squeeze(-1)
        accept_prob = jnp.clip(p_tok / jnp.maximum(q_tok, 1e-8), 0.0, 1.0)
        u = jax.random.uniform(key, shape=(bsz, k_draft), dtype=jnp.float32)
        token_match = u <= accept_prob

    # Strictly contiguous accepted prefix via cumprod
    accepted_mask = jnp.cumprod(token_match.astype(jnp.int32), axis=-1).astype(jnp.bool_)
    num_accepted = jnp.sum(accepted_mask.astype(jnp.int32), axis=-1)  # [B]

    # Pick verify token at the first rejected position (clamped to k_draft - 1)
    corr_idx = jnp.minimum(num_accepted, k_draft - 1)
    fallback_token = jnp.take_along_axis(verify_argmax, corr_idx[:, None], axis=-1).squeeze(-1)
    return accepted_mask, num_accepted, fallback_token


def extract_loop_metadata(config: Any) -> Dict[str, Any]:
    """Return loop-conditioning metadata to persist in every V6 checkpoint."""
    return {
        "thinking_cycles": int(getattr(config, "thinking_cycles", 2)),
        "max_thinking_cycles": int(getattr(config, "max_thinking_cycles", 8)),
        "thinking_bptt_cycles": int(getattr(config, "thinking_bptt_cycles", 0)),
        "use_loop_conditioning": bool(getattr(config, "use_loop_conditioning", True)),
        "loop_cond_dim": int(getattr(config, "loop_cond_dim", 256)),
        "loop_adapter_rank": int(getattr(config, "loop_adapter_rank", 32)),
    }
