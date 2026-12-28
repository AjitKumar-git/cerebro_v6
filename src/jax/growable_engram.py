"""
CerebroSpheroid V6: Growable / Append-Only Tiered Engram (`src/jax/growable_engram.py`)
======================================================================================

Solves the fixed-table problem of standard Engram (`hash % P_table`), where growing
the table scrambles every already-learned N-gram to a different row:

  - Starts tiny at Step 0 with just **Shard 0** (0 bytes paid for unallocated shards!).
  - When Shard `s` saturates (`utilization >= grow_threshold`), append **Shard `s+1`**
    with its own independent prime modulus `P_{s+1}`, independent hash seed, and
    soft-gated residual injection (`sigmoid(gate_init)`).
  - **Zero remapping / zero loss shock:** Every already-learned N-gram in Shards
    `0..s` stays at its exact original row index forever!
  - Tracks exact row utilization (`visited_rows / P_s`) to signal when to grow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp


# Independent primes & seeds per growth shard (prevents cross-shard hash collisions)
GROWABLE_SHARD_PRIMES: Tuple[int, ...] = (
    16381,      # Shard 0 (2-gram starter)
    32749,      # Shard 1 (4-gram subword)
    65521,      # Shard 2 (6-gram word)
    131071,     # Shard 3 (8-gram ~2 BPE tokens)
    262139,     # Shard 4 (12-gram ~3 BPE tokens)
    524287,     # Shard 5 (16-gram ~4 BPE tokens)
    1048573,    # Shard 6 (20-gram ~5 BPE tokens)
    2097143,    # Shard 7 (24-gram ~6 BPE tokens)
)

GROWABLE_SHARD_SEEDS: Tuple[int, ...] = (
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    2891336453,
    40503,
)


@dataclass(frozen=True)
class EngramShardSpec:
    shard_id: int
    num_rows: int
    head_dim: int
    hash_seed: int
    ngram_order: int = 2


# Progressive byte n-gram order per growth shard (up to 20-gram+ phrase/fact recall):
# Byte-level 8-24 grams correspond to ~2-6 BPE subword tokens.
GROWABLE_SHARD_ORDERS: Tuple[int, ...] = (2, 4, 6, 8, 12, 16, 20, 24)


def init_growable_engram_shard(
    key: jax.Array,
    shard_id: int,
    head_dim: int = 64,
    num_rows: Optional[int] = None,
    gate_init: float = -4.0,
    dtype: jnp.dtype = jnp.float32,
    ngram_order: Optional[int] = None,
) -> Tuple[Dict[str, jnp.ndarray], EngramShardSpec]:
    """Initialize a single append-only Engram growth shard."""
    sid = int(shard_id)
    rows = int(num_rows) if num_rows is not None else int(GROWABLE_SHARD_PRIMES[sid % len(GROWABLE_SHARD_PRIMES)])
    seed = int(GROWABLE_SHARD_SEEDS[sid % len(GROWABLE_SHARD_SEEDS)])
    order = int(ngram_order) if ngram_order is not None else int(GROWABLE_SHARD_ORDERS[min(sid, len(GROWABLE_SHARD_ORDERS) - 1)])
    pfx = f"gengram.s{sid}."
    params = {
        f"{pfx}table": jax.random.normal(key, (rows, head_dim), dtype=dtype) * 0.02,
        f"{pfx}gate": jnp.array(float(gate_init), dtype=jnp.float32),
    }
    spec = EngramShardSpec(
        shard_id=sid,
        num_rows=rows,
        head_dim=int(head_dim),
        hash_seed=seed,
        ngram_order=max(2, order),
    )
    return params, spec


def append_growable_engram_shard(
    params: Dict[str, jnp.ndarray],
    specs: List[EngramShardSpec],
    key: jax.Array,
    *,
    num_rows: Optional[int] = None,
    gate_init: float = -4.0,
    dtype: jnp.dtype = jnp.float32,
    ngram_order: Optional[int] = None,
) -> Tuple[Dict[str, jnp.ndarray], List[EngramShardSpec]]:
    """Append a new Engram shard WITHOUT touching or remapping any existing shard."""
    next_id = len(specs)
    head_dim = specs[0].head_dim if specs else 64
    new_params, new_spec = init_growable_engram_shard(
        key,
        shard_id=next_id,
        head_dim=head_dim,
        num_rows=num_rows,
        gate_init=gate_init,
        dtype=dtype,
        ngram_order=ngram_order,
    )
    merged = dict(params)
    merged.update(new_params)
    return merged, list(specs) + [new_spec]


def hash_ngrams_for_shard(token_ids: jnp.ndarray, spec: EngramShardSpec) -> jnp.ndarray:
    """Strictly causal multiplicative-XOR n-gram hash scoped to `spec` (`order >= 2`).

    Uses only tokens `t, t-1, ..., t-(order-1)` (left-padded with `token_ids[:, :1]`),
    guaranteeing zero future token leakage.
    """
    order = max(2, int(getattr(spec, "ngram_order", 2)))
    t_curr = token_ids.astype(jnp.uint32)
    h = jnp.uint32(spec.hash_seed & 0xFFFFFFFF)
    multipliers = (
        jnp.uint32(2654435761),
        jnp.uint32(1315423911),
        jnp.uint32(2246822519),
        jnp.uint32(3266489917),
        jnp.uint32(668265263),
    )
    for k in range(order):
        if k == 0:
            tk = t_curr
        else:
            pad = jnp.repeat(t_curr[:, :1], k, axis=1)
            tk = jnp.concatenate([pad, t_curr[:, :-k]], axis=1)
        m = multipliers[k % len(multipliers)]
        h = (h ^ (tk * m)) * jnp.uint32(16777619)
    h = h ^ (h >> jnp.uint32(16))
    return (h % jnp.uint32(spec.num_rows)).astype(jnp.int32)


def hash_bigrams_for_shard(token_ids: jnp.ndarray, spec: EngramShardSpec) -> jnp.ndarray:
    """Backwards-compatible alias delegating to `hash_ngrams_for_shard`."""
    return hash_ngrams_for_shard(token_ids, spec)


def hash_dc_chunk_ngrams_fast_jax(
    token_ids: jnp.ndarray,
    chunk_boundaries: jnp.ndarray,
    spec: EngramShardSpec,
) -> jnp.ndarray:
    """Parallel O(log L) strictly causal discrete hash over H-Net DC chunks.

    Replaces the serial O(L) FNV-1a `lax.scan` with two associative prefix scans:
      1. Segmented affine rolling hash `h_t = a_t * h_{t-1} + b_t (mod 2^32)`
         that resets cleanly at every H-Net DC boundary (`b_t > 0.5`).
      2. Segmented carry-forward of the previous completed chunk hash.
    """
    tok_u = token_ids.astype(jnp.uint32)  # [B, L]
    bnd = chunk_boundaries > 0.5  # [B, L]
    bsz, seq_len = tok_u.shape
    seed = jnp.uint32(spec.hash_seed & 0xFFFFFFFF)
    mult = jnp.uint32(16777619)
    p1 = jnp.uint32(2654435761)
    p2 = jnp.uint32(1315423911)

    x_u = tok_u * p1
    # Affine transform (a, b): f(h) = a * h + b (mod 2^32)
    # At a boundary, a=0 resets the carry to seed * mult + x_u.
    a = jnp.where(bnd, jnp.uint32(0), mult)
    b = jnp.where(bnd, seed * mult + x_u, x_u)

    def _affine_combine(left, right):
        a1, b1 = left
        a2, b2 = right
        return a2 * a1, a2 * b1 + b2

    _, cur_h = jax.lax.associative_scan(_affine_combine, (a, b), axis=1)

    # Completed previous chunk hash snapped at each boundary position t.
    init_prev = jnp.full((bsz, 1), seed ^ p2, dtype=jnp.uint32)
    prev_candidate = jnp.concatenate([init_prev, cur_h[:, :-1]], axis=1)

    def _last_combine(left, right):
        f1, v1 = left
        f2, v2 = right
        return f1 | f2, jnp.where(f2, v2, v1)

    _, prev_h = jax.lax.associative_scan(_last_combine, (bnd, prev_candidate), axis=1)
    # If a sequence starts with bnd[:, 0] == False, fall back to init_prev before first boundary.
    seen_bnd = jax.lax.associative_scan(jnp.logical_or, bnd, axis=1)
    prev_h = jnp.where(seen_bnd, prev_h, seed ^ p2)

    combined = (prev_h * p2) ^ cur_h
    combined = combined ^ (combined >> jnp.uint32(16))
    return (combined % jnp.uint32(spec.num_rows)).astype(jnp.int32)


def hash_dc_chunk_ngrams_jax(
    token_ids: jnp.ndarray,
    chunk_boundaries: jnp.ndarray,
    spec: EngramShardSpec,
    *,
    fast_poly: bool = False,
) -> jnp.ndarray:
    """Strictly causal discrete hash over H-Net DC chunks (resetting at each `b_t > 0.5`).

    When `fast_poly=True`, uses the parallel O(log L) associative affine hash
    (`hash_dc_chunk_ngrams_fast_jax`). Default `False` preserves exact FNV-1a
    row-mapping compatibility for legacy resumed Engram shards.
    """
    if fast_poly:
        return hash_dc_chunk_ngrams_fast_jax(token_ids, chunk_boundaries, spec)

    tok_u = token_ids.astype(jnp.uint32)  # [B, L]
    bnd = (chunk_boundaries > 0.5)  # [B, L]
    seed = jnp.uint32(spec.hash_seed & 0xFFFFFFFF)
    fnv = jnp.uint32(16777619)
    p1 = jnp.uint32(2654435761)
    p2 = jnp.uint32(1315423911)
    init_cur = jnp.full((tok_u.shape[0],), seed, dtype=jnp.uint32)
    init_prev = jnp.full((tok_u.shape[0],), seed ^ p2, dtype=jnp.uint32)

    def _scan_fn(carry, xs):
        cur_h, prev_h = carry
        tk, is_new = xs
        # Start a new chunk hash at H-Net DC boundaries, shifting completed chunk into prev_h
        new_prev = jnp.where(is_new, cur_h, prev_h)
        started = (seed ^ (tk * p1)) * fnv
        cont = (cur_h ^ (tk * p1)) * fnv
        new_cur = jnp.where(is_new, started, cont)
        combined = ((new_prev * p2) ^ new_cur)
        combined = combined ^ (combined >> jnp.uint32(16))
        return (new_cur, new_prev), combined

    _, out_h = jax.lax.scan(
        _scan_fn,
        (init_cur, init_prev),
        (tok_u.T, bnd.T),
    )
    return (out_h.T % jnp.uint32(spec.num_rows)).astype(jnp.int32)


def lookup_growable_engram_jax(
    params: Dict[str, jnp.ndarray],
    token_ids: jnp.ndarray,
    specs: List[EngramShardSpec],
    *,
    chunk_boundaries: Optional[jnp.ndarray] = None,
    fast_dc_hash: bool = False,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Gated O(1) lookup across all currently attached Engram growth shards.

    When `chunk_boundaries` (`[B, L]` hard/soft H-Net DC boundary indicator) is
    provided, hashes discrete **H-Net DC chunk spans** instead of raw bytes.

    Returns:
        engram_vec: `[B, L, head_dim]` summed gated retrieval vector.
        aux: Dict with `num_shards` and per-shard `hash_indices`.
    """
    bsz, seq_len = token_ids.shape
    head_dim = specs[0].head_dim
    total = jnp.zeros((bsz, seq_len, head_dim), dtype=jnp.float32)
    idx_map: Dict[str, jnp.ndarray] = {}

    for spec in specs:
        pfx = f"gengram.s{spec.shard_id}."
        if chunk_boundaries is not None:
            idx = hash_dc_chunk_ngrams_jax(token_ids, chunk_boundaries, spec, fast_poly=fast_dc_hash)  # [B, L]
        else:
            idx = hash_ngrams_for_shard(token_ids, spec)  # [B, L]
        # Gather in native storage dtype BEFORE casting to FP32 so XLA avoids
        # materializing a full FP32 copy of the entire Engram table on every step.
        table = params[f"{pfx}table"]
        gate = jax.nn.sigmoid(params[f"{pfx}gate"].astype(jnp.float32))
        total = total + gate * table[idx].astype(jnp.float32)
        idx_map[f"s{spec.shard_id}_idx"] = idx

    return total, {"num_shards": jnp.array(len(specs), dtype=jnp.int32), **idx_map}


def init_engram_shell_gates(
    num_shells: int,
    gate_init: float = -2.0,
) -> Dict[str, jnp.ndarray]:
    """Initialize learnable per-shell Engram reader gates `[K]` (all shells unlocked)."""
    return {
        "gengram.shell_gate_logits": jnp.full((int(num_shells),), float(gate_init), dtype=jnp.float32),
    }


def apply_growable_engram_to_shells_jax(
    params: Dict[str, jnp.ndarray],
    shell_state: jnp.ndarray,
    engram_vec: jnp.ndarray,
    *,
    target_frac: float = 0.10,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Broadcast a single fused Growable Engram lookup into all `K` shells with learned gates.

    Every shell `0..K-1` starts with access to the lookup table (100% unlocked,
    non-zero gradients everywhere). A soft sparsity penalty guides ~`target_frac`
    (default 10%) of shells to specialize as lookup readers while the remaining
    shells specialize for network memory over their outputs.

    Args:
        params: Dict containing `gengram.shell_gate_logits` `[K]`.
        shell_state: `[B, C, K, D]` (or `[N, K, D]`) concentric shell states.
        engram_vec: `[B, C, D]` (or `[N, D]`) lookup vectors aligned to positions.
        target_frac: Target fraction of active lookup-reading shells (default `0.10`).

    Returns:
        updated_state: Same shape/dtype as `shell_state`.
        sparsity_loss: Scalar `(mean(gates) - target_frac)^2` specialization loss.
        gates: `[K]` sigmoid gate values in `(0, 1)`.
    """
    num_shells = shell_state.shape[-2]
    logits = params.get(
        "gengram.shell_gate_logits",
        jnp.full((num_shells,), -2.0, dtype=jnp.float32),
    ).astype(jnp.float32)
    gates = jax.nn.sigmoid(logits)  # [K]
    # Broadcast [..., 1, D] * [..., K, 1] -> [..., K, D]
    g_shape = (1,) * (shell_state.ndim - 2) + (num_shells, 1)
    delta = engram_vec.astype(jnp.float32)[..., None, :] * gates.reshape(g_shape)
    updated = (shell_state.astype(jnp.float32) + delta).astype(shell_state.dtype)
    sparsity_loss = jnp.square(jnp.mean(gates) - float(target_frac))
    return updated, sparsity_loss, gates


def compute_shard_utilization(
    visited_mask: jnp.ndarray,
    grow_threshold: float = 0.75,
) -> Tuple[float, bool]:
    """Return `(visited_fraction, should_grow_next_shard)` for an active Engram shard."""
    frac = float(jnp.mean((visited_mask > 0).astype(jnp.float32)))
    return frac, (frac >= float(grow_threshold))
