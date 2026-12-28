"""
CerebroSpheroid V6 Micro: Multi-Chip TPU v6e-4 Pretraining Runner
=================================================================

Clean, self-contained data-parallel (`jax.pmap`) trainer for Google Cloud TPU
(`v6e-4`, `v6e-8`, `v5litepod-*`, or single GPU/CPU fallback):
  - Architecture: CerebroSpheroid V6 (`v6_micro` default, 100% unlocked K=8 shells)
  - Engram: Single shell-level Growable Engram (10% learned specialization, Engram-free sensory)
  - Recurrence: Uniform random C in {1..8} per step (`thinking_bptt_cycles=2`)
  - Prefix KV: Variable chunk-level `prefix_len` (`0, 16, 64`) training `kv_bi.*` from Step 0
  - Data: 4-stage streaming from `AjitKumar-Bio/{DeepWeb,DeepCode,DeepMath,DeepSynth}`
  - Wrapper: Model-independent `cerebro_core.jax.training_wrapper` (V5 log schema)
  - Sync: Bare BF16 weights-only checkpoints pushed to `bioflo.in` (zero Google Drive)
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cerebro_core.hf_utils import fetch_hf_token_from_website
from cerebro_core.jax.scmer import scmer_loss
from cerebro_core.jax.training_wrapper import V5LogTracker, cosine_lr
from cerebro_core.model_registry import set_model_family
from cerebro_core.sync.website_ckpt_sync import pull_and_load_ckpt, save_and_push_ckpt
from src.byte_tokenizer import ByteTokenizerV6
from src.jax.growable_engram import (
    EngramShardSpec,
    GROWABLE_SHARD_SEEDS,
    append_growable_engram_shard,
    compute_shard_utilization,
    init_growable_engram_shard,
)
from src.jax.v6_model import init_params_v6, v6_full_forward_jax
from src.v6_config import ModelConfigV6, PRESETS_V6
from src.v6_three_head_blend import load_three_head_blend

set_model_family("v6")


def _make_batch_iterator(
    blend: Any,
    tok: ByteTokenizerV6,
    hf_token: str | None,
    global_batch: int,
    seq_len: int,
    get_prog,
):
    iters: Dict[str, Any] = {}
    if hf_token:
        from datasets import load_dataset
        for tag, src in blend.sources.items():
            try:
                iters[tag] = iter(
                    load_dataset(src.hf_dataset, split="train", streaming=True, token=hf_token)
                )
                print(f"[data] Streaming: {src.hf_dataset}", flush=True)
            except Exception as exc:
                print(f"[data] Skipped {src.hf_dataset}: {exc}", flush=True)
    buf: List[int] = []
    srng = random.Random(123)
    fallback_ids = tok.encode("CerebroSpheroid V6 byte-level pretraining. " * 64)[:seq_len]
    fallback = np.asarray([fallback_ids] * global_batch, dtype=np.int32)
    need = global_batch * seq_len
    while True:
        if not iters:
            yield fallback
            continue
        weights = blend.get_stage(get_prog()).source_weights
        tags = list(iters.keys())
        tag = srng.choices(tags, weights=[weights.get(t, 0.1) for t in tags], k=1)[0]
        row = next(iters[tag], None)
        if not row:
            continue
        txt = row.get("text") or row.get("content") or row.get("code") or ""
        if txt:
            buf.extend(tok.encode(str(txt), add_eos=True))
        while len(buf) >= need:
            chunk = np.asarray(buf[:need], dtype=np.int32).reshape(global_batch, seq_len)
            buf = buf[need:]
            yield chunk


def _replicate(tree: Any, n_dev: int) -> Any:
    return jax.device_put_replicated(tree, jax.devices()[:n_dev])


def _unreplicate(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: x[0], tree)


def _pmap_adamw_update(
    params: Any,
    m: Any,
    v: Any,
    grads: Any,
    step: jnp.ndarray,
    lr: jnp.ndarray,
    weight_decay: float,
    clip_norm: float,
) -> Tuple[Any, Any, Any, jnp.ndarray, jnp.ndarray]:
    """Synchronized data-parallel gradient mean, global clip, and decoupled AdamW."""
    grads = jax.lax.pmean(grads, axis_name="dp")
    gn = jnp.sqrt(
        sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in jax.tree_util.tree_leaves(grads))
    )
    finite = jnp.isfinite(gn)
    clipped = finite & (gn > clip_norm)
    scale = jnp.where(clipped, clip_norm / (gn + 1e-6), 1.0)
    grads = jax.tree_util.tree_map(lambda g: jnp.where(finite, g * scale, jnp.zeros_like(g)), grads)

    b1, b2, eps = 0.9, 0.95, 1e-8
    m_new = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, b1 * a + (1.0 - b1) * b, a), m, grads)
    v_new = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, b2 * a + (1.0 - b2) * b * b, a), v, grads)
    bc1 = 1.0 - jnp.power(b1, step.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(b2, step.astype(jnp.float32))

    def _upd(w, a, b):
        upd = (a / bc1) / (jnp.sqrt(b / bc2) + eps) + (weight_decay * w if w.ndim >= 2 else 0.0)
        return jnp.where(finite, w - lr * upd, w)

    p_new = jax.tree_util.tree_map(_upd, params, m_new, v_new)
    return p_new, m_new, v_new, gn, clipped


def main() -> None:
    parser = argparse.ArgumentParser(description="CerebroSpheroid V6 Multi-Chip TPU v6e-4 Trainer")
    parser.add_argument("--preset", type=str, default="v6_micro", choices=list(PRESETS_V6.keys()))
    parser.add_argument("--model-name", type=str, default="v6_micro")
    parser.add_argument("--from-scratch", action="store_true", default=False)
    parser.add_argument("--target-tokens", type=int, default=25_000_000_000)
    parser.add_argument("--batch-per-chip", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--peak-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--z-loss-weight", type=float, default=1e-4)
    parser.add_argument("--scmer-lambda", type=float, default=0.25)
    parser.add_argument("--scmer-margin", type=float, default=0.12)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--max-shards", type=int, default=6)
    parser.add_argument("--min-shards", type=int, default=1, help="Ensure at least this many Engram shards are attached on startup/resume (zero remapping of existing shards)")
    parser.add_argument("--engram-init-rows", type=int, default=65521, help="Initial Growable Engram Shard 0 rows (default: 65521 on TPU to reduce growth events)")
    parser.add_argument("--grow-threshold", type=float, default=0.75)
    parser.add_argument("--xla-cache-dir", type=str, default="./checkpoints/xla_cache", help="Persistent JAX XLA compilation cache dir (zero recompile after restarts)")
    parser.add_argument("--prefix-choices", type=str, default="0,16,64")
    parser.add_argument("--engram-target-frac", type=float, default=0.10)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--cloud-sync-every", type=int, default=500)
    parser.add_argument("--push-to-website", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap for smoke testing (0 = full target-tokens)")
    args = parser.parse_args()

    devices = jax.devices()
    n_dev = len(devices)
    global_batch = args.batch_per_chip * n_dev
    eff_batch = global_batch * args.grad_accum
    tok_per_step = eff_batch * args.seq_len
    total_steps = max(1, args.target_tokens // tok_per_step)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    prefix_choices = tuple(int(x.strip()) for x in args.prefix_choices.split(",") if x.strip())

    os.makedirs(args.ckpt_dir, exist_ok=True)
    if args.xla_cache_dir:
        os.makedirs(args.xla_cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", args.xla_cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    print("=" * 80, flush=True)
    print(f"CerebroSpheroid V6 TPU Trainer | preset={args.preset} model={args.model_name}", flush=True)
    print(f"Devices: {n_dev}x {devices[0].device_kind} | batch={args.batch_per_chip}/chip x {n_dev} chips x {args.grad_accum} accum = {eff_batch}", flush=True)
    print(f"Seq={args.seq_len} | Target={args.target_tokens/1e9:.2f}B tok | TotalSteps={total_steps:,} | from_scratch={args.from_scratch}", flush=True)
    print(f"SCMER: lambda={args.scmer_lambda} margin={args.scmer_margin} | PREFIX_CHOICES={prefix_choices} | Engram target={args.engram_target_frac}", flush=True)
    print("=" * 80, flush=True)

    hf_token = None
    try:
        hf_token = fetch_hf_token_from_website()
        print(f"[auth] HF token fetched dynamically: {bool(hf_token)}", flush=True)
    except Exception as exc:
        print(f"[auth] HF token skipped: {exc}", flush=True)

    cfg = ModelConfigV6(**PRESETS_V6[args.preset], use_engram=False, thinking_bptt_cycles=2)
    tok = ByteTokenizerV6()
    blend = load_three_head_blend()

    k_m, k_e, rk = jax.random.split(jax.random.PRNGKey(2026), 3)
    params, buffers = init_params_v6(k_m, cfg)
    ep, s0 = init_growable_engram_shard(
        k_e, shard_id=0, head_dim=cfg.surface_dim, num_rows=args.engram_init_rows, gate_init=-2.0
    )
    params.update(ep)
    specs: List[EngramShardSpec] = [s0]
    start_step = 0

    if not args.from_scratch:
        resumed = pull_and_load_ckpt(
            model_name=args.model_name, local_dir=args.ckpt_dir, try_remote=args.push_to_website
        )
        if resumed is not None:
            rt = dict(resumed.tensors)
            si, di = rt.pop("core.src_indices", None), rt.pop("core.dst_indices", None)
            for k, v in rt.items():
                if (k in params and params[k].shape == v.shape) or k.startswith("gengram."):
                    params[k] = jnp.asarray(v)
            if si is not None and di is not None:
                si_np = np.asarray(si, dtype=np.int32)
                di_np = np.asarray(di, dtype=np.int32)
                if (
                    si_np.shape == buffers[0].shape
                    and di_np.shape == buffers[1].shape
                    and int(si_np.min()) >= 0
                    and int(si_np.max()) < cfg.num_shells
                    and int(di_np.min()) >= 0
                    and int(di_np.max()) < cfg.num_shells
                ):
                    buffers = (jnp.asarray(si_np, dtype=jnp.int32), jnp.asarray(di_np, dtype=jnp.int32))
                else:
                    print(
                        f"[resume] WARNING: ignoring corrupted core.src_indices/dst_indices "
                        f"(src=[{int(si_np.min())}..{int(si_np.max())}], dst=[{int(di_np.min())}..{int(di_np.max())}], "
                        f"expected 0..{cfg.num_shells - 1}); keeping clean init buffers.",
                        flush=True,
                    )
            specs = []
            sid = 0
            while f"gengram.s{sid}.table" in params:
                tbl = params[f"gengram.s{sid}.table"]
                specs.append(
                    EngramShardSpec(
                        shard_id=sid,
                        num_rows=int(tbl.shape[0]),
                        head_dim=int(tbl.shape[1]),
                        hash_seed=int(GROWABLE_SHARD_SEEDS[sid % len(GROWABLE_SHARD_SEEDS)]),
                    )
                )
                sid += 1
            start_step = int(resumed.step)
            print(f"[resume] Loaded {args.model_name} at step {start_step:,} (loss={resumed.loss:.4f}, shards={len(specs)})", flush=True)

    while len(specs) < min(args.min_shards, args.max_shards):
        rk, gk = jax.random.split(rk)
        params, specs = append_growable_engram_shard(params, specs, gk, gate_init=-4.0)
        ns = specs[-1]
        print(f"[engram] Attached Shard {ns.shard_id} (rows={ns.num_rows}, order={ns.ngram_order}, zero remapping)", flush=True)

    core_m = sum(int(jnp.prod(jnp.array(v.shape))) for k, v in params.items() if not k.startswith("gengram.")) / 1e6
    print(f"[model] core={core_m:.1f}M | D={cfg.surface_dim} K={cfg.num_shells} swiglu={cfg.shell_swiglu_mult}x C={cfg.loop_budget_choices}", flush=True)

    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    rep_params = _replicate(params, n_dev)
    rep_buffers = _replicate(buffers, n_dev)
    rep_m = _replicate(m, n_dev)
    rep_v = _replicate(v, n_dev)

    all_idx = jnp.arange(cfg.vocab_size, dtype=jnp.int32)
    pair_i, pair_j = jnp.triu_indices(cfg.vocab_size, k=1)

    def _compile_step(active_specs: Tuple[EngramShardSpec, ...], c: int, p_len: int):
        def _loss_fn(p, bufs, x):
            logits, aux = v6_full_forward_jax(
                p,
                bufs,
                x,
                cfg,
                loop_budget=c,
                prefix_len=(p_len if p_len > 0 else None),
                engram_specs=active_specs,
                engram_shell_target_frac=args.engram_target_frac,
                is_training=True,
            )
            sl = logits[:, :-1, :].astype(jnp.float32)
            ce = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(sl, axis=-1), x[:, 1:, None], axis=-1))
            zl = jnp.mean(jnp.square(jax.scipy.special.logsumexp(sl, axis=-1)))
            reg = scmer_loss(
                p["sensory.embedding.weight"], all_idx, pair_i, pair_j, margin=args.scmer_margin, center=False
            )
            emb_norms = jnp.linalg.norm(p["sensory.embedding.weight"].astype(jnp.float32), axis=-1)
            emb_norm_pen = jnp.mean(jnp.square(jnp.maximum(emb_norms - 3.0, 0.0)))
            total = (
                ce
                + args.z_loss_weight * zl
                + 0.03 * aux["dc_ratio_loss"]
                + 0.01 * aux["energy_loss"]
                + 0.05 * aux["engram_shell_sparsity_loss"]
                + args.scmer_lambda * reg
                + 1e-3 * emb_norm_pen
            )
            return total, (reg, aux["observed_compression_ratio"], aux["engram_last_idx"], aux["engram_shell_gates"])

        @functools.partial(jax.pmap, axis_name="dp", donate_argnums=(0, 2, 3))
        def _step_fn(p, bufs, ms, vs, x_batch, step_arr, lr_arr):
            (loss_v, (reg_v, dc_v, last_idx, sgates)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p, bufs, x_batch)
            p_n, m_n, v_n, gn, clipped = _pmap_adamw_update(
                p, ms, vs, grads, step_arr, lr_arr, args.weight_decay, args.clip_norm
            )
            return p_n, m_n, v_n, jax.lax.pmean(loss_v, "dp"), jax.lax.pmean(reg_v, "dp"), jax.lax.pmean(dc_v, "dp"), last_idx, sgates, gn, clipped

        return _step_fn

    def _backup(step: int, loss: float, push: bool = False, wait: bool = False) -> None:
        hp = _unreplicate(rep_params)
        hb = _unreplicate(rep_buffers)
        ft = {
            **hp,
            "core.src_indices": np.asarray(hb[0], dtype=np.int32),
            "core.dst_indices": np.asarray(hb[1], dtype=np.int32),
        }
        path, th = save_and_push_ckpt(
            ft,
            step=step,
            loss=loss,
            model_name=args.model_name,
            local_dir=args.ckpt_dir,
            metadata={
                "vocab_size": cfg.vocab_size,
                "thinking_cycles": cfg.thinking_cycles,
                "tokens_seen": step * tok_per_step,
                "engram_shards": len(specs),
                "from_scratch": args.from_scratch,
            },
            push_remote=(args.push_to_website and push),
            async_push=True,
        )
        if wait and th:
            th.join()
            print(f"[sync] Completed -> {path} ({os.path.getsize(path)/1024**2:.1f} MB)", flush=True)

    cur_step = start_step
    batch_iter = _make_batch_iterator(
        blend, tok, hf_token, global_batch, args.seq_len, lambda: min(1.0, cur_step / max(1, total_steps))
    )
    visited = np.zeros((specs[-1].num_rows,), dtype=np.bool_)
    logger = V5LogTracker(
        total_steps, args.target_tokens, tok_per_step, start_step, args.scmer_lambda, args.scmer_margin
    )
    rng = random.Random(42)
    cache: Dict[Tuple[int, int, int], Any] = {}
    last_loss = 0.0

    for step_i in range(start_step + 1, total_steps + 1):
        cur_step = step_i
        c = int(rng.choice(cfg.loop_budget_choices))
        p_len = int(rng.choice(prefix_choices))
        ck = (len(specs), c, p_len)
        if ck not in cache:
            cache[ck] = _compile_step(tuple(specs), c, p_len)

        batch = next(batch_iter).reshape(n_dev, args.batch_per_chip, args.seq_len)
        lr_now = cosine_lr(step_i, total_steps, args.warmup_steps, args.peak_lr, args.min_lr)
        step_rep = jnp.full((n_dev,), step_i, dtype=jnp.int32)
        lr_rep = jnp.full((n_dev,), lr_now, dtype=jnp.float32)

        rep_params, rep_m, rep_v, lv, reg_v, dc_v, last_idx, sgates, gn, clipped = cache[ck](
            rep_params, rep_buffers, rep_m, rep_v, jnp.asarray(batch), step_rep, lr_rep
        )
        visited[np.asarray(last_idx).reshape(-1)] = True
        last_loss = float(lv[0])
        last_reg = float(reg_v[0])
        gn_f = float(gn[0])
        was_clipped = bool(clipped[0])
        logger.record_step(clipped=was_clipped)
        util = float(visited.mean())
        grow = util >= args.grow_threshold

        if step_i == start_step + 1 or step_i % args.log_every == 0 or step_i == total_steps:
            sg_vals = np.round(np.asarray(sgates[0]), 2).tolist()
            print(
                logger.format_step(
                    step=step_i,
                    loss=last_loss,
                    lr=lr_now,
                    grad_norm=gn_f,
                    loop_budget=c,
                    dc_ratio=float(dc_v[0]),
                    scmer=last_reg,
                    engram_shards=len(specs),
                    engram_util=util,
                    extra={"P": p_len, "EG": sg_vals},
                ),
                flush=True,
            )

        if args.save_every > 0 and step_i % args.save_every == 0:
            _backup(
                step_i,
                last_loss,
                push=(args.cloud_sync_every > 0 and step_i % args.cloud_sync_every == 0),
            )

        if grow and len(specs) < args.max_shards:
            rk, gk = jax.random.split(rk)
            hp = _unreplicate(rep_params)
            hm = _unreplicate(rep_m)
            hv = _unreplicate(rep_v)
            hp, specs = append_growable_engram_shard(hp, specs, gk, gate_init=-4.0)
            for k in hp:
                if k not in hm:
                    hm[k] = jnp.zeros_like(hp[k])
                    hv[k] = jnp.zeros_like(hp[k])
            rep_params = _replicate(hp, n_dev)
            rep_m = _replicate(hm, n_dev)
            rep_v = _replicate(hv, n_dev)
            visited = np.zeros((specs[-1].num_rows,), dtype=np.bool_)
            cache.clear()
            print(f"  + Grew Engram -> Shard {len(specs)-1} ({specs[-1].num_rows} rows) | zero remapping", flush=True)

    _backup(total_steps, last_loss, push=True, wait=True)


if __name__ == "__main__":
    main()
