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

from cerebro_core.cloud_sync import (
    detect_source_environment,
    push_remote_loss_history_async,
    push_remote_token_tracker_async,
    wait_for_telemetry_uploads,
)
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
from src.v6_trimodal_blend import (
    decode_audio_to_1d,
    decode_image_to_nchw,
    extract_caption_text,
    load_trimodal_blend,
)

set_model_family("v6")


def _prefetch_iterator(it: Any, maxsize: int = 12):
    """Overlap HF streaming + PIL/audio decoding on a background thread so the TPU never starves."""
    import queue
    import threading
    q: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, int(maxsize)))
    _sentinel = object()

    def _producer() -> None:
        try:
            for item in it:
                q.put(item)
        except Exception as exc:
            q.put((_sentinel, exc))
        finally:
            q.put(_sentinel)

    t = threading.Thread(target=_producer, daemon=True, name="v6_batch_prefetch")
    t.start()
    while True:
        item = q.get()
        if item is _sentinel:
            break
        if isinstance(item, tuple) and len(item) == 2 and item[0] is _sentinel:
            raise item[1]
        yield item


def _make_batch_iterator(
    blend: Any,
    tok: ByteTokenizerV6,
    hf_token: str | None,
    global_batch: int,
    seq_len: int,
    get_prog,
    *,
    trimodal: bool = False,
    image_size: int = 256,
    audio_samples: int = 40960,
    allow_synthetic_mm: bool = False,
):
    iters: Dict[str, Any] = {}
    if hf_token:
        from datasets import load_dataset
        for tag, src in blend.sources.items():
            try:
                cfg_name = getattr(src, "hf_config", None)
                hf_split = getattr(src, "hf_split", None) or "train"
                ds = load_dataset(
                    src.hf_dataset,
                    name=cfg_name,
                    split=hf_split,
                    streaming=True,
                    token=hf_token,
                )
                if getattr(src, "modality", "text") == "audio":
                    try:
                        from datasets import Audio
                        ds = ds.cast_column("audio", Audio(decode=False))
                    except Exception as exc:
                        print(f"[data] Notice: Audio(decode=False) unavailable for {src.hf_dataset}: {exc}", flush=True)
                iters[tag] = iter(ds)
                print(f"[data] Streaming ({getattr(src, 'modality', 'text')}): {src.hf_dataset} [{hf_split}]", flush=True)
            except Exception as exc:
                print(f"[data] Skipped {src.hf_dataset}: {exc}", flush=True)
    text_buf: List[int] = []
    vis_buf: List[Tuple[np.ndarray, List[int]]] = []
    aud_buf: List[Tuple[np.ndarray, List[int]]] = []
    srng = random.Random(123)
    mm_rng = np.random.default_rng(123)
    fallback_ids = tok.encode("CerebroSpheroid V6 trimodal byte-level pretraining. " * 64)[:seq_len]
    fallback = np.asarray([fallback_ids] * global_batch, dtype=np.int32)
    need = global_batch * seq_len

    def _pad_toks(ids: List[int]) -> List[int]:
        if len(ids) >= seq_len:
            return ids[:seq_len]
        return ids + [tok.pad_token_id] * (seq_len - len(ids))

    def _pull_row_for_modality(mod: str) -> bool:
        stage = blend.get_stage(get_prog())
        weights = stage.source_weights
        tags = [t for t in iters if getattr(blend.sources.get(t), "modality", "text") == mod]
        if not tags:
            return False
        tag = srng.choices(tags, weights=[weights.get(t, 0.1) for t in tags], k=1)[0]
        row = next(iters[tag], None)
        if not row:
            return False
        txt = extract_caption_text(row)
        if mod == "vision":
            img = decode_image_to_nchw(row.get("image") or row.get("img"), target_size=image_size)
            if img is not None and txt:
                vis_buf.append((img, _pad_toks(tok.encode(txt, add_eos=True))))
                return True
            return False
        if mod == "audio":
            wav = decode_audio_to_1d(row.get("audio"), target_samples=audio_samples)
            if wav is not None and txt:
                aud_buf.append((wav, _pad_toks(tok.encode(txt, add_eos=True))))
                return True
            return False
        if txt:
            text_buf.extend(tok.encode(str(txt), add_eos=True))
            return True
        return False

    while True:
        if not iters:
            if trimodal and allow_synthetic_mm:
                pick = srng.choice(["text", "vision", "audio"])
                if pick == "vision":
                    syn_img = mm_rng.uniform(-1.0, 1.0, size=(global_batch, 3, image_size, image_size)).astype(np.float32)
                    yield fallback, syn_img, None, "vision"
                elif pick == "audio":
                    syn_aud = mm_rng.uniform(-1.0, 1.0, size=(global_batch, audio_samples)).astype(np.float32)
                    yield fallback, None, syn_aud, "audio"
                else:
                    yield fallback, None, None, "text"
            else:
                yield fallback, None, None, "text"
            continue

        if not trimodal:
            _pull_row_for_modality("text")
            while len(text_buf) >= need:
                chunk = np.asarray(text_buf[:need], dtype=np.int32).reshape(global_batch, seq_len)
                text_buf = text_buf[need:]
                yield chunk, None, None, "text"
            continue

        stage = blend.get_stage(get_prog())
        mod_targets = stage.modality_targets
        avail_mods = []
        avail_w = []
        for mod in ("text", "vision", "audio"):
            has_stream = any(getattr(blend.sources.get(t), "modality", "text") == mod for t in iters)
            if has_stream or allow_synthetic_mm:
                avail_mods.append(mod)
                avail_w.append(float(mod_targets.get(mod, 0.2)))
        target_mod = srng.choices(avail_mods, weights=avail_w, k=1)[0]

        if target_mod == "vision":
            if any(getattr(blend.sources.get(t), "modality", "text") == "vision" for t in iters):
                for _ in range(global_batch * 4):
                    if len(vis_buf) >= global_batch:
                        break
                    _pull_row_for_modality("vision")
            if len(vis_buf) >= global_batch:
                batch_items = vis_buf[:global_batch]
                vis_buf = vis_buf[global_batch:]
                imgs = np.stack([x[0] for x in batch_items], axis=0).astype(np.float32)
                toks = np.asarray([x[1] for x in batch_items], dtype=np.int32)
                yield toks, imgs, None, "vision"
                continue
            if allow_synthetic_mm:
                syn_img = mm_rng.uniform(-1.0, 1.0, size=(global_batch, 3, image_size, image_size)).astype(np.float32)
                yield fallback, syn_img, None, "vision"
                continue

        if target_mod == "audio":
            if any(getattr(blend.sources.get(t), "modality", "text") == "audio" for t in iters):
                for _ in range(global_batch * 4):
                    if len(aud_buf) >= global_batch:
                        break
                    _pull_row_for_modality("audio")
            if len(aud_buf) >= global_batch:
                batch_items = aud_buf[:global_batch]
                aud_buf = aud_buf[global_batch:]
                wavs = np.stack([x[0] for x in batch_items], axis=0).astype(np.float32)
                toks = np.asarray([x[1] for x in batch_items], dtype=np.int32)
                yield toks, None, wavs, "audio"
                continue
            if allow_synthetic_mm:
                syn_aud = mm_rng.uniform(-1.0, 1.0, size=(global_batch, audio_samples)).astype(np.float32)
                yield fallback, None, syn_aud, "audio"
                continue

        # Default / text batch
        for _ in range(global_batch * 4):
            if len(text_buf) >= need:
                break
            _pull_row_for_modality("text")
        while len(text_buf) >= need:
            chunk = np.asarray(text_buf[:need], dtype=np.int32).reshape(global_batch, seq_len)
            text_buf = text_buf[need:]
            yield chunk, None, None, "text"


def _replicate(tree: Any, n_dev: int) -> Any:
    devs = jax.devices()[:n_dev]
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    sharding = NamedSharding(Mesh(np.array(devs), ("dp",)), PartitionSpec("dp"))
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(jnp.broadcast_to(jnp.asarray(x)[None, ...], (n_dev,) + jnp.asarray(x).shape), sharding),
        tree,
    )


def _unreplicate(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: x[0], tree)


_NO_WD_SUBSTRINGS = ("norm", "bias", "gain", "score", "scale", "gate_logits", "embedding")


def _should_weight_decay(param_key: str, arr: jnp.ndarray) -> bool:
    """Exclude norms (even stacked 2D core.intra_norms), biases, gains, scores, scales, and embeddings from weight decay."""
    if arr.ndim < 2:
        return False
    kl = str(param_key).lower()
    return not any(tok in kl for tok in _NO_WD_SUBSTRINGS)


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
    bc1 = 1.0 - jnp.power(b1, step.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(b2, step.astype(jnp.float32))

    def _upd_m(a, b):
        af = a.astype(jnp.float32)
        bf = b.astype(jnp.float32)
        return jnp.where(finite, b1 * af + (1.0 - b1) * bf, af).astype(a.dtype)

    def _upd_v(a, b):
        af = a.astype(jnp.float32)
        bf = b.astype(jnp.float32)
        return jnp.where(finite, b2 * af + (1.0 - b2) * bf * bf, af).astype(a.dtype)

    m_new = jax.tree_util.tree_map(_upd_m, m, grads)
    v_new = jax.tree_util.tree_map(_upd_v, v, grads)

    def _upd(path, w, a, b):
        af = a.astype(jnp.float32)
        bf = b.astype(jnp.float32)
        wf = w.astype(jnp.float32)
        key_str = str(path[0].key) if path and hasattr(path[0], "key") else ""
        wd = weight_decay if _should_weight_decay(key_str, w) else 0.0
        upd = (af / bc1) / (jnp.sqrt(bf / bc2) + eps) + (wd * wf)
        return jnp.where(finite, wf - lr * upd, wf).astype(w.dtype)

    p_new = jax.tree_util.tree_map_with_path(_upd, params, m_new, v_new)
    return p_new, m_new, v_new, gn, clipped


def main() -> None:
    parser = argparse.ArgumentParser(description="CerebroSpheroid V6 Multi-Chip TPU v6e-4 Trainer")
    parser.add_argument("--preset", type=str, default="v6_micro", choices=list(PRESETS_V6.keys()))
    parser.add_argument("--model-name", type=str, default="v6_micro")
    parser.add_argument("--from-scratch", action="store_true", default=False)
    parser.add_argument("--target-tokens", type=int, default=25_000_000_000)
    parser.add_argument("--batch-per-chip", type=int, default=16)
    parser.add_argument("--auto-tune", action=argparse.BooleanOptionalAction, default=False, help="Benchmark candidate batch-per-chip sizes via cerebro_core.autotune.quick_tune and select peak tok/s")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--peak-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--restore-intra-norms", action="store_true", default=False, help="One-time rescue: rescale decayed core.intra_norms.weight rows (RMS < 0.5) back to RMS=1.0 preserving per-channel ratios")
    parser.add_argument("--z-loss-weight", type=float, default=1e-4)
    parser.add_argument("--scmer-lambda", type=float, default=0.25)
    parser.add_argument("--scmer-margin", type=float, default=0.12)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--engram", action=argparse.BooleanOptionalAction, default=True, help="Enable Growable Engram lookup shards (pass --no-engram for tiny core-only Phase 1 pretraining; attach later anytime)")
    parser.add_argument("--max-shards", type=int, default=6)
    parser.add_argument("--min-shards", type=int, default=1, help="Ensure at least this many Engram shards are attached on startup/resume (zero remapping of existing shards)")
    parser.add_argument("--engram-init-rows", type=int, default=65521, help="Initial Growable Engram Shard 0 rows (default: 65521 on TPU to reduce growth events)")
    parser.add_argument("--engram-hash-mode", type=str, default="auto", choices=["auto", "dc_poly", "dc_fnv"], help="DC chunk hash mode: dc_poly (parallel O(log L) associative_scan), dc_fnv (legacy serial scan), or auto")
    parser.add_argument("--grow-threshold", type=float, default=0.75)
    parser.add_argument("--xla-cache-dir", type=str, default="./checkpoints/xla_cache", help="Persistent JAX XLA compilation cache dir (zero recompile after restarts)")
    parser.add_argument("--matmul-precision", type=str, default="auto", choices=["auto", "default", "bfloat16", "high", "highest"], help="XLA matmul precision (auto picks bfloat16 on TPU/Ampere+, default on T4/older GPUs)")
    parser.add_argument("--compute-dtype", type=str, default="auto", choices=["auto", "bfloat16", "float32"], help="Forward/backward activation & 2D+ weight dtype (auto picks bfloat16 on TPU/Ampere+, float32 on T4/older GPUs)")
    parser.add_argument("--opt-dtype", type=str, default="auto", choices=["auto", "bfloat16", "float32"], help="AdamW m/v storage dtype for 2D+ matrices incl. Engram tables (auto picks bfloat16 on TPU/Ampere+ to halve optimizer HBM & boost tok/s; FP32 master weights always kept)")
    parser.add_argument("--util-every", type=int, default=0, help="Host-sync interval for Engram utilization tracking (0 = match log-every, eliminates per-step stalls)")
    parser.add_argument("--prefix-choices", type=str, default="0,16,64")
    parser.add_argument("--trimodal", action=argparse.BooleanOptionalAction, default=True, help="Enable trimodal (text + image + audio) pretraining blend so image_stem, audio_stem, and perceptual.* train from Step 0")
    parser.add_argument("--image-size", type=int, default=256, help="Static RGB image resolution [3, H, W] for trimodal vision batches")
    parser.add_argument("--audio-samples", type=int, default=40960, help="Static 16 kHz mono PCM waveform length for trimodal audio batches")
    parser.add_argument("--allow-synthetic-mm", action=argparse.BooleanOptionalAction, default=False, help="Allow synthetic image/audio fallback tensors when offline or HF vision/audio streams are unavailable")
    parser.add_argument("--jepa-weight", type=float, default=0.10, help="Hybrid JEPA masked latent prediction loss weight on vis_dc/aud_dc chunks (0.0 disables)")
    parser.add_argument("--thinking-bptt-cycles", type=int, default=4, help="Truncated BPTT cycles in deliberation loop (0 = full BPTT; default 4 for stronger multi-loop gradients)")
    parser.add_argument("--dc-max-chunks", type=int, default=0, help="Static H-Net DC chunk cap (0 = auto seq_len//2; e.g. 512 at seq_len=2048 doubles context with ~same HBM)")
    parser.add_argument("--resume-warmup-steps", type=int, default=200, help="Linear LR ramp steps after resuming a bare BF16 checkpoint so fresh AdamW moments (m=0, v=0) never shock trained weights")
    parser.add_argument("--engram-target-frac", type=float, default=0.10)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--cloud-sync-every", type=int, default=500)
    parser.add_argument("--telemetry-every", type=int, default=0, help="Remote loss_history/token_tracker sync interval in steps (0 = match log-every)")
    parser.add_argument("--run-id", type=str, default="", help="Optional run ID for website token_tracker (default: auto <model_name>_<unix_ts>)")
    parser.add_argument("--push-to-website", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap for smoke testing (0 = full target-tokens)")
    args = parser.parse_args()
    if not args.engram:
        print("[engram] Override: forcing --engram=True (--no-engram ignored).", flush=True)
        args.engram = True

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
    dev_kind = devices[0].device_kind.lower()
    _has_bf16_tc = (
        ("tpu" in dev_kind)
        or any(tok_g in dev_kind for tok_g in ("a100", "a10", "a800", "h100", "h200", "l4", "l40", "b100", "b200", "rtx 30", "rtx 40", "rtx 50", "rtx a", "3090", "3080", "3070", "3060", "3050", "4090", "4080", "4070", "4060", "5090", "5080"))
    )
    if args.compute_dtype == "auto":
        args.compute_dtype = "bfloat16" if _has_bf16_tc else "float32"
    if args.opt_dtype == "auto":
        args.opt_dtype = "bfloat16" if _has_bf16_tc else "float32"
    if args.matmul_precision == "auto":
        args.matmul_precision = "bfloat16" if _has_bf16_tc else "default"
    if args.matmul_precision and args.matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    if args.xla_cache_dir:
        os.makedirs(args.xla_cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", args.xla_cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    print("=" * 80, flush=True)
    print(f"CerebroSpheroid V6 TPU Trainer | preset={args.preset} model={args.model_name}", flush=True)
    print(f"Devices: {n_dev}x {devices[0].device_kind} | batch={args.batch_per_chip}/chip x {n_dev} chips x {args.grad_accum} accum = {eff_batch}", flush=True)
    print(f"Seq={args.seq_len} | Target={args.target_tokens/1e9:.2f}B tok | TotalSteps={total_steps:,} | from_scratch={args.from_scratch} | compute={args.compute_dtype} matmul={args.matmul_precision}", flush=True)
    print(f"SCMER: lambda={args.scmer_lambda} margin={args.scmer_margin} | PREFIX_CHOICES={prefix_choices} | Engram target={args.engram_target_frac}", flush=True)
    print("=" * 80, flush=True)

    hf_token = None
    try:
        hf_token = fetch_hf_token_from_website()
        print(f"[auth] HF token fetched dynamically: {bool(hf_token)}", flush=True)
    except Exception as exc:
        print(f"[auth] HF token skipped: {exc}", flush=True)

    cfg = ModelConfigV6(**PRESETS_V6[args.preset], use_engram=False, thinking_bptt_cycles=int(args.thinking_bptt_cycles), enable_multimodal=True)
    tok = ByteTokenizerV6()
    blend = load_trimodal_blend() if args.trimodal else load_three_head_blend()
    print(f"[blend] mode={'trimodal (text+vision+audio)' if args.trimodal else 'text-only'} | img={args.image_size}px | aud={args.audio_samples}smp", flush=True)

    k_m, k_e, rk = jax.random.split(jax.random.PRNGKey(2026), 3)
    params, buffers = init_params_v6(k_m, cfg)
    specs: List[EngramShardSpec] = []
    if args.engram:
        ep, s0 = init_growable_engram_shard(
            k_e, shard_id=0, head_dim=cfg.surface_dim, num_rows=args.engram_init_rows, gate_init=-2.0
        )
        params.update(ep)
        specs = [s0]
    start_step = 0
    resumed_hash_mode: str | None = None
    resumed_tokens_seen: int | None = None

    if not args.from_scratch:
        resumed = pull_and_load_ckpt(
            model_name=args.model_name, local_dir=args.ckpt_dir, try_remote=args.push_to_website
        )
        if resumed is not None:
            rmeta = getattr(resumed, "metadata", None) or {}
            resumed_hash_mode = rmeta.get("engram_hash_mode")
            if rmeta.get("tokens_seen") is not None:
                try:
                    resumed_tokens_seen = max(0, int(rmeta["tokens_seen"]))
                except (TypeError, ValueError):
                    resumed_tokens_seen = None
            rt = dict(resumed.tensors)
            si, di = rt.pop("core.src_indices", None), rt.pop("core.dst_indices", None)
            for k, v in rt.items():
                if (k in params and params[k].shape == v.shape) or (args.engram and k.startswith("gengram.")):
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
            if args.engram:
                loaded_specs: List[EngramShardSpec] = []
                sid = 0
                while f"gengram.s{sid}.table" in params:
                    tbl = params[f"gengram.s{sid}.table"]
                    loaded_specs.append(
                        EngramShardSpec(
                            shard_id=sid,
                            num_rows=int(tbl.shape[0]),
                            head_dim=int(tbl.shape[1]),
                            hash_seed=int(GROWABLE_SHARD_SEEDS[sid % len(GROWABLE_SHARD_SEEDS)]),
                        )
                    )
                    sid += 1
                if loaded_specs:
                    specs = loaded_specs
                else:
                    print("[engram] Core-only checkpoint detected; attached fresh Shard 0 (zero core disruption).", flush=True)
            else:
                specs = []
            start_step = int(resumed.step)
            print(f"[resume] Loaded {args.model_name} at step {start_step:,} (loss={resumed.loss:.4f}, shards={len(specs)})", flush=True)

    if args.restore_intra_norms and "core.intra_norms.weight" in params:
        _in_w = params["core.intra_norms.weight"].astype(jnp.float32)
        _rms = jnp.sqrt(jnp.mean(jnp.square(_in_w), axis=-1, keepdims=True) + 1e-12)
        _need = _rms < 0.5
        _in_new = jnp.where(_need, _in_w / _rms, _in_w).astype(params["core.intra_norms.weight"].dtype)
        _n_fixed = int(jnp.sum(_need))
        if _n_fixed > 0:
            params["core.intra_norms.weight"] = _in_new
            _old_rms = np.round(np.asarray(_rms).reshape(-1), 4).tolist()
            print(f"[norm-rescue] Restored {_n_fixed}/{_in_w.shape[0]} core.intra_norms.weight rows to RMS=1.0 (was {_old_rms})", flush=True)
        else:
            print("[norm-rescue] core.intra_norms.weight already healthy (all rows RMS >= 0.5).", flush=True)

    while args.engram and len(specs) < min(args.min_shards, args.max_shards):
        rk, gk = jax.random.split(rk)
        params, specs = append_growable_engram_shard(params, specs, gk, gate_init=-4.0)
        ns = specs[-1]
        print(f"[engram] Attached Shard {ns.shard_id} (rows={ns.num_rows}, order={ns.ngram_order}, zero remapping)", flush=True)

    if args.engram_hash_mode == "auto":
        engram_hash_mode = resumed_hash_mode if resumed_hash_mode in ("dc_poly", "dc_fnv") else ("dc_poly" if start_step == 0 else "dc_fnv")
    else:
        engram_hash_mode = args.engram_hash_mode
    use_fast_dc_hash = (engram_hash_mode == "dc_poly")

    core_m = sum(int(jnp.prod(jnp.array(v.shape))) for k, v in params.items() if not k.startswith("gengram.")) / 1e6
    dc_max_chunks = int(args.dc_max_chunks) if int(args.dc_max_chunks) > 0 else None
    print(f"[model] core={core_m:.1f}M | D={cfg.surface_dim} K={cfg.num_shells} swiglu={cfg.shell_swiglu_mult}x C={cfg.loop_budget_choices} | dc_max_chunks={dc_max_chunks or (args.seq_len + 1) // 2} | engram={'ON (' + str(len(specs)) + 's, ' + engram_hash_mode + ')' if args.engram else 'OFF (core-only)'}", flush=True)

    opt_2d_dtype = jnp.bfloat16 if args.opt_dtype == "bfloat16" else jnp.float32

    def _init_opt_buf(w: jnp.ndarray) -> jnp.ndarray:
        dt = opt_2d_dtype if (w.ndim >= 2 and jnp.issubdtype(w.dtype, jnp.floating)) else w.dtype
        return jnp.zeros(w.shape, dtype=dt)

    m = jax.tree_util.tree_map(_init_opt_buf, params)
    v = jax.tree_util.tree_map(_init_opt_buf, params)
    print(f"[opt] master=float32 | moments(2D+)={args.opt_dtype} | compute={args.compute_dtype}", flush=True)
    rep_params = _replicate(params, n_dev)
    rep_buffers = _replicate(buffers, n_dev)
    rep_m = _replicate(m, n_dev)
    rep_v = _replicate(v, n_dev)

    all_idx = jnp.arange(cfg.vocab_size, dtype=jnp.int32)
    pair_i, pair_j = jnp.triu_indices(cfg.vocab_size, k=1)

    use_bf16_compute = args.compute_dtype == "bfloat16"

    def _cast_for_compute(tree: Any) -> Any:
        if not use_bf16_compute:
            return tree
        return jax.tree_util.tree_map(
            lambda w: w.astype(jnp.bfloat16) if (w.dtype == jnp.float32 and w.ndim >= 2) else w,
            tree,
        )

    def _compile_step(active_specs: Tuple[EngramShardSpec, ...], has_img: bool, has_aud: bool):
        def _loss_fn(p, bufs, x, img, aud, step_scalar, c_scalar, p_scalar):
            p_fwd = _cast_for_compute(p)
            jepa_k = jax.random.fold_in(jax.random.PRNGKey(6004), step_scalar.astype(jnp.int32))
            logits, aux = v6_full_forward_jax(
                p_fwd,
                bufs,
                x,
                cfg,
                images=(img if has_img else None),
                audio=(aud if has_aud else None),
                loop_budget_dynamic=c_scalar,
                prefix_len_dynamic=p_scalar,
                max_chunks=dc_max_chunks,
                engram_specs=active_specs,
                engram_shell_target_frac=args.engram_target_frac,
                engram_fast_dc_hash=use_fast_dc_hash,
                jepa_key=jepa_k,
                is_training=True,
            )
            sl = logits[:, :-1, :].astype(jnp.float32)
            _tgt = x[:, 1:]
            _valid = (_tgt != tok.pad_token_id).astype(jnp.float32)
            _nll = -jnp.take_along_axis(jax.nn.log_softmax(sl, axis=-1), _tgt[:, :, None], axis=-1).squeeze(-1)
            ce = jnp.sum(_nll * _valid) / jnp.maximum(jnp.sum(_valid), 1.0)
            zl = jnp.mean(jnp.square(jax.scipy.special.logsumexp(sl, axis=-1)))
            reg = scmer_loss(
                p["sensory.embedding.weight"], all_idx, pair_i, pair_j, margin=args.scmer_margin, center=False
            )
            emb_norms = jnp.linalg.norm(p["sensory.embedding.weight"].astype(jnp.float32), axis=-1)
            emb_norm_pen = jnp.mean(jnp.square(jnp.maximum(emb_norms - 3.0, 0.0)))
            jepa_v = aux["jepa_loss"]
            total = (
                ce
                + args.z_loss_weight * zl
                + 0.03 * aux["dc_ratio_loss"]
                + 0.01 * aux["energy_loss"]
                + aux.get("shell_balance_loss", 0.0)
                + 0.02 * aux.get("tract_diversity_loss", 0.0)
                + 0.05 * aux["engram_shell_sparsity_loss"]
                + args.scmer_lambda * reg
                + args.jepa_weight * jepa_v
                + 1e-3 * emb_norm_pen
            )
            return total, (reg, aux["observed_compression_ratio"], jepa_v, aux["engram_last_idx"], aux["engram_shell_gates"])

        _donate = (0, 2, 3) if "tpu" in dev_kind else ()

        @functools.partial(jax.pmap, axis_name="dp", donate_argnums=_donate)
        def _step_fn(p, bufs, ms, vs, x_batch, img_batch, aud_batch, step_arr, lr_arr, c_arr, p_arr):
            if args.grad_accum <= 1:
                (loss_v, (reg_v, dc_v, jepa_v, last_idx, sgates)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                    p, bufs, x_batch, img_batch, aud_batch, step_arr, c_arr, p_arr
                )
            else:
                def _accum_body(carry, xb_tup):
                    xb, ib, ab = xb_tup
                    g_acc, l_acc, r_acc, d_acc, j_acc, _ = carry
                    (lv, (rv, dv, jv, lidx, sg)), g = jax.value_and_grad(_loss_fn, has_aux=True)(
                        p, bufs, xb, ib, ab, step_arr, c_arr, p_arr
                    )
                    g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)
                    return (g_acc, l_acc + lv, r_acc + rv, d_acc + dv, j_acc + jv, lidx), sg

                init_g = jax.tree_util.tree_map(jnp.zeros_like, p)
                init_lidx = jnp.zeros((x_batch.shape[1], x_batch.shape[2]), dtype=jnp.int32)
                (g_sum, l_sum, r_sum, d_sum, j_sum, last_idx), sg_hist = jax.lax.scan(
                    _accum_body,
                    (init_g, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), init_lidx),
                    (x_batch, img_batch, aud_batch),
                )
                inv = jnp.float32(1.0 / args.grad_accum)
                grads = jax.tree_util.tree_map(lambda g: g * inv, g_sum)
                loss_v, reg_v, dc_v, jepa_v = l_sum * inv, r_sum * inv, d_sum * inv, j_sum * inv
                sgates = sg_hist[-1]
            p_n, m_n, v_n, gn, clipped = _pmap_adamw_update(
                p, ms, vs, grads, step_arr, lr_arr, args.weight_decay, args.clip_norm
            )
            return p_n, m_n, v_n, jax.lax.pmean(loss_v, "dp"), jax.lax.pmean(reg_v, "dp"), jax.lax.pmean(dc_v, "dp"), jax.lax.pmean(jepa_v, "dp"), last_idx, sgates, gn, clipped

        return _step_fn

    logger: Any = None

    def _backup(step: int, loss: float, push: bool = False, wait: bool = False) -> None:
        hp = _unreplicate(rep_params)
        hb = _unreplicate(rep_buffers)
        ft = {
            **hp,
            "core.src_indices": np.asarray(hb[0], dtype=np.int32),
            "core.dst_indices": np.asarray(hb[1], dtype=np.int32),
        }
        _tok_seen = int(logger.cum_real_tokens) if logger is not None else int(step * tok_per_step)
        path, th = save_and_push_ckpt(
            ft,
            step=step,
            loss=loss,
            model_name=args.model_name,
            local_dir=args.ckpt_dir,
            metadata={
                "vocab_size": cfg.vocab_size,
                "thinking_cycles": cfg.thinking_cycles,
                "tokens_seen": _tok_seen,
                "engram_shards": len(specs),
                "engram_hash_mode": engram_hash_mode,
                "from_scratch": args.from_scratch,
            },
            push_remote=(args.push_to_website and push),
            async_push=True,
        )
        if wait and th:
            th.join()
            print(f"[sync] Completed -> {path} ({os.path.getsize(path)/1024**2:.1f} MB)", flush=True)

    if args.auto_tune:
        from cerebro_core.autotune.quick_tune import auto_tune_batch_size

        def _bench_bs(bs: int) -> Tuple[float, float]:
            fn_b = jax.jit(
                lambda p, bufs, xb: jax.value_and_grad(
                    lambda pp, xx: v6_full_forward_jax(
                        _cast_for_compute(pp), bufs, xx, cfg, loop_budget=2,
                        max_chunks=dc_max_chunks,
                        engram_specs=tuple(specs), engram_shell_target_frac=args.engram_target_frac,
                        engram_fast_dc_hash=use_fast_dc_hash, is_training=True,
                    )[0].mean(),
                    has_aux=False,
                )(p, xb)
            )
            xb = jnp.ones((bs, args.seq_len), dtype=jnp.int32)
            lv, _ = fn_b(params, buffers, xb)
            jax.block_until_ready(lv)
            t0 = time.time()
            for _ in range(2):
                lv, _ = fn_b(params, buffers, xb)
                jax.block_until_ready(lv)
            dt = (time.time() - t0) / 2.0
            return (bs * n_dev * args.seq_len) / max(1e-6, dt), dt * 1000.0

        if "tpu" in dev_kind:
            cands = (8, 16, 32, 64, 128)
        elif ("t4" in dev_kind or "p100" in dev_kind) and args.seq_len >= 1024:
            cands = (1, 2)
        elif "t4" in dev_kind or "p100" in dev_kind:
            cands = (2, 4, 8)
        else:
            cands = (1, 2, 4, 8, 16)
        tune_res = auto_tune_batch_size(_bench_bs, candidates=cands, fallback_batch=args.batch_per_chip)
        import gc
        gc.collect()
        jax.clear_caches()
        args.batch_per_chip = int(tune_res.batch_per_chip)
        global_batch = args.batch_per_chip * n_dev
        eff_batch = global_batch * args.grad_accum
        tok_per_step = eff_batch * args.seq_len
        total_steps = max(1, args.target_tokens // tok_per_step)
        if args.max_steps > 0:
            total_steps = min(total_steps, args.max_steps)
        print(f"[autotune] Updated schedule: batch={args.batch_per_chip}/chip x {n_dev} = {eff_batch} | TotalSteps={total_steps:,}", flush=True)

    cur_step = start_step
    batch_iter = _prefetch_iterator(
        _make_batch_iterator(
            blend,
            tok,
            hf_token,
            eff_batch,
            args.seq_len,
            lambda: min(1.0, cur_step / max(1, total_steps)),
            trimodal=args.trimodal,
            image_size=args.image_size,
            audio_samples=args.audio_samples,
            allow_synthetic_mm=args.allow_synthetic_mm,
        ),
        maxsize=12,
    )
    visited = np.zeros((specs[-1].num_rows,), dtype=np.bool_) if specs else np.zeros((1,), dtype=np.bool_)
    logger = V5LogTracker(
        total_steps,
        args.target_tokens,
        tok_per_step,
        start_step,
        args.scmer_lambda,
        args.scmer_margin,
        initial_real_tokens=resumed_tokens_seen,
    )
    rng = random.Random(42)
    cache: Dict[Tuple[int, bool, bool], Any] = {}
    last_loss = 0.0
    util_every = args.util_every if args.util_every > 0 else max(1, args.log_every)
    util = 0.0
    grow = False
    dummy_img_shape = (n_dev, args.grad_accum, args.batch_per_chip, 1) if args.grad_accum > 1 else (n_dev, args.batch_per_chip, 1)
    dummy_img_rep = jnp.zeros(dummy_img_shape, dtype=jnp.float32)

    last_ck = None
    _data_wait_sum = 0.0
    _data_wait_n = 0
    run_id = args.run_id.strip() or f"{args.model_name}_{int(time.time())}"
    telemetry_every = args.telemetry_every if args.telemetry_every > 0 else max(1, args.log_every)
    _source_env = detect_source_environment()
    _tokens_by_mod: Dict[str, int] = {}
    _tps_t0 = time.time()
    _tps_tok0 = int(logger.cum_real_tokens)
    _last_tps = 0.0
    for step_i in range(start_step + 1, total_steps + 1):
        cur_step = step_i
        c = int(rng.choice(cfg.loop_budget_choices))
        p_len = int(rng.choice(prefix_choices))

        _t_data0 = time.time()
        raw_batch, raw_img, raw_aud, mod_name = next(batch_iter)
        _data_wait_sum += (time.time() - _t_data0) * 1000.0
        _data_wait_n += 1
        has_img = raw_img is not None
        has_aud = raw_aud is not None
        ck = (len(specs), has_img, has_aud)
        if ck not in cache:
            if n_dev > 1 and "tpu" not in dev_kind:
                # Drain pending async GPU work before compiling/entering a new NCCL clique
                jax.block_until_ready(rep_params)
            print(f"[xla] Compiling executable for shards={len(specs)} img={has_img} aud={has_aud} (dynamic C & P -> 1 graph for all budgets/prefixes)", flush=True)
            cache[ck] = _compile_step(tuple(specs), has_img, has_aud)
        elif ck != last_ck and n_dev > 1 and "tpu" not in dev_kind:
            # Ensure both GPU ranks finish the previous pmap executable before switching cliques
            jax.block_until_ready(rep_params)
        last_ck = ck

        if args.grad_accum > 1:
            batch = raw_batch.reshape(n_dev, args.grad_accum, args.batch_per_chip, args.seq_len)
            img_b = jnp.asarray(raw_img.reshape(n_dev, args.grad_accum, args.batch_per_chip, 3, args.image_size, args.image_size)) if has_img else dummy_img_rep
            aud_b = jnp.asarray(raw_aud.reshape(n_dev, args.grad_accum, args.batch_per_chip, args.audio_samples)) if has_aud else dummy_img_rep
        else:
            batch = raw_batch.reshape(n_dev, args.batch_per_chip, args.seq_len)
            img_b = jnp.asarray(raw_img.reshape(n_dev, args.batch_per_chip, 3, args.image_size, args.image_size)) if has_img else dummy_img_rep
            aud_b = jnp.asarray(raw_aud.reshape(n_dev, args.batch_per_chip, args.audio_samples)) if has_aud else dummy_img_rep
        lr_now = cosine_lr(step_i, total_steps, args.warmup_steps, args.peak_lr, args.min_lr)
        if start_step > 0 and args.resume_warmup_steps > 0:
            _rs = step_i - start_step
            if _rs <= args.resume_warmup_steps:
                lr_now = max(1e-6, lr_now * (float(_rs) / float(args.resume_warmup_steps)))
        step_rep = jnp.full((n_dev,), step_i, dtype=jnp.int32)
        lr_rep = jnp.full((n_dev,), lr_now, dtype=jnp.float32)
        c_rep = jnp.full((n_dev,), c, dtype=jnp.int32)
        p_rep = jnp.full((n_dev,), p_len, dtype=jnp.int32)

        rep_params, rep_m, rep_v, lv, reg_v, dc_v, jepa_v, last_idx, sgates, gn, clipped = cache[ck](
            rep_params, rep_buffers, rep_m, rep_v, jnp.asarray(batch), img_b, aud_b, step_rep, lr_rep, c_rep, p_rep
        )
        need_log = (step_i == start_step + 1 or step_i % args.log_every == 0 or step_i == total_steps)
        need_save = (args.save_every > 0 and step_i % args.save_every == 0)
        need_util = (step_i % util_every == 0 or need_log)

        # Defer host-device sync to log/util/save boundaries so XLA pipelines asynchronously.
        if need_util and specs:
            visited[np.asarray(last_idx).reshape(-1)] = True
            util = float(visited.mean())
            grow = util >= args.grow_threshold

        if need_log or need_save:
            last_loss = float(lv[0])

        _is_pad = (raw_batch == tok.pad_token_id)
        _step_pad = int(np.sum(_is_pad))
        _step_real = int(raw_batch.size) - _step_pad
        _tokens_by_mod[mod_name] = _tokens_by_mod.get(mod_name, 0) + _step_real

        if need_log:
            last_reg = float(reg_v[0])
            last_jepa = float(jepa_v[0])
            gn_f = float(gn[0])
            was_clipped = bool(clipped[0])
            logger.record_step(clipped=was_clipped, real_tokens=_step_real, pad_tokens=_step_pad)
            _now_t = time.time()
            _dt_t = max(1e-6, _now_t - _tps_t0)
            _d_tok = int(logger.cum_real_tokens) - _tps_tok0
            if _d_tok > 0:
                _last_tps = _d_tok / _dt_t
            _tps_t0 = _now_t
            _tps_tok0 = int(logger.cum_real_tokens)
            sg_vals = np.round(np.asarray(sgates[0]), 2).tolist()
            _data_ms = round(_data_wait_sum / max(1, _data_wait_n), 1)
            _data_wait_sum = 0.0
            _data_wait_n = 0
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
                    extra={"P": p_len, "M": mod_name, "DataMS": _data_ms, "JEPA": round(last_jepa, 3), "EG": sg_vals},
                ),
                flush=True,
            )
        else:
            logger.record_step(clipped=False, real_tokens=_step_real, pad_tokens=_step_pad)

        need_telemetry = (
            args.push_to_website
            and (step_i == start_step + 1 or step_i % telemetry_every == 0 or step_i == total_steps or need_save)
        )
        if need_telemetry:
            if not (need_log or need_save):
                last_loss = float(lv[0])
            if math.isfinite(last_loss):
                import datetime
                push_remote_loss_history_async(
                    model=args.model_name,
                    records=[{
                        "step": int(step_i),
                        "loss": float(last_loss),
                        "eval_loss": None,
                        "status": "SMOOTH_DESCENT",
                        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "source": _source_env,
                    }],
                )
            push_remote_token_tracker_async(
                model=args.model_name,
                cumulative_tokens=int(logger.cum_real_tokens),
                target_tokens=int(args.target_tokens),
                tokens_by_dataset=dict(_tokens_by_mod),
                effective_batch_size=int(eff_batch),
                step=int(step_i),
                loss=float(last_loss) if math.isfinite(last_loss) else 0.0,
                tok_per_sec=float(_last_tps),
                run_id=run_id,
            )

        if need_save:
            _backup(
                step_i,
                last_loss,
                push=(args.cloud_sync_every > 0 and step_i % args.cloud_sync_every == 0),
            )

        if args.engram and grow and len(specs) < args.max_shards:
            import gc
            rk, gk = jax.random.split(rk)
            # Pull to host and drop old device executables + trees BEFORE allocating expanded shard buffers
            hp = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), rep_params)
            hm = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), rep_m)
            hv = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), rep_v)
            del rep_params, rep_m, rep_v
            cache.clear()
            jax.clear_caches()
            gc.collect()
            hp, specs = append_growable_engram_shard(hp, specs, gk, gate_init=-4.0)
            for k in hp:
                if k not in hm:
                    hm[k] = _init_opt_buf(hp[k])
                    hv[k] = _init_opt_buf(hp[k])
            rep_params = _replicate(hp, n_dev)
            rep_m = _replicate(hm, n_dev)
            rep_v = _replicate(hv, n_dev)
            del hp, hm, hv
            visited = np.zeros((specs[-1].num_rows,), dtype=np.bool_) if specs else np.zeros((1,), dtype=np.bool_)
            util = 0.0
            grow = False
            print(f"  + Grew Engram -> Shard {len(specs)-1} ({specs[-1].num_rows} rows) | zero remapping", flush=True)

    _backup(total_steps, last_loss, push=True, wait=True)
    if args.push_to_website:
        wait_for_telemetry_uploads(timeout=10.0)


if __name__ == "__main__":
    main()
