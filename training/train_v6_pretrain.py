"""
CerebroSpheroid V6: Native End-to-End Pretraining Entry Point
=============================================================

Unites every CerebroSpheroid V6 pillar in a single clean JAX script:
  - ByteTokenizerV6 (`vocab_size=288`, 0..255 bytes + 32 control/multimodal/FIM slots)
  - H-Net Dynamic Byte Chunking (`dc.*`, static TPU shapes + `dc_ratio_loss`)
  - Trimodal Stems (Text + Vision `image_stem.*` + Audio `audio_stem.*` + Video reuse)
  - Unified Causal Sensory Encoder (`is_causal=True`)
  - Concentric Spheroid Core (`0..K-1`, 100% unlocked — zero frozen shells)
  - Elastic Latent Recurrence + Pass Specialization (`loop.*`, random `C ~ {1..8}`)
  - DP-SBA Paged KV Book + Pathway 2 Open-Book Verification (`sba.*`)
  - Bare `bfloat16` checkpoint serialization (no optimizer momentum on remote sync)
  - Zero Google Drive dependency (local `./checkpoints/` scratch only)

Usage:
  python -m training.train_v6_pretrain --smoke-test
  python -m training.train_v6_pretrain --config configs/v6_compact_250m.json --steps 100
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from cerebro_core.jax.training_wrapper import (
    V5LogTracker,
    adamw_step,
    clip_grads_by_global_norm,
    cosine_lr,
    format_memory_str,
    get_host_rss_gb,
)
from cerebro_core.model_registry import set_model_family
from cerebro_core.sync.website_ckpt_sync import pull_and_load_ckpt, save_and_push_ckpt
from src.byte_tokenizer import ByteTokenizerV6
from src.jax.checkpoint import (
    infer_v6_config_from_checkpoint,
    load_jax_checkpoint,
    save_jax_safetensors,
)
from src.jax.elastic_recurrence import extract_loop_metadata
from src.jax.v6_model import init_params_v6, v6_full_forward_jax
from src.v6_config import ModelConfigV6, PRESETS_V6
from src.v6_three_head_blend import load_three_head_blend
from src.v6_trimodal_blend import load_trimodal_blend

set_model_family("v6")


def load_v6_config(
    config_path: Optional[str] = None,
    preset: Optional[str] = None,
) -> ModelConfigV6:
    """Build a `ModelConfigV6` from a JSON config file or named preset."""
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        valid = {f.name for f in dataclasses.fields(ModelConfigV6)}
        filtered: Dict[str, Any] = {}
        for k, v in raw.items():
            if k not in valid:
                continue
            if isinstance(v, list):
                filtered[k] = tuple(v)
            else:
                filtered[k] = v
        return ModelConfigV6(**filtered)
    if preset is not None and preset in PRESETS_V6:
        return ModelConfigV6(**PRESETS_V6[preset])
    return ModelConfigV6()


def cast_params_bare_bf16(params: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Convert all floating-point tensors strictly to bare `bfloat16` (zero optimizer state)."""
    out: Dict[str, jnp.ndarray] = {}
    for k, v in params.items():
        if jnp.issubdtype(v.dtype, jnp.floating):
            out[k] = v.astype(jnp.bfloat16)
        else:
            out[k] = v
    return out


def build_v6_checkpoint_metadata(
    config: ModelConfigV6,
    step: int,
    loss: float,
    model_name: str = "v6",
) -> Dict[str, Any]:
    """Build minimal scalar + architectural metadata dict for V6 checkpoints."""
    meta: Dict[str, Any] = {
        "step": int(step),
        "loss": float(loss),
        "model": str(model_name),
        "config": dataclasses.asdict(config),
    }
    meta.update(extract_loop_metadata(config))
    return meta


def save_v6_bare_bf16_checkpoint(
    ckpt_path: str,
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV6,
    step: int,
    loss: float,
    model_name: str = "v6",
) -> str:
    """Save bare `bfloat16` weights only (strictly zero optimizer momentum)."""
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    bf16_params = cast_params_bare_bf16(params)
    meta = build_v6_checkpoint_metadata(config, step=step, loss=loss, model_name=model_name)
    save_jax_safetensors(bf16_params, buffers, ckpt_path, meta=meta, opt_state=None, bare_bf16=True)
    return ckpt_path


def compute_v6_loss_and_grads(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    token_ids: jnp.ndarray,
    config: ModelConfigV6,
    *,
    images: Optional[jnp.ndarray] = None,
    audio: Optional[jnp.ndarray] = None,
    video: Optional[jnp.ndarray] = None,
    loop_budget: int = 2,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
    """Compute 100% loss-bearing next-byte CE + H-Net `dc_ratio_loss` + energy reg."""

    def _loss_fn(p: Dict[str, jnp.ndarray]):
        logits, aux = v6_full_forward_jax(
            p,
            buffers,
            token_ids,
            config,
            images=images,
            audio=audio,
            video=video,
            loop_budget=loop_budget,
            is_training=True,
        )
        # 100% loss-bearing next-byte cross-entropy (no -100 masking in pretraining)
        shift_logits = logits[:, :-1, :].astype(jnp.float32)
        shift_targets = token_ids[:, 1:]
        log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
        target_lp = jnp.take_along_axis(log_probs, shift_targets[:, :, None], axis=-1).squeeze(-1)
        ce_loss = -jnp.mean(target_lp)

        dc_w = float(getattr(config, "dc_ratio_loss_weight", 0.03))
        en_w = float(getattr(config, "energy_reg_weight", 0.01))
        total_loss = ce_loss + dc_w * aux["dc_ratio_loss"] + en_w * aux["energy_loss"]
        aux_out = {
            **aux,
            "ce_loss": ce_loss,
            "total_loss": total_loss,
        }
        return total_loss, aux_out

    (loss_val, aux_out), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
    return loss_val, grads, aux_out


def run_smoke_test(ckpt_dir: str = "./checkpoints") -> Dict[str, Any]:
    """Execute end-to-end V6 smoke test: text+vision+audio+video, random C in 1..8, all shells unlocked, bare bf16 save/load."""
    cfg = ModelConfigV6(
        vocab_size=288,
        surface_dim=128,
        radial_dim=64,
        num_shells=4,
        num_shortcut_tracts=8,
        top_k_tracts=4,
        num_heads=4,
        num_sensory_layers=2,
        max_phase_steps=128,
        sensory_position_steps=128,
        thinking_cycles=8,
        enable_multimodal=True,
        visual_dim=64,
        audio_dim=64,
        sba_page_size=16,
        sba_top_m_pages=2,
        dc_max_patch_len=8,
        dc_target_ratio=4.0,
        use_engram=False,
    )
    tok = ByteTokenizerV6()
    trimodal = load_trimodal_blend()
    three_head = load_three_head_blend()
    rng = random.Random(2026)

    key = jax.random.PRNGKey(2026)
    params, buffers = init_params_v6(key, cfg)
    # Give DP-SBA verify_gate a small non-zero value so upstream sba.* grads flow during smoke check
    params["sba.verify_gate"] = jnp.array(-2.0, dtype=jnp.float32)

    sample_text = (
        "CerebroSpheroid V6 smoke test with <image>img</image>, "
        "<audio>wav</audio>, and <video>clip</video> tokens."
    )
    ids = tok.encode(sample_text, add_bos=True, add_eos=True)
    seq_len = 64
    padded = (ids + [tok.pad_token_id] * seq_len)[:seq_len]
    token_ids = jnp.asarray([padded, padded], dtype=jnp.int32)

    k_img, k_aud, k_vid = jax.random.split(key, 3)
    images = jax.random.uniform(k_img, (2, 3, 32, 32), minval=-1.0, maxval=1.0)
    audio = jax.random.uniform(k_aud, (2, 1600), minval=-1.0, maxval=1.0)
    video = jax.random.uniform(k_vid, (2, 2, 3, 32, 32), minval=-1.0, maxval=1.0)

    # Sample modality + head role + random loop budget in {1..8}
    tri_spec = trimodal.sample(0.25, rng=rng)
    head_spec = three_head.sample(0.25, rng=rng)
    c_budget = int(tri_spec.loop_budget)

    loss_val, grads, aux = compute_v6_loss_and_grads(
        params,
        buffers,
        token_ids,
        cfg,
        images=images,
        audio=audio,
        video=video,
        loop_budget=c_budget,
    )
    assert jnp.isfinite(loss_val), f"Non-finite smoke loss: {loss_val}"

    # Verify 100% unlocked concentric shells + every V6 subsystem receives non-zero gradients
    for k in range(cfg.num_shells):
        assert float(jnp.linalg.norm(grads["core.intra_swiglu.w_down"][k])) > 0.0
        assert float(jnp.linalg.norm(grads["loop.shell_up"][k])) > 0.0
    assert float(jnp.linalg.norm(grads["dc.down_proj.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["dc.up_proj.weight"])) > 0.0
    assert float(jnp.abs(grads["sba.verify_gate"])) > 0.0
    assert float(jnp.linalg.norm(grads["image_stem.conv.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["audio_stem.conv.weight"])) > 0.0
    assert float(jnp.linalg.norm(grads["video_stem.temporal_pos"])) > 0.0

    # Verify bare bfloat16 checkpoint save/reload round-trip
    ckpt_path = os.path.join(ckpt_dir, "v6_smoke_bare_bf16.safetensors")
    save_v6_bare_bf16_checkpoint(ckpt_path, params, buffers, cfg, step=1, loss=float(loss_val), model_name="v6_smoke")
    loaded_params, loaded_buffers, loaded_cfg, loaded_meta = load_jax_checkpoint(ckpt_path)
    assert loaded_cfg.vocab_size == 288
    assert loaded_cfg.use_hnet_dc is True
    assert loaded_cfg.use_loop_conditioning is True
    assert loaded_cfg.use_dp_sba is True
    # Confirm every weight tensor on disk is strictly bare BF16 (zero optimizer state!)
    import struct as _struct
    _raw_bytes = Path(ckpt_path).read_bytes()
    _hdr_len = _struct.unpack("<Q", _raw_bytes[:8])[0]
    _hdr = json.loads(_raw_bytes[8 : 8 + _hdr_len].decode("utf-8"))
    _disk_weight_dtypes = {
        v["dtype"]
        for k, v in _hdr.items()
        if k not in ("__metadata__", "core.src_indices", "core.dst_indices")
    }
    assert _disk_weight_dtypes == {"BF16"}, f"Expected strictly BF16 on disk, got {_disk_weight_dtypes}"
    assert not os.path.exists(ckpt_path.replace(".safetensors", ".opt.safetensors"))
    assert len(loaded_params) == len(params) and len(loaded_buffers) == 2

    summary = {
        "loss": float(loss_val),
        "ce_loss": float(aux["ce_loss"]),
        "dc_ratio_loss": float(aux["dc_ratio_loss"]),
        "observed_compression_ratio": float(aux["observed_compression_ratio"]),
        "loop_budget": c_budget,
        "sampled_modality": tri_spec.modality,
        "sampled_head": head_spec.target_head,
        "ckpt_path": ckpt_path,
        "vocab_size": cfg.vocab_size,
        "num_shells_unlocked": cfg.num_shells,
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_training_loop(
    config: ModelConfigV6,
    *,
    steps: int = 10,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    batch_size: int = 2,
    seq_len: int = 64,
    ckpt_dir: str = "./checkpoints",
    save_every: int = 50,
    seed: int = 2026,
    use_remat: Optional[bool] = None,
    prefix_len: Optional[int] = None,
    prefix_len_choices: Tuple[int, ...] = (0, 8, 16, 32),
    trimodal: bool = True,
    image_size: int = 128,
    audio_samples: int = 16000,
    model_name: str = "v6_micro",
    website_sync: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run a pure-JAX AdamW pretraining loop with random `C in {1..8}` and bare `BF16` saves."""
    rng = random.Random(seed)
    trimodal = load_trimodal_blend()
    three_head = load_three_head_blend()

    key = jax.random.PRNGKey(seed)
    start_step = 0
    if resume:
        resumed = pull_and_load_ckpt(
            model_name=model_name,
            local_dir=ckpt_dir,
            try_remote=website_sync,
        )
        if resumed is not None:
            raw_t = dict(resumed.tensors)
            src_i = raw_t.pop("core.src_indices", None)
            dst_i = raw_t.pop("core.dst_indices", None)
            params = {k: jnp.asarray(v) for k, v in raw_t.items()}
            if src_i is not None and dst_i is not None:
                buffers = (jnp.asarray(src_i), jnp.asarray(dst_i))
            else:
                _, buffers = init_params_v6(key, config)
            start_step = int(resumed.step)
            print(f"[resume] Loaded {model_name} via cerebro_core from {resumed.ckpt_path} at step {start_step} (loss={resumed.loss:.4f})")
        else:
            params, buffers = init_params_v6(key, config)
    else:
        params, buffers = init_params_v6(key, config)
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.95, 1e-8

    def _loss_fn(p, tok_ids, images, audio, c_budget, p_len):
        logits, aux = v6_full_forward_jax(
            p,
            buffers,
            tok_ids,
            config,
            images=images,
            audio=audio,
            loop_budget=c_budget,
            is_training=True,
            prefix_len=p_len,
            use_remat=use_remat,
        )
        shift_logits = logits[:, :-1, :].astype(jnp.float32)
        shift_targets = tok_ids[:, 1:]
        lp = jax.nn.log_softmax(shift_logits, axis=-1)
        ce = -jnp.mean(jnp.take_along_axis(lp, shift_targets[:, :, None], axis=-1).squeeze(-1))
        dc_w = float(getattr(config, "dc_ratio_loss_weight", 0.03))
        en_w = float(getattr(config, "energy_reg_weight", 0.01))
        total = ce + dc_w * aux["dc_ratio_loss"] + en_w * aux["energy_loss"]
        return total, {"ce_loss": ce, "dc_ratio_loss": aux["dc_ratio_loss"], "obs_ratio": aux["observed_compression_ratio"]}

    last_loss = 0.0
    rk = jax.random.fold_in(key, 777)
    end_step = start_step + max(1, int(steps))
    tok_per_step = batch_size * seq_len
    logger = V5LogTracker(
        total_steps=end_step,
        target_tokens=end_step * tok_per_step,
        tokens_per_step=tok_per_step,
        start_step=start_step,
        scmer_lambda=0.0,
    )
    max_chunk_prefix = max(1, (seq_len // 4) - 1)
    valid_prefix_choices = [int(p) for p in prefix_len_choices if 0 <= int(p) <= max_chunk_prefix] or [0]
    for step_idx in range(start_step + 1, end_step + 1):
        progress = float(step_idx - 1) / float(max(1, end_step))
        tri_spec = trimodal.sample(progress, rng=rng)
        head_spec = three_head.sample(progress, rng=rng)
        c_budget = int(tri_spec.loop_budget)
        if prefix_len is not None:
            step_prefix_len = int(prefix_len) if int(prefix_len) > 0 else None
        else:
            picked_p = int(rng.choice(valid_prefix_choices))
            step_prefix_len = picked_p if picked_p > 0 else None

        rk, bk, ik, ak = jax.random.split(rk, 4)
        tok_ids = jax.random.randint(bk, (batch_size, seq_len), 0, 256, dtype=jnp.int32)
        step_images = (
            jax.random.uniform(ik, (batch_size, 3, image_size, image_size), minval=-1.0, maxval=1.0)
            if (trimodal and tri_spec.modality == "vision")
            else None
        )
        step_audio = (
            jax.random.uniform(ak, (batch_size, audio_samples), minval=-1.0, maxval=1.0)
            if (trimodal and tri_spec.modality == "audio")
            else None
        )

        (loss_val, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            params, tok_ids, step_images, step_audio, c_budget, step_prefix_len
        )
        gn = float(jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in jax.tree_util.tree_leaves(grads))))
        m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (1.0 - b1) * g, m, grads)
        v = jax.tree_util.tree_map(lambda vi, g: b2 * vi + (1.0 - b2) * g * g, v, grads)
        m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - b1 ** step_idx), m)
        v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - b2 ** step_idx), v)
        params = jax.tree_util.tree_map(
            lambda p_i, mh, vh: p_i - lr * (mh / (jnp.sqrt(vh) + eps) + (weight_decay * p_i if p_i.ndim >= 2 else 0.0)),
            params,
            m_hat,
            v_hat,
        )
        last_loss = float(loss_val)
        logger.record_step()
        print(
            logger.format_step(
                step=step_idx,
                loss=last_loss,
                lr=lr,
                grad_norm=gn,
                loop_budget=c_budget,
                dc_ratio=float(aux["obs_ratio"]),
                extra={"P": step_prefix_len or 0},
            )
            + f" | Mod: {tri_spec.modality} | Head: {head_spec.target_head}"
        )
        if save_every > 0 and (step_idx % save_every == 0 or step_idx == start_step + steps):
            flat_tensors = dict(params)
            flat_tensors["core.src_indices"] = buffers[0]
            flat_tensors["core.dst_indices"] = buffers[1]
            save_and_push_ckpt(
                flat_tensors,
                step=step_idx,
                loss=last_loss,
                model_name=model_name,
                local_dir=ckpt_dir,
                metadata={"vocab_size": config.vocab_size, **extract_loop_metadata(config)},
                push_remote=website_sync,
                async_push=True,
            )
    return {"steps": steps, "final_loss": last_loss, "ckpt_dir": ckpt_dir}


def main() -> None:
    parser = argparse.ArgumentParser(description="CerebroSpheroid V6 Native Pretraining")
    parser.add_argument("--config", type=str, default=None, help="Path to V6 JSON config.")
    parser.add_argument("--preset", type=str, default=None, help="Named preset from PRESETS_V6.")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints", help="Local checkpoint directory.")
    parser.add_argument("--steps", type=int, default=0, help="Number of training steps (>0 launches AdamW loop).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence length.")
    parser.add_argument("--save-every", type=int, default=50, help="Checkpoint interval.")
    parser.add_argument("--prefix-len", type=int, default=None, help="Optional Gated Bidir KV Builder prefix length.")
    parser.add_argument("--trimodal", action=argparse.BooleanOptionalAction, default=True, help="Pass image/audio tensors alongside text during pretraining.")
    parser.add_argument("--image-size", type=int, default=128, help="Static RGB image size [3, H, W] for trimodal steps.")
    parser.add_argument("--audio-samples", type=int, default=16000, help="Static 16 kHz mono audio length for trimodal steps.")
    parser.add_argument("--remat", action="store_true", help="Force gradient checkpointing in deliberation loop.")
    parser.add_argument("--model-name", type=str, default="v6_micro", help="Website checkpoint namespace.")
    parser.add_argument("--website-sync", action="store_true", help="Save/push/resume bare BF16 checkpoints via bioflo.in.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest local/website checkpoint.")
    parser.add_argument("--smoke-test", action="store_true", help="Run end-to-end V6 smoke test & bf16 ckpt round-trip.")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(ckpt_dir=args.ckpt_dir)
        return

    cfg = load_v6_config(config_path=args.config, preset=args.preset)
    print(
        f"Loaded CerebroSpheroid V6 config: vocab={cfg.vocab_size}, D={cfg.surface_dim}, "
        f"K={cfg.num_shells}, dc={cfg.use_hnet_dc}, loop={cfg.use_loop_conditioning} "
        f"({cfg.loop_budget_choices}), sba={cfg.use_dp_sba}, mot={cfg.use_dynamic_mot}"
    )
    if args.steps > 0:
        run_training_loop(
            cfg,
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            ckpt_dir=args.ckpt_dir,
            save_every=args.save_every,
            use_remat=True if args.remat else None,
            prefix_len=args.prefix_len,
            trimodal=args.trimodal,
            image_size=args.image_size,
            audio_samples=args.audio_samples,
            model_name=args.model_name,
            website_sync=args.website_sync,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
