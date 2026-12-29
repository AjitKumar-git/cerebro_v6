"""Tests for the CerebroSpheroid V6 Trimodal (Text + Vision + Audio) pretraining blend."""

from __future__ import annotations

import random
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

from src.jax.v6_model import encode_audio_stem, encode_image_stem, init_params_v6, v6_full_forward_jax
from src.v6_config import ModelConfigV6
from src.v6_trimodal_blend import (
    decode_audio_to_1d,
    decode_image_to_nchw,
    extract_caption_text,
    load_trimodal_blend,
    pad_or_crop_audio_1d,
    pad_or_crop_image_nchw,
)


def test_trimodal_blend_validates_and_covers_all_modalities():
    sched = load_trimodal_blend()
    assert len(sched.stages) == 4
    for p in (0.0, 0.25, 0.50, 0.75, 0.95, 1.0):
        shares = sched.get_modality_shares(p)
        assert set(shares.keys()) == {"text", "vision", "audio"}
        assert abs(sum(shares.values()) - 1.0) < 1e-6
        assert all(v >= 0.12 for v in shares.values())


def test_trimodal_blend_empirical_sampling_matches_targets():
    sched = load_trimodal_blend()
    rng = random.Random(1234)
    for progress in (0.10, 0.50, 0.75, 0.92):
        n = 4000
        counts = Counter()
        cycle_counts = Counter()
        for _ in range(n):
            spec = sched.sample(progress, rng=rng)
            counts[spec.modality] += 1
            cycle_counts[spec.loop_budget] += 1
        assert set(cycle_counts.keys()) == {1, 2, 3, 4, 5, 6, 7, 8}
        targets = sched.get_modality_shares(progress)
        for mod in ("text", "vision", "audio"):
            emp = counts[mod] / n
            assert abs(emp - targets[mod]) < 0.035, (
                f"progress={progress}, mod={mod}: emp={emp:.3f} vs target={targets[mod]:.3f}"
            )


def test_trimodal_static_buckets_execute_through_v6_stems():
    cfg = ModelConfigV6(
        vocab_size=272,
        surface_dim=128,
        radial_dim=64,
        num_shells=4,
        num_shortcut_tracts=8,
        top_k_tracts=4,
        num_heads=4,
        num_sensory_layers=2,
        enable_multimodal=True,
        visual_dim=64,
        audio_dim=64,
        use_engram=False,
    )
    params, _ = init_params_v6(jax.random.PRNGKey(0), cfg)

    img = pad_or_crop_image_nchw(np.random.uniform(-1, 1, size=(3, 180, 200)), target_size=256)
    img_b = jnp.asarray(img[None, :, :, :])  # [1, 3, 256, 256]
    vis_toks = encode_image_stem(params, img_b, patch_size=16)
    assert vis_toks.shape == (1, 256, 64)
    assert jnp.all(jnp.isfinite(vis_toks))

    wav = pad_or_crop_audio_1d(np.random.uniform(-1, 1, size=(16000,)), target_samples=40960)
    wav_b = jnp.asarray(wav[None, :])  # [1, 40960]
    aud_toks = encode_audio_stem(params, wav_b, kernel_size=400, stride=160)
    assert aud_toks.shape[0] == 1 and aud_toks.shape[2] == 64
    assert jnp.all(jnp.isfinite(aud_toks))


def test_trimodal_decoders_and_caption_extractor():
    img_hwc = np.random.randint(0, 256, size=(64, 80, 3), dtype=np.uint8)
    out_img = decode_image_to_nchw(img_hwc, target_size=128)
    assert out_img is not None and out_img.shape == (3, 128, 128)
    assert float(out_img.min()) >= -1.0 and float(out_img.max()) <= 1.0

    aud_dict = {"array": np.random.uniform(-1, 1, size=(24000,)).astype(np.float32), "sampling_rate": 24000}
    out_aud = decode_audio_to_1d(aud_dict, target_samples=16000, target_sr=16000)
    assert out_aud is not None and out_aud.shape == (16000,)
    assert float(out_aud.min()) >= -1.0 and float(out_aud.max()) <= 1.0

    assert extract_caption_text({"caption": "A bright nebula"}) == "A bright nebula"
    assert extract_caption_text({"sentence": "Spoken audio text"}) == "Spoken audio text"
    assert extract_caption_text({"conversations": [{"value": "Desc 1"}, {"value": "Desc 2"}]}) == "Desc 1 Desc 2"


def test_trimodal_pretrain_grads_and_text_causality():
    cfg = ModelConfigV6(
        vocab_size=288,
        surface_dim=128,
        radial_dim=64,
        num_shells=4,
        num_shortcut_tracts=8,
        top_k_tracts=4,
        num_heads=4,
        num_sensory_layers=2,
        max_phase_steps=256,
        sensory_position_steps=256,
        thinking_cycles=2,
        enable_multimodal=True,
        visual_dim=64,
        audio_dim=64,
        dc_max_patch_len=8,
        use_engram=False,
    )
    params, buffers = init_params_v6(jax.random.PRNGKey(7), cfg)
    toks = jax.random.randint(jax.random.PRNGKey(8), (1, 32), 0, 256, dtype=jnp.int32)
    imgs = jax.random.uniform(jax.random.PRNGKey(9), (1, 3, 64, 64), minval=-1.0, maxval=1.0)
    auds = jax.random.uniform(jax.random.PRNGKey(10), (1, 3200), minval=-1.0, maxval=1.0)

    def _loss(p):
        logits, aux = v6_full_forward_jax(
            p, buffers, toks, cfg, images=imgs, audio=auds, loop_budget=2, is_training=True
        )
        sl = logits[:, :-1, :].astype(jnp.float32)
        ce = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(sl, axis=-1), toks[:, 1:, None], axis=-1))
        return ce + 0.03 * aux["dc_ratio_loss"] + 0.1 * aux["jepa_loss"], aux

    (lv, aux), grads = jax.value_and_grad(_loss, has_aux=True)(params)
    assert jnp.isfinite(lv)
    assert float(aux["jepa_loss"]) > 0.0
    assert float(aux["vis_compression_ratio"]) >= 1.0
    assert float(aux["aud_compression_ratio"]) >= 1.0
    for k in (
        "image_stem.conv.weight",
        "audio_stem.conv.weight",
        "perceptual.linear.weight",
        "sensory.embedding.weight",
        "vis_dc.down_proj.weight",
        "aud_dc.down_proj.weight",
        "jepa.pred_proj1.weight",
        "jepa.pred_proj2.weight",
        "jepa.mask_token",
    ):
        gn = float(jnp.linalg.norm(grads[k]))
        assert np.isfinite(gn) and gn > 0.0, f"Expected live non-zero grad for {k}, got {gn}"

    # Verify BF16 compute dtype compatibility for stems + perceptual projection
    p_bf16 = jax.tree_util.tree_map(
        lambda w: w.astype(jnp.bfloat16) if (w.dtype == jnp.float32 and w.ndim >= 2) else w,
        params,
    )
    logits_bf16, _ = v6_full_forward_jax(
        p_bf16, buffers, toks, cfg, images=imgs, audio=auds, loop_budget=2, is_training=False
    )
    assert jnp.all(jnp.isfinite(logits_bf16))

    # Strict causality on text outputs with images & audio prefix present
    toks_alt = toks.at[:, 16:].set((toks[:, 16:] + 73) % 256)
    l1, _ = v6_full_forward_jax(params, buffers, toks, cfg, images=imgs, audio=auds, loop_budget=2, is_training=False)
    l2, _ = v6_full_forward_jax(params, buffers, toks_alt, cfg, images=imgs, audio=auds, loop_budget=2, is_training=False)
    diff = float(jnp.max(jnp.abs(l1[:, :16, :] - l2[:, :16, :])))
    assert diff < 1e-5, f"Future text token leaked into prefix under trimodal forward: max_diff={diff}"
