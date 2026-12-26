"""Tests for the CerebroSpheroid V6 Trimodal (Text + Vision + Audio) pretraining blend."""

from __future__ import annotations

import random
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

from src.jax.v6_model import encode_audio_stem, encode_image_stem, init_params_v6
from src.v6_config import ModelConfigV6
from src.v6_trimodal_blend import (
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
