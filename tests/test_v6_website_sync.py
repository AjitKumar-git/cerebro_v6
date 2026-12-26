"""Tests for standalone website checkpoint save & resume module (`src/v6_website_sync.py`)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp

from src.jax.v6_model import init_params_v6
from src.v6_config import ModelConfigV6
from src.v6_website_sync import (
    pull_and_resume_v6_checkpoint,
    save_and_push_v6_checkpoint,
)


def test_save_and_push_strictly_bare_bf16_and_resume_roundtrip(tmp_path: Path):
    cfg = ModelConfigV6(
        vocab_size=288,
        surface_dim=64,
        radial_dim=32,
        num_shells=4,
        num_shortcut_tracts=4,
        top_k_tracts=2,
        num_heads=4,
        num_sensory_layers=1,
        max_phase_steps=32,
        sensory_position_steps=32,
        use_engram=False,
        enable_multimodal=False,
    )
    params, buffers = init_params_v6(jax.random.PRNGKey(0), cfg)

    with patch("src.v6_website_sync.push_checkpoint") as mock_push:
        ckpt_path, th = save_and_push_v6_checkpoint(
            params,
            buffers,
            cfg,
            step=42,
            loss=2.345,
            model_name="v6_test",
            local_dir=str(tmp_path),
            push_remote=True,
            async_push=False,
            token="test-tok",
        )
        assert th is None
        assert os.path.exists(ckpt_path)
        assert mock_push.call_count == 1
        assert mock_push.call_args.kwargs["step"] == 42
        assert mock_push.call_args.kwargs["model"] == "v6_test"

    # Confirm strictly BF16 weights on disk (zero optimizer momentum!)
    raw = Path(ckpt_path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    weight_dtypes = {
        v["dtype"]
        for k, v in hdr.items()
        if k not in ("__metadata__", "core.src_indices", "core.dst_indices")
    }
    assert weight_dtypes == {"BF16"}
    assert not os.path.exists(ckpt_path.replace(".safetensors", ".opt.safetensors"))

    # Pull/resume round-trip preserves step, loss, config, and tensor count
    with patch("src.v6_website_sync.pull_checkpoint", return_value=True):
        resumed = pull_and_resume_v6_checkpoint(
            model_name="v6_test",
            local_dir=str(tmp_path),
            try_remote=True,
            token="test-tok",
        )
    assert resumed is not None
    assert resumed.step == 42
    assert abs(resumed.loss - 2.345) < 1e-4
    assert resumed.config.vocab_size == 288
    assert len(resumed.params) == len(params)


def test_pull_and_resume_returns_none_when_missing_or_offline(tmp_path: Path):
    with patch("src.v6_website_sync.pull_checkpoint", return_value=False):
        assert pull_and_resume_v6_checkpoint(model_name="nonexistent_v6", local_dir=str(tmp_path)) is None

    with patch("src.v6_website_sync.pull_checkpoint", side_effect=RuntimeError("offline")):
        assert pull_and_resume_v6_checkpoint(model_name="nonexistent_v6", local_dir=str(tmp_path)) is None
