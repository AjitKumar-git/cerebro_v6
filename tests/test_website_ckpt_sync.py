"""Tests for model-independent website checkpoint sync (`src/website_ckpt_sync.py`)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.website_ckpt_sync import pull_and_load_ckpt, save_and_push_ckpt


def test_generic_bare_bf16_save_push_and_pull_roundtrip(tmp_path: Path):
    # Completely arbitrary model dict — zero V5/V6/config dependency!
    rng = np.random.default_rng(0)
    tensors = {
        "layer0.weight": rng.standard_normal((16, 32)).astype(np.float32),
        "layer0.bias": rng.standard_normal((32,)).astype(np.float32),
        "router.indices": np.arange(8, dtype=np.int32),
    }

    with patch("src.website_ckpt_sync.push_checkpoint") as mock_push:
        ckpt_path, th = save_and_push_ckpt(
            tensors,
            step=123,
            loss=1.25,
            model_name="any_arbitrary_model",
            local_dir=str(tmp_path),
            metadata={"arch": "custom_xyz", "note": "model-independent"},
            push_remote=True,
            async_push=False,
            token="tok",
        )
        assert th is None
        assert os.path.exists(ckpt_path)
        assert mock_push.call_count == 1
        assert mock_push.call_args.kwargs["step"] == 123

    # Verify raw on-disk header: floats strictly BF16, integers preserved as I32
    raw = Path(ckpt_path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    assert hdr["layer0.weight"]["dtype"] == "BF16"
    assert hdr["layer0.bias"]["dtype"] == "BF16"
    assert hdr["router.indices"]["dtype"] == "I32"

    with patch("src.website_ckpt_sync.pull_checkpoint", return_value=True):
        loaded = pull_and_load_ckpt(
            model_name="any_arbitrary_model",
            local_dir=str(tmp_path),
            try_remote=True,
            token="tok",
        )
    assert loaded is not None
    assert loaded.step == 123
    assert abs(loaded.loss - 1.25) < 1e-6
    assert loaded.metadata["arch"] == "custom_xyz"
    assert np.array_equal(loaded.tensors["router.indices"], tensors["router.indices"])
    # BF16 round-trip tolerance
    assert np.allclose(loaded.tensors["layer0.weight"], tensors["layer0.weight"], atol=2e-2, rtol=2e-2)


def test_generic_pull_returns_none_when_offline_or_missing(tmp_path: Path):
    with patch("src.website_ckpt_sync.pull_checkpoint", return_value=False):
        assert pull_and_load_ckpt(model_name="missing", local_dir=str(tmp_path)) is None

    with patch("src.website_ckpt_sync.pull_checkpoint", side_effect=RuntimeError("offline")):
        assert pull_and_load_ckpt(model_name="missing", local_dir=str(tmp_path)) is None
