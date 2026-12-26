"""
Model-Independent Website Checkpoint Save & Resume (`src/website_ckpt_sync.py`)
===============================================================================

Zero coupling to any specific model class, config dataclass, or version:
  - Works with ANY flat `Dict[str, array]` (V5, V6, V7, Transformers, etc.).
  - Writes standard `.safetensors` directly with **bare `BF16`** for every
    floating-point tensor (preserves exact integer dtypes for index buffers).
  - Strictly excludes optimizer momentum (`opt_state`, `m`, `v`, etc.).
  - Syncs asynchronously/synchronously via `src.cloud_sync` (**zero Google Drive**).
"""

from __future__ import annotations

import json
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .cloud_sync import (
    get_sync_token,
    pull_checkpoint,
    push_checkpoint,
    push_checkpoint_async,
)


_NP_TO_ST_DTYPE = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("int16"): "I16",
    np.dtype("int32"): "I32",
    np.dtype("int64"): "I64",
    np.dtype("uint16"): "U16",
    np.dtype("uint32"): "U32",
    np.dtype("uint64"): "U64",
}

_ST_TO_NP_DTYPE = {v: k for k, v in _NP_TO_ST_DTYPE.items()}


@dataclass(frozen=True)
class LoadedCheckpoint:
    tensors: Dict[str, np.ndarray]
    metadata: Dict[str, Any]
    step: int
    loss: float
    ckpt_path: str


def _f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> raw BF16 little-endian bytes (zero extra deps)."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    bf16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return bf16.tobytes()


def _bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def _write_bare_bf16_safetensors(
    path: str,
    tensors: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    """Atomically write any tensor dict as standard `.safetensors` with bare BF16 floats."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header: Dict[str, Any] = {
        "__metadata__": {
            "format": "bare_bf16_generic_safetensors",
            "metadata_json": json.dumps(metadata, default=str),
            "step": str(metadata.get("step", 0)),
            "loss": str(metadata.get("loss", 0.0)),
            "model": str(metadata.get("model", "")),
        }
    }
    chunks = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.asarray(tensors[key])
        if np.issubdtype(arr.dtype, np.floating) or str(arr.dtype) == "bfloat16":
            raw = _f32_to_bf16_bytes(arr.astype(np.float32))
            st_dtype = "BF16"
        else:
            st_dtype = _NP_TO_ST_DTYPE.get(arr.dtype)
            if st_dtype is None:
                arr = arr.astype(np.int32)
                st_dtype = "I32"
            raw = np.ascontiguousarray(arr).tobytes()
        end = offset + len(raw)
        header[key] = {"dtype": st_dtype, "shape": list(arr.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp_path = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    os.replace(tmp_path, path)


def _read_bare_bf16_safetensors(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Read standard `.safetensors` into `{name: np.ndarray}` + decoded JSON metadata."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data = f.read()

    st_meta = header.pop("__metadata__", {})
    meta_raw = st_meta.get("metadata_json")
    metadata: Dict[str, Any] = json.loads(meta_raw) if meta_raw else dict(st_meta)

    tensors: Dict[str, np.ndarray] = {}
    for key, info in header.items():
        st_dtype = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = data[start:end]
        if st_dtype == "BF16":
            tensors[key] = _bf16_bytes_to_f32(buf, shape)
        elif st_dtype == "F32":
            tensors[key] = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        elif st_dtype == "F16":
            tensors[key] = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
        elif st_dtype in _ST_TO_NP_DTYPE:
            tensors[key] = np.frombuffer(buf, dtype=_ST_TO_NP_DTYPE[st_dtype]).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for key {key!r}")
    return tensors, metadata


def save_and_push_ckpt(
    tensors: Dict[str, Any],
    *,
    step: int,
    loss: float,
    model_name: str,
    local_dir: str = "./checkpoints",
    target_type: str = "latest",
    metadata: Optional[Dict[str, Any]] = None,
    push_remote: bool = True,
    async_push: bool = True,
    token: Optional[str] = None,
    url: Optional[str] = None,
    source_node: Optional[str] = None,
) -> Tuple[str, Optional[threading.Thread]]:
    """Save any model tensor dict as bare `BF16` `.safetensors` and push to `bioflo.in`."""
    local_path = os.path.join(local_dir, f"{model_name}_{target_type}_bare_bf16.safetensors")
    meta: Dict[str, Any] = dict(metadata) if metadata else {}
    meta.update({"step": int(step), "loss": float(loss), "model": str(model_name)})

    _write_bare_bf16_safetensors(local_path, tensors, meta)
    if not push_remote:
        return local_path, None

    resolved_token = token if token is not None else get_sync_token()
    if async_push:
        th = push_checkpoint_async(
            file_path=local_path,
            step=int(step),
            loss=float(loss),
            target_type=target_type,
            model=model_name,
            source_node=source_node,
            url=url,
            token=resolved_token or None,
        )
        return local_path, th

    push_checkpoint(
        file_path=local_path,
        step=int(step),
        loss=float(loss),
        target_type=target_type,
        model=model_name,
        source_node=source_node,
        url=url,
        token=resolved_token or None,
    )
    return local_path, None


def pull_and_load_ckpt(
    *,
    model_name: str,
    local_dir: str = "./checkpoints",
    target_type: str = "latest",
    try_remote: bool = True,
    token: Optional[str] = None,
    url: Optional[str] = None,
) -> Optional[LoadedCheckpoint]:
    """Pull latest bare `BF16` `.safetensors` from `bioflo.in` (or local fallback).

    Returns `None` if unavailable or offline so fresh training starts cleanly.
    """
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, f"{model_name}_{target_type}_bare_bf16.safetensors")

    if try_remote:
        try:
            resolved_token = token if token is not None else get_sync_token()
            ok = pull_checkpoint(
                local_dest=local_path,
                target_type=target_type,
                model=model_name,
                url=url,
                token=resolved_token or None,
                show_progress=False,
            )
            if not ok and not os.path.exists(local_path):
                return None
        except Exception as exc:
            print(f"[website_ckpt_sync] Remote pull unavailable ({exc}); checking local copy.")

    if not os.path.exists(local_path):
        return None

    tensors, meta = _read_bare_bf16_safetensors(local_path)
    return LoadedCheckpoint(
        tensors=tensors,
        metadata=meta,
        step=int(meta.get("step", 0)),
        loss=float(meta.get("loss", 0.0)),
        ckpt_path=local_path,
    )
