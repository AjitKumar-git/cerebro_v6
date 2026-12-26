"""
CerebroSpheroid V6: Website Checkpoint Save & Resume Module (`bioflo.in`)
=========================================================================

Standalone module keeping `v6_model.py` and training scripts clean:
  - Saves strictly **bare `bfloat16` weights** (`bare_bf16=True`, zero optimizer
    momentum `opt_state`, `m`, `v`, `master_p`, `power_v`).
  - Uploads checkpoints asynchronously/synchronously to `bioflo.in` via
    `src.cloud_sync` (**zero Google Drive dependency**).
  - Pulls & resumes the latest remote checkpoint seamlessly (returning `None`
    when offline or when no remote checkpoint exists yet).
"""

from __future__ import annotations

import dataclasses
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from .cloud_sync import (
    get_sync_token,
    pull_checkpoint,
    push_checkpoint,
    push_checkpoint_async,
)
from .jax.checkpoint import load_jax_checkpoint, save_jax_safetensors
from .jax.elastic_recurrence import extract_loop_metadata
from .v6_config import ModelConfigV6


@dataclass(frozen=True)
class ResumedV6Checkpoint:
    params: Dict[str, jnp.ndarray]
    buffers: Tuple[jnp.ndarray, jnp.ndarray]
    config: ModelConfigV6
    step: int
    loss: float
    ckpt_path: str
    meta: Dict[str, Any]


def _cast_bare_bf16(params: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Convert all floating-point tensors strictly to bare `bfloat16`."""
    return {
        k: (v.astype(jnp.bfloat16) if hasattr(v, "dtype") and jnp.issubdtype(v.dtype, jnp.floating) else v)
        for k, v in params.items()
    }


def _build_metadata(
    config: ModelConfigV6,
    step: int,
    loss: float,
    model_name: str,
    eval_loss: Optional[float] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "step": int(step),
        "loss": float(loss),
        "model": str(model_name),
        "config": dataclasses.asdict(config),
    }
    if eval_loss is not None:
        meta["eval_loss"] = float(eval_loss)
    meta.update(extract_loop_metadata(config))
    return meta


def save_and_push_v6_checkpoint(
    params: Dict[str, jnp.ndarray],
    buffers: Tuple[jnp.ndarray, jnp.ndarray],
    config: ModelConfigV6,
    *,
    step: int,
    loss: float,
    model_name: str = "v6_micro",
    local_dir: str = "./checkpoints",
    target_type: str = "latest",
    eval_loss: Optional[float] = None,
    push_remote: bool = True,
    async_push: bool = True,
    token: Optional[str] = None,
    url: Optional[str] = None,
    source_node: Optional[str] = None,
) -> Tuple[str, Optional[threading.Thread]]:
    """Save bare `BF16` weights locally and optionally push to `bioflo.in`.

    Strictly excludes optimizer state (`opt_state=None`, `bare_bf16=True`).
    Returns `(local_ckpt_path, upload_thread_or_none)`.
    """
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, f"{model_name}_{target_type}_bare_bf16.safetensors")

    bf16_params = _cast_bare_bf16(params)
    meta = _build_metadata(config, step=step, loss=loss, model_name=model_name, eval_loss=eval_loss)
    save_jax_safetensors(bf16_params, buffers, local_path, meta=meta, opt_state=None, bare_bf16=True)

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


def pull_and_resume_v6_checkpoint(
    *,
    model_name: str = "v6_micro",
    local_dir: str = "./checkpoints",
    target_type: str = "latest",
    try_remote: bool = True,
    token: Optional[str] = None,
    url: Optional[str] = None,
) -> Optional[ResumedV6Checkpoint]:
    """Pull latest bare `BF16` checkpoint from `bioflo.in` (or load local copy).

    Returns `None` if neither remote nor local checkpoint is available so
    fresh Step-0 training starts cleanly without crashing.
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
            print(f"[v6_website_sync] Remote pull unavailable ({exc}); checking local copy.")

    if not os.path.exists(local_path):
        return None

    params, buffers, cfg, meta = load_jax_checkpoint(local_path)
    step = int(meta.get("step", 0)) if isinstance(meta, dict) else 0
    loss = float(meta.get("loss", 0.0)) if isinstance(meta, dict) else 0.0
    return ResumedV6Checkpoint(
        params=params,
        buffers=buffers,
        config=cfg,
        step=step,
        loss=loss,
        ckpt_path=local_path,
        meta=meta if isinstance(meta, dict) else {},
    )
