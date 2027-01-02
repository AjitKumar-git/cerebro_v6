"""
Lazy V6 adapter registration for `cerebro_core.model_registry`.

Keeps `cerebro_core` completely free of `src.*` / `scripts.*` imports while
avoiding eager JAX/model imports when importing lightweight `src` submodules.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cerebro_core.model_registry import register_model_adapter


def register_v6_adapter() -> None:
    """Lazily registers V6 config, model, checkpoint, tokenizer, and eval hooks."""
    kwargs: Dict[str, Any] = {"family": "v6"}

    try:
        from src.v6_config import ModelConfigV6, PRESETS_V6, resolve_engram_layout

        kwargs["config_cls"] = ModelConfigV6
        kwargs["presets"] = PRESETS_V6
        kwargs["engram_layout_resolver"] = resolve_engram_layout
    except ImportError:
        pass

    try:
        from src.jax.v6_model import (
            init_params_v6,
            training_rollout,
            v6_full_forward_jax,
        )

        kwargs["init_params_fn"] = init_params_v6
        kwargs["forward_fn"] = v6_full_forward_jax
        kwargs["rollout_fn"] = training_rollout
    except ImportError:
        pass

    checkpoint_ops: Dict[str, Callable[..., Any]] = {}
    try:
        from src.jax.checkpoint import (
            _serialize_meta_dict,
            discover_latest_checkpoint,
            load_raw_checkpoint_dict,
        )

        checkpoint_ops["load_raw_checkpoint_dict"] = load_raw_checkpoint_dict
        checkpoint_ops["serialize_meta_dict"] = _serialize_meta_dict
        checkpoint_ops["discover_latest_checkpoint"] = discover_latest_checkpoint
    except ImportError:
        pass
    if checkpoint_ops:
        kwargs["checkpoint_ops"] = checkpoint_ops

    try:
        from src.byte_tokenizer import ByteTokenizerV6

        kwargs["tokenizer_cls"] = ByteTokenizerV6
    except ImportError:
        pass

    try:
        from src.jax.eval_runtime import JAXCerebroEngine

        kwargs["eval_engine_cls"] = JAXCerebroEngine
    except ImportError:
        pass

    try:
        from src.jax.growable_engram import EngramShardSpec, GROWABLE_SHARD_SEEDS

        kwargs["engram_shard_spec_cls"] = EngramShardSpec
        kwargs["engram_shard_seeds"] = GROWABLE_SHARD_SEEDS
    except ImportError:
        pass

    register_model_adapter(**kwargs)
