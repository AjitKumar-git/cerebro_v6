"""Compatibility shim forwarding to `cerebro_core.jax.spheroid_optimizer` with V6 model adapter registered."""
import sys as _sys
from cerebro_core.model_registry import register_model_adapter as _register
try:
    from src.jax.v6_model import training_rollout as _rollout
    from src.v6_config import ModelConfigV6 as _cfg_cls
    _register(family="v6", rollout_fn=_rollout, config_cls=_cfg_cls)
except ImportError:
    _register(family="v6")
import cerebro_core.jax.spheroid_optimizer as _impl
_sys.modules[__name__] = _impl
