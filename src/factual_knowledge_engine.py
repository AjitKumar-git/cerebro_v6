"""Compatibility shim forwarding to `cerebro_core.factual_knowledge_engine` (shared across V5/V6+)."""
import sys as _sys
from cerebro_core.model_registry import set_model_family as _set_fam
_set_fam("v6")
import cerebro_core.factual_knowledge_engine as _impl
_sys.modules[__name__] = _impl
