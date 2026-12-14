"""Resolve historical class paths while loading pickled Torch models."""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional, Tuple

from .nequip import Nequip
from .painn import Painn

_ALIAS_TABLE: Dict[Tuple[str, str], Any] = {}


def register_class_alias(module_path: str, old_name: str, new_obj: Any) -> None:
    key = (module_path, old_name)
    _ALIAS_TABLE[key] = new_obj
    module = sys.modules.get(module_path)
    if module is None:
        module = importlib.import_module(module_path)
    setattr(module, old_name, new_obj)


class OutputSpec:
    """Keep historical readout metadata loadable and serializable during upgrades."""

    def __init__(
        self,
        key: str,
        dim: int = 1,
        is_atomwise: bool = False,
        reduction: Optional[str] = "sum",
        atomwise_key: Optional[str] = None,
        write_atomwise: bool = False,
    ) -> None:
        self.key = key
        self.dim = dim
        self.is_atomwise = is_atomwise
        self.reduction = reduction
        self.atomwise_key = atomwise_key
        self.write_atomwise = write_atomwise


def _register_legacy_outputspec() -> None:
    import curator.layer._atomwise_nn as atomwise

    if not hasattr(atomwise, "OutputSpec"):
        register_class_alias(atomwise.__name__, "OutputSpec", OutputSpec)


register_class_alias("curator.model.painn", "PainnModel", Painn)
register_class_alias("curator.model.nequip", "NequipModel", Nequip)
