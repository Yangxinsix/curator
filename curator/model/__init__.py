"""Public Torch model entry points for Hydra and saved configurations."""

from .._torch_compat import ensure_torch_safe_globals
from curator.data._uncertainty import UncertaintyModule, collect_uncertainty_outputs

ensure_torch_safe_globals()

# Native representations
from .painn import Painn
from .mtp import MTP
from .nep import NEP
from .nequip import Nequip
from .mace import MACE

# Potentials and training
from .base import NeuralNetworkPotential, LitNNP
from .ensemble import EnsembleModel

# Domain selection and data alignment
from .multi_domain import (
    align_model_domains,
    align_model_domains_from_datamodule,
    convert_multi_to_selected_domains,
    convert_multi_to_single_domain,
    convert_single_to_multi_domain,
)

# External models and conversion
from .conversion import build_mace_from_curator, create_model_from_mace
from .external import (
    AllegroRepresentation,
    ESENRepresentation,
)
from .adapter import (
    AllegroAdapter,
    ESENAdapter,
    ExternalModelSpec,
    MatGLAdapter,
    is_external_model_spec,
    load_external_model,
    parse_external_model_spec,
    register_adapter_loader,
)

# Register historical class names after loading their implementations.
from . import compat
