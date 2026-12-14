"""Public Torch layers used by Curator models and saved Hydra configurations."""

import sys as _sys

from .._torch_compat import ensure_torch_safe_globals

ensure_torch_safe_globals()

# Geometry, cutoffs and embeddings
from ._pairwise_distance import PairwiseDistance, get_pair_distance
from ._strain import Strain
from ._node_embedding import OneHotAtomEncoding
from .cutoff import CosineCutoff, PolynomialCutoff
from .radial_basis import (
    AgnesiTransform,
    BesselBasis,
    GaussianBasis,
    RadialBasisEdgeEncoding,
    SineBasis,
    SoftTransform,
    SphericalHarmonicEdgeAttrs,
)

# Atomic maps and readouts
from ._atomic_linear import AtomwiseLinear, AtomwiseNonLinear, FeatureProjection, ProjectedElementEmbedding
from ._atomwise_nn import (
    AtomwiseNN,
    Dense,
    MACEAtomwiseNN,
    MultiDomainAtomwiseNN,
    MultiDomainMACEAtomwiseNN,
)
from ._atomwise_reduce import AtomwiseReduce
from ._mace_readout_adapter import MACEReadoutAdapter
from .nonlinearities import ShiftedSoftPlus
from .activation import ScaledSiLU
from .norm import safe_norm
from .gated_equivariant import GatedEquivariantBlock
from .initialization import reset_linear
from .residual import ResidualAdd
from .variance_scale import VarianceScale

# Message passing and physical energy terms
from . import interaction, physics
from .interaction import (
    ConvNetLayer,
    EquivariantProductBasisBlock,
    InteractionLayer,
    PainnMessage,
    PainnUpdate,
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
    RealAgnosticInteractionBlock,
    RealAgnosticResidualInteractionBlock,
)
from .physics import ChargeEquilibration, EwaldSummation, PairRepulsionEnergy, ZBLBasis
from ._symmetric_contraction import Contraction, SymmetricContraction

# Derivative outputs and calibration
from ._energy_hessian import EnergyHessianOutput
from ._grad_output import EnergyGradientOutput, GradientOutput
from ._force_output import DirectForceOutput, ForceOutput, IrrepsForceHead, ScalarVectorForceHead
from ._rescale import GlobalRescaleShift, MultiDomainRescaleShift, PerSpeciesRescaleShift, PerSpeciesScale

# Feature extraction and layer utilities
from ._feature import (
    BaseKMEAggregator,
    DistanceMetrics,
    FeatureAggregator,
    FeatureCalculator,
    FeatureExtractor,
    FeatureKernel,
    FeatureSpec,
    FeatureStatistics,
    H5Feature,
    IdentityKMEAggregator,
    MeanAggregator,
    RandomFourierKMEAggregator,
    SketchingKMEAggregator,
    SumAggregator,
    feature_spec_from_object,
    normalize_kernel,
)
from .utils import (
    find_layer_by_name_recursive,
    linear_out_irreps,
    reshape_irreps,
    tp_out_irreps_with_instructions,
    tp_path_exists,
)
from .wrappers import merge_model_wrappers

# Old pickle globals import modules by path. Hydra also follows package
# attributes. Both lookups must resolve to the very same class objects.
for _name, _module in {
    "_interaction": interaction.base,
    "_convnet": interaction.convnet,
    "_mace_interaction": interaction.mace,
    "_nequip_interaction": interaction.nequip,
    "_painn_message": interaction.painn_message,
    "_painn_update": interaction.painn_update,
    "_charge_equilibration": physics.charge_equilibration,
    "_ewald": physics.ewald,
    "_pair_repulsion": physics.pair_repulsion,
}.items():
    _sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
del _name, _module


__all__ = [
    "PairwiseDistance", "get_pair_distance", "Strain", "OneHotAtomEncoding",
    "CosineCutoff", "PolynomialCutoff", "AgnesiTransform", "BesselBasis",
    "GaussianBasis", "RadialBasisEdgeEncoding", "SineBasis", "SoftTransform",
    "SphericalHarmonicEdgeAttrs", "FeatureProjection", "ProjectedElementEmbedding",
    "AtomwiseLinear", "AtomwiseNonLinear", "AtomwiseNN", "Dense", "MACEAtomwiseNN",
    "MultiDomainAtomwiseNN", "MultiDomainMACEAtomwiseNN", "AtomwiseReduce",
    "MACEReadoutAdapter", "ShiftedSoftPlus", "ScaledSiLU", "safe_norm", "GatedEquivariantBlock",
    "reset_linear", "ResidualAdd", "VarianceScale",
    "DirectForceOutput", "ForceOutput", "IrrepsForceHead", "ScalarVectorForceHead",
    "ConvNetLayer", "EquivariantProductBasisBlock", "InteractionLayer", "PainnMessage",
    "PainnUpdate", "RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock",
    "RealAgnosticInteractionBlock", "RealAgnosticResidualInteractionBlock",
    "ChargeEquilibration", "EwaldSummation", "PairRepulsionEnergy", "ZBLBasis",
    "Contraction", "SymmetricContraction",
    "EnergyGradientOutput", "EnergyHessianOutput", "GradientOutput", "GlobalRescaleShift", "MultiDomainRescaleShift",
    "PerSpeciesRescaleShift", "PerSpeciesScale",
    "BaseKMEAggregator", "DistanceMetrics", "FeatureAggregator", "FeatureCalculator",
    "FeatureExtractor", "FeatureKernel", "FeatureSpec", "FeatureStatistics", "H5Feature",
    "IdentityKMEAggregator", "MeanAggregator", "RandomFourierKMEAggregator",
    "SketchingKMEAggregator", "SumAggregator", "feature_spec_from_object", "normalize_kernel",
    "linear_out_irreps", "reshape_irreps",
    "tp_out_irreps_with_instructions", "tp_path_exists", "merge_model_wrappers",
]
