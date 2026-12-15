import copy
import inspect
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple, Type, Union

import torch
from torch import nn

from curator.data import properties

if TYPE_CHECKING:
    from pytorch_lightning import LightningDataModule


@dataclass
class ParameterGroup:
    name: str
    params: List[nn.Parameter]
    defaults: Optional[Dict[str, Any]] = None


def collect_unique_parameters(
    items: Iterable[Any],
    *,
    seen: Optional[set[int]] = None,
    require_grad: Optional[bool] = None,
) -> List[nn.Parameter]:
    if seen is None:
        seen = set()
    collected: List[nn.Parameter] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, nn.Parameter):
            iterator = (item,)
        elif isinstance(item, nn.Module):
            iterator = item.parameters()
        else:
            iterator = item
        for param in iterator:
            if not isinstance(param, nn.Parameter):
                continue
            if require_grad is not None and bool(param.requires_grad) != bool(require_grad):
                continue
            param_id = id(param)
            if param_id in seen:
                continue
            seen.add(param_id)
            collected.append(param)
    return collected

class Representation(nn.Module):
    """
    Shared mixin/base to standardize handling of head configs and readout instantiation
    across representations (MACE/Nequip/PAINN).
    """

    def __init__(self, heads: Optional[list] = None) -> None:
        super().__init__()
        self.heads = heads or []

    def _instantiate_readout(
        self,
        readout: Union[nn.Module, Type[nn.Module], Callable],
        heads: Optional[list] = None,
        **kwargs,
    ) -> nn.Module:
        """Instantiate readout, passing heads when supported."""
        if isinstance(readout, nn.Module):
            return readout

        call = readout
        if isinstance(readout, partial):
            call = readout.func

        sig = inspect.signature(call)
        accepts_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )

        def maybe(name, value):
            if value is None:
                return {}
            if name == "heads" and len(value) == 0:
                return {}
            return {name: value} if accepts_kwargs or name in sig.parameters else {}

        if accepts_kwargs:
            init_kwargs = {key: value for key, value in kwargs.items() if value is not None}
        else:
            init_kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in sig.parameters and value is not None
            }
        init_kwargs.update(maybe("heads", heads))

        return readout(**init_kwargs)  # type: ignore[arg-type]

    @staticmethod
    def _normalize_readout_factory(
        readout: Union[nn.Module, Type[nn.Module], Callable, Dict[str, Any]],
        *,
        base_cls: Type[nn.Module],
    ) -> Union[nn.Module, Type[nn.Module], Callable]:
        if hasattr(readout, "get") and not isinstance(readout, nn.Module) and not callable(readout):
            readout_kwargs = dict(readout)
            if "_target_" in readout_kwargs:
                return readout
            return partial(base_cls, **readout_kwargs)
        return readout

    @staticmethod
    def _apply_cutoff_mask(
        data: properties.Type, cutoff: float
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compact ragged inputs only. Padded models mask messages at fixed capacity."""
        if (
            "edge_mask" in data
            or properties.edge_idx not in data
            or properties.edge_diff not in data
            or properties.edge_dist not in data
        ):
            return None
        edge_idx = data[properties.edge_idx]
        edge_diff = data[properties.edge_diff]
        edge_dist = data[properties.edge_dist]
        mask = edge_dist < cutoff
        data[properties.edge_idx] = edge_idx[mask]
        data[properties.edge_diff] = edge_diff[mask]
        data[properties.edge_dist] = edge_dist[mask]
        return (edge_idx, edge_diff, edge_dist)

    @staticmethod
    def _mask_edge_embeddings(data: properties.Type, cutoff: float) -> None:
        """Keep tensor products and density normalization blind to inactive edges."""
        if "edge_mask" in data:
            active = (data["edge_mask"] & (data[properties.edge_dist] < cutoff))[:, None]
            # Radial inputs also drive MACE's density terms. Mask the spherical
            # harmonics independently so radial biases cannot send messages.
            for key in (properties.edge_dist_embedding, properties.edge_diff_embedding):
                data[key] = torch.where(active, data[key], 0.0)

    @staticmethod
    def _restore_cutoff_mask(
        data: properties.Type,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Restore edges previously masked by _apply_cutoff_mask."""
        if cache is None:
            return
        edge_idx, edge_diff, edge_dist = cache
        data[properties.edge_idx] = edge_idx
        data[properties.edge_diff] = edge_diff
        data[properties.edge_dist] = edge_dist

    def module_groups(self) -> "OrderedDict[str, List[nn.Module]]":
        return OrderedDict()

    def parameter_groups(self) -> List[ParameterGroup]:
        seen: set[int] = set()
        groups: List[ParameterGroup] = []
        for name, modules in self.module_groups().items():
            params = collect_unique_parameters(modules, seen=seen)
            if params:
                groups.append(ParameterGroup(name=str(name), params=params))
        return groups

    def export_init_kwargs(self) -> Dict[str, Any]:
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement export_init_kwargs() for wrapper rebuilds."
        )

    @torch.jit.unused
    def direct_force_feature_spec(self):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not expose equivariant features "
            "for direct-force prediction."
        )


class NeuralNetworkPotential(nn.Module):
    """Base class for neural network potentials."""

    _training_only_outputs: List[str]

    def __init__(
        self,
        representation: nn.Module,
        input_modules: Optional[List[nn.Module]] = None,
        output_modules: Optional[List[nn.Module]] = None,
        model_outputs: Optional[List[str]] = None,
        heads: Optional[list] = None,
    ) -> None:
        super().__init__()

        self.representation = representation
        self.model_outputs = model_outputs or []
        self.input_modules = CallbackModuleList(input_modules, on_register_callback=None)
        self.output_modules = CallbackModuleList(output_modules, on_register_callback=self.register_callbacks)
        self.heads = heads
        self._initialized: bool = False
        self.energy_derivative_scaling_version = 1
        self.collect_outputs()
        self.register_callbacks()

    @torch.jit.unused
    def configure_force_outputs(self) -> None:
        """Bind and validate the single atomic-force output strategy."""
        from curator.layer._force_output import DirectForceOutput, ForceOutput

        # In-place output reordering can briefly register the same module twice.
        force_outputs = list(dict.fromkeys(
            module for module in self.output_modules
            if isinstance(module, ForceOutput) and module.produces_forces
        ))
        if len(force_outputs) > 1:
            names = ", ".join(type(module).__name__ for module in force_outputs)
            raise ValueError(
                "A NeuralNetworkPotential may contain only one force-producing "
                f"output, but received: {names}."
            )

        if not force_outputs:
            return

        force_output = force_outputs[0]
        if isinstance(force_output, DirectForceOutput) and not force_output.is_bound:
            feature_spec = getattr(self.representation, "direct_force_feature_spec", None)
            if not callable(feature_spec):
                raise TypeError("A direct-force representation must define direct_force_feature_spec().")
            force_output.bind(feature_spec())
            parameter = next(self.representation.parameters(), None)
            if parameter is not None:
                force_output.to(parameter)
            force_output.train(self.training)

    def forward(self, data: properties.Type) -> properties.Type:
        data = data.copy()
        for module in self.input_modules:
            data = module(data)
        data = self.representation(data)

        for module in self.output_modules:
            data = module(data)

        return self.extract_outputs(data)

    @torch.jit.unused
    def forward_with_lammps(
        self,
        data: properties.Type,
        force_domain: Optional[int] = None,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        from curator.graph.torch import parallelize_model, requires_reverse_edges

        data = data.copy()
        if force_domain is not None:
            dom = torch.tensor([force_domain], dtype=torch.long, device=data[properties.n_atoms].device)
            data[properties.domain] = dom
        # The pair list is always [owned center, neighbor]. Some backbones
        # receive at column 1 instead. Reorient the whole edge, including its
        # displacement, while retaining the original force differentiation
        # variable and the original LAMMPS slot order.
        descriptor = getattr(self.representation, "requires_neighbor_species", False)
        parallel = lammps_data is not None and not descriptor
        reverse = parallel and requires_reverse_edges(self.representation)
        if parallel:
            # An external backbone may compute its own distances. Establish the
            # derivative anchor before its first message, even on an empty rank.
            dr = data[properties.edge_diff].requires_grad_()
        if reverse:
            edges = data[properties.edge_idx]
            data[properties.edge_idx], data[properties.edge_diff] = edges.flip(1), -dr
        for m in self.input_modules:
            data = m(data)

        if descriptor:
            # Local descriptors consume ghost species directly, with no
            # inter-layer communication.
            data = self.representation(data, n_local=n_local, n_ghost=n_ghost)
        elif lammps_data is None:
            data = self.representation(data)
        else:
            with parallelize_model(self.representation, lammps_data, n_local, n_ghost,
                                   anchor=data[properties.edge_diff]) as graph:
                data = self.representation(data)
                if properties.energy in data:
                    data[properties.energy] = graph.connect(data[properties.energy])
            if reverse:
                data[properties.edge_idx], data[properties.edge_diff] = edges, dr

        for m in self.output_modules:
            data = m(data)

        return self.extract_outputs(data)

    def initialize_modules(self, datamodule: "LightningDataModule") -> None:
        for module in self.modules():
            if hasattr(module, "setup_from_datamodule"):
                module.setup_from_datamodule(datamodule)
            elif hasattr(module, "datamodule"):
                module.datamodule(datamodule)
        # Multi-domain initialization can create new rescale layers.
        self.bind_energy_derivatives()
        self._initialized = True

    def collect_outputs(self) -> None:
        model_outputs = set()
        for module in self.modules():
            if hasattr(module, "model_outputs") and module.model_outputs is not None:
                model_outputs.update(module.model_outputs)
        self.model_outputs = list(set(self.model_outputs + list(model_outputs)))
        self.bind_energy_derivatives()

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_training_only_outputs" not in state:
            self._training_only_outputs = []
        # Only migrate old pickles. During deepcopy of an output module the
        # parent can be restored before its children via a bound callback.
        if "energy_derivative_scaling_version" not in state:
            self.set_energy_derivative_scaling(1)
            if any(getattr(m, "energy_derivatives", None) for m in self.output_modules.modules()):
                warnings.warn(
                    "Loaded an unversioned potential. Energy derivatives now share the energy "
                    "scale. Revalidate predictions before deployment. For historical main "
                    "outputs, call model.set_energy_derivative_scaling(0).",
                    UserWarning,
                    stacklevel=2,
                )

    def set_energy_derivative_scaling(self, version: int) -> None:
        """Select consistent units (1) or reproduce main@c589fa0 inference (0)."""
        if version not in (0, 1):
            raise ValueError(f"Unsupported energy derivative scaling version {version}")
        self.energy_derivative_scaling_version = version
        self.bind_energy_derivatives()

    def bind_energy_derivatives(self) -> None:
        """Associate each derivative with the head it actually differentiates."""
        from curator.layer import EnergyHessianOutput, ForceOutput, GlobalRescaleShift, GradientOutput

        self.configure_force_outputs()
        self._training_only_outputs = [
            key for module in self.output_modules if getattr(module, "only_train", False)
            for key in getattr(module, "model_outputs", [])
        ]
        producers = {}
        force_derivatives = {}
        direct_index = None
        needs_positions = False
        for index, output in enumerate(self.output_modules):
            if isinstance(output, GradientOutput):
                output.requires_higher_order = False
                keys = set(output.model_outputs) & {
                    properties.forces, properties.stress, properties.virial, properties.edge_forces,
                }
                if output.compute_edge_forces_only:
                    keys.discard(properties.forces)
                if properties.stress in keys:
                    keys.add(properties.virial)
            elif isinstance(output, ForceOutput) and output.produces_forces:
                direct_index = index
                continue
            elif getattr(output, "is_energy_gradient_auxiliary", False):
                needs_positions = True
                keys = {output.output_key}
            elif isinstance(output, EnergyHessianOutput):
                needs_positions = True
                keys = set(output.model_outputs) & {
                    properties.energy_hessian, properties.energy_hessian_sampled,
                    properties.energy_hessian_projected,
                }
                if direct_index is not None:
                    # The negative Jacobian of a direct force is independent
                    # of the energy head, even when training both together.
                    force_derivatives.update(dict.fromkeys(keys, index))
                    continue
                if properties.forces not in producers:
                    continue
                if not getattr(output, "only_train", False):
                    self.output_modules[producers[properties.forces]].requires_higher_order = True
            else:
                continue
            producers.update(dict.fromkeys(keys, index))

        # This declaration is independent of whether derivatives are rescaled.
        if hasattr(self.representation, "compute_edge_derivatives"):
            self.representation.compute_edge_derivatives = bool(producers)
        for module in self.input_modules:
            if getattr(module, "infer_derivatives", False):
                module.compute_forces = bool(producers) or needs_positions
                if needs_positions:
                    module.compute_distance_from_R = True

        if self.energy_derivative_scaling_version == 0:
            producers.clear()

        for index, output in enumerate(self.output_modules):
            for module in output.modules():
                if isinstance(module, GlobalRescaleShift):
                    module.energy_derivatives = sorted(producers)
                    module._derivatives_before_scale = sorted(
                        key for key, position in producers.items() if position < index
                    )
                    if direct_index is not None and index < direct_index:
                        if any(sc.key == properties.forces for sc in module.scales):
                            raise ValueError("An independent force scale must follow DirectForceOutput.")
                    module.force_derivatives = sorted(force_derivatives)
                    module._force_derivatives_before_scale = sorted(
                        key for key, position in force_derivatives.items() if position < index
                    )

    def extract_outputs(self, data: properties.Type) -> properties.Type:
        if "all" in self.model_outputs:
            return data
        if not self.training and self._training_only_outputs:
            # Never expose placeholder derivatives or a copy of a batch label as a prediction.
            result = torch.jit.annotate(properties.Type, {})
            for key in self.model_outputs:
                if key not in self._training_only_outputs:
                    result[key] = data[key]
            return result
        return {key: data[key] for key in self.model_outputs}

    def register_callbacks(self, target_module: Union[nn.Module, List[nn.Module], None] = None) -> None:
        def register_module(module):
            if hasattr(module, "update_callback"):
                module.update_callback = self.collect_outputs
            if hasattr(module, "repr_callback"):
                module.register_repr_callback(self)
            if hasattr(module, "model_outputs") and module.model_outputs is not None:
                for model_output in module.model_outputs:
                    if model_output not in self.model_outputs:
                        self.model_outputs.append(model_output)

        if target_module is None:
            for module in self.output_modules:
                register_module(module)
        elif isinstance(target_module, list):
            for module in target_module:
                register_module(module)
        else:
            register_module(target_module)
        if target_module is not None:
            self.bind_energy_derivatives()

    def clone_with_representation(self, representation: nn.Module) -> "NeuralNetworkPotential":
        from curator.layer._force_output import DirectForceOutput

        # Bound callbacks point to the parent. Avoid recursively copying the
        # source representation, since the constructor re-registers callbacks.
        output_modules = copy.deepcopy(list(self.output_modules), {id(self): self})
        direct_head_states = {}
        for index, module in enumerate(output_modules):
            if isinstance(module, DirectForceOutput):
                direct_head_states[index] = module.head.state_dict()
                module.reset_binding()
        cloned = self.__class__(
            representation=representation,
            input_modules=copy.deepcopy(list(self.input_modules)),
            output_modules=output_modules,
            model_outputs=list(self.model_outputs),
            heads=getattr(self, "heads", None),
        )
        for index, state in direct_head_states.items():
            module = cloned.output_modules[index]
            current = module.head.state_dict()
            compatible = {
                key: value
                for key, value in state.items()
                if key in current and current[key].shape == value.shape
            }
            module.head.load_state_dict(compatible, strict=False)
        cloned.set_energy_derivative_scaling(self.energy_derivative_scaling_version)
        cloned._initialized = self._initialized
        cloned.train(self.training)
        return cloned

    def module_groups(self) -> "OrderedDict[str, List[nn.Module]]":
        groups: "OrderedDict[str, List[nn.Module]]" = OrderedDict()

        if len(self.input_modules) > 0:
            groups["input_modules"] = [self.input_modules]

        rep_groups_fn = getattr(self.representation, "module_groups", None)
        rep_groups = rep_groups_fn() if callable(rep_groups_fn) else None
        if rep_groups:
            for name, modules in rep_groups.items():
                groups[str(name)] = list(modules)
        else:
            groups["representation"] = [self.representation]

        if len(self.output_modules) > 0:
            groups["output_modules"] = [self.output_modules]
        return groups

    def parameter_groups(self) -> List[ParameterGroup]:
        groups: List[ParameterGroup] = []
        seen: set[int] = set()

        def append_group(name: str, items: Iterable[Any], defaults: Optional[Dict[str, Any]] = None) -> None:
            params = collect_unique_parameters(items, seen=seen)
            if params:
                group_defaults = dict(defaults) if defaults is not None else None
                groups.append(ParameterGroup(name=str(name), params=params, defaults=group_defaults))

        if len(self.input_modules) > 0:
            append_group("input_modules", [self.input_modules])

        rep_groups_fn = getattr(self.representation, "parameter_groups", None)
        rep_groups = rep_groups_fn() if callable(rep_groups_fn) else None
        if rep_groups:
            for group in rep_groups:
                append_group(group.name, group.params, group.defaults)
        else:
            rep_module_groups_fn = getattr(self.representation, "module_groups", None)
            rep_module_groups = rep_module_groups_fn() if callable(rep_module_groups_fn) else None
            if rep_module_groups:
                for name, modules in rep_module_groups.items():
                    append_group(name, modules)
            else:
                append_group("representation", [self.representation])

        if len(self.output_modules) > 0:
            append_group("output_modules", [self.output_modules])

        append_group("misc", [self])
        return groups


class CallbackModuleList(nn.ModuleList):
    def __init__(self, modules=None, on_register_callback=None):
        super().__init__()
        self.on_register_callback = on_register_callback
        if modules:
            super().extend(modules)

    def append(self, module):
        super().append(module)
        if self.on_register_callback is not None:
            self.on_register_callback(module)

    def extend(self, modules):
        module_list = list(modules)
        super().extend(module_list)
        if self.on_register_callback is not None:
            self.on_register_callback(module_list)

    def insert(self, index, module):
        super().insert(index, module)
        if self.on_register_callback is not None:
            self.on_register_callback(module)

    def __delitem__(self, idx):
        super().__delitem__(idx)
        if self.on_register_callback is not None:
            self.on_register_callback([])

    def __setitem__(self, idx, module):
        super().__setitem__(idx, module)
        if self.on_register_callback is not None:
            self.on_register_callback(module)


def __getattr__(name: str):
    if name == "LitNNP":
        from curator.model.lit_module import LitNNP

        return LitNNP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
