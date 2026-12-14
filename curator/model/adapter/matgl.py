from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_numbers
from torch import nn

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift
from curator.layer.wrappers.config import WrapperConfig
from curator.model.base import NeuralNetworkPotential, ParameterGroup, collect_unique_parameters
from curator.model.utils import (
    batch_to_atoms,
    bind_target_layer_aliases,
    infer_cell_offsets,
    resolve_target_layer,
    split_batch_structures,
)

from .ase import ASECalculatorAdapter
from .utils import (
    ExternalModelSpec,
    build_representation,
    format_external_model_spec,
    parse_bool,
    register_adapter_loader,
)


_READOUT_NAMES = (
    "final_layer", "readout", "readout_layer", "output_layer", "output_layers", "energy_readout", "energy_head",
)

_MATGL_MODEL_ALIASES = {
    "M3GNet": "M3GNet-PES-MatPES-PBE-2025.2",
    "M3GNet-MatPES-PBE": "M3GNet-PES-MatPES-PBE-2025.2",
    "M3GNet-MatPES-r2SCAN": "M3GNet-PES-MatPES-r2SCAN-2025.2",
    "CHGNet": "CHGNet-PES-MatPES-PBE-2025.2.10",
    "CHGNet-MatPES-PBE": "CHGNet-PES-MatPES-PBE-2025.2.10",
    "CHGNet-MatPES-r2SCAN": "CHGNet-PES-MatPES-r2SCAN-2025.2.10",
    "TensorNet": "TensorNet-PES-MatPES-r2SCAN-2025.2",
    "TensorNet-MatPES-PBE": "TensorNet-PES-MatPES-PBE-2025.2",
    "TensorNet-MatPES-r2SCAN": "TensorNet-PES-MatPES-r2SCAN-2025.2",
    "QET": "QET-PES-MatPES-PBE-2025.2",
}


def _matgl_resource(resource: str) -> str:
    if resource in _MATGL_MODEL_ALIASES and not Path(resource).exists():
        return _MATGL_MODEL_ALIASES[resource]
    return resource


class _MatGLAtoms2GraphFallback:
    """Fallback converter avoiding optional MatGL neighbor-list dependencies."""

    def __init__(self, element_types: tuple[str, ...], cutoff: float, backend: str) -> None:
        self.element_types = tuple(element_types)
        self.cutoff = float(cutoff)
        self.backend = backend.upper()

        if self.backend == "DGL":
            from matgl.graph._converters_dgl import GraphConverter
        else:
            try:
                from matgl.graph._converters_pyg import GraphConverter
            except ModuleNotFoundError:
                from matgl.graph._converters import GraphConverter

        class _Converter(GraphConverter):
            def get_graph(self, structure):
                raise NotImplementedError

        self._converter = _Converter()

    def get_graph(self, atoms: Atoms):
        try:
            from matscipy.neighbours import neighbour_list
        except Exception as exc:
            raise ModuleNotFoundError(
                "matscipy is required for MatGL fallback neighbor list."
            ) from exc

        periodic = bool(atoms.pbc.all())
        work_atoms = atoms
        if not periodic:
            work_atoms = atoms.copy()
            pos = np.asarray(work_atoms.get_positions())
            if pos.size == 0:
                lengths = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            else:
                mins = pos.min(axis=0)
                maxs = pos.max(axis=0)
                span = np.maximum(maxs - mins, 1.0)
                pad = max(2.0 * self.cutoff, 1.0)
                lengths = np.maximum(span + 2.0 * pad, 1.0)
                center = 0.5 * (mins + maxs)
                shift = 0.5 * lengths - center
                work_atoms.positions = pos + shift
            work_atoms.set_cell(np.diag(lengths))
            work_atoms.set_pbc((False, False, False))

        src_id, dst_id, images, _ = neighbour_list("ijSD", work_atoms, self.cutoff)
        if periodic:
            frac_or_cart_coords = np.asarray(atoms.get_scaled_positions(False), dtype=np.float32)
            lattice_for_graph = [np.array(atoms.cell.array, dtype=np.float32)]
            images = np.asarray(images, dtype=np.int64)
        else:
            frac_or_cart_coords = np.asarray(atoms.get_positions(), dtype=np.float32)
            lattice_for_graph = np.expand_dims(np.identity(3, dtype=np.float32), axis=0)
            images = np.zeros((len(src_id), 3), dtype=np.int64)

        return self._converter.get_graph_from_processed_structure(
            atoms,
            src_id,
            dst_id,
            images,
            lattice_for_graph,
            self.element_types,
            frac_or_cart_coords,
            is_atoms=True,
        )


def _configure_potential(
    model: nn.Module, *, use_potential: bool, calc_forces: bool, calc_stresses: bool, calc_hessian: bool,
) -> tuple[nn.Module | None, list[str]]:
    from matgl.apps.pes import Potential

    outputs = [properties.energy]
    if isinstance(model, Potential):
        potential = model
        potential.calc_forces = calc_forces
        potential.calc_stresses = calc_stresses
        potential.calc_hessian = calc_hessian
    elif use_potential:
        potential = Potential(
            model=model, calc_forces=calc_forces, calc_stresses=calc_stresses, calc_hessian=calc_hessian,
        )
    else:
        return None, outputs

    if calc_forces:
        outputs.append(properties.forces)
    if calc_stresses:
        outputs.append(properties.stress)
    if calc_hessian:
        outputs.append(properties.energy_hessian)
    return potential, outputs


class MatGLAdapter(nn.Module):
    """Adapter that lets MatGL models run on CURATOR atoms batches."""

    def __init__(
        self,
        model: nn.Module,
        backend: str = "PYG",
        target_layer: str = "final_layer",
        use_potential: bool = True,
        calc_forces: bool = True,
        calc_stresses: bool = False,
        calc_hessian: bool = False,
    ) -> None:
        super().__init__()
        self.backend = backend.upper()
        self.target_layer = target_layer
        self.model = model

        self.potential, self.model_outputs = _configure_potential(
            model, use_potential=use_potential, calc_forces=calc_forces,
            calc_stresses=calc_stresses, calc_hessian=calc_hessian,
        )
        self.core_model = self.potential.model if self.potential is not None else model

        element_types = getattr(self.core_model, "element_types", None)
        cutoff = getattr(self.core_model, "cutoff", None)
        if element_types is None or cutoff is None:
            raise ValueError("MatGL model must define 'element_types' and 'cutoff'.")
        if self.backend not in {"DGL", "PYG"}:
            raise ValueError(f"Unsupported MatGL backend: {self.backend}")
        self.species = tuple(element_types)
        self.graph_converter = self._build_graph_converter(self.species, float(cutoff))
        self.cutoff = float(cutoff)
        self.representation = build_representation(float(cutoff))
        type_map = torch.full((119,), -1, dtype=torch.long)
        for index, symbol in enumerate(element_types):
            type_map[atomic_numbers[symbol]] = index
        self.register_buffer("_type_map", type_map, persistent=False)
        target_module = resolve_target_layer(
            self.core_model,
            target_layer,
            _READOUT_NAMES,
        )
        bind_target_layer_aliases(self, target_layer, target_module)

    def _readouts(self) -> list[nn.Module]:
        modules = [self.readout, *(getattr(self.core_model, name, None) for name in _READOUT_NAMES)]
        return list(dict.fromkeys(module for module in modules if isinstance(module, nn.Module)))

    def parameter_groups(self) -> list[ParameterGroup]:
        seen: set[int] = set()
        readout = collect_unique_parameters(self._readouts(), seen=seen)
        backbone = collect_unique_parameters([self], seen=seen)
        return [
            ParameterGroup(name=name, params=params)
            for name, params in (("backbone", backbone), ("readout", readout))
            if params
        ]

    def clone_with_wrappers(self, model: NeuralNetworkPotential, cfg: WrapperConfig) -> NeuralNetworkPotential:
        """Keep the pretrained graph and its readout aliases tied together."""
        from ._linear_lora import configure_linear_lora

        if cfg.backend != "e3nn":
            raise ValueError("Use the default wrapper.backend and select the MatGL graph backend in the model spec.")
        clone = deepcopy(model)
        rep = clone.representation
        configure_linear_lora(clone, rep, rep._readouts(), cfg)
        return clone

    def _build_graph_converter(self, element_types: tuple[str, ...], cutoff: float):
        try:
            if self.backend == "DGL":
                from matgl.ext._ase_dgl import Atoms2Graph
            else:
                try:
                    from matgl.ext.ase import Atoms2Graph
                except ImportError:
                    try:
                        from matgl.ext._ase_pyg import Atoms2Graph
                    except ModuleNotFoundError:
                        from matgl.ext._ase import Atoms2Graph
            return Atoms2Graph(element_types, cutoff)
        except Exception:
            return _MatGLAtoms2GraphFallback(element_types, cutoff, self.backend)

    @staticmethod
    def _normalize_lattice(lat: torch.Tensor) -> torch.Tensor:
        lat_t = torch.as_tensor(lat).detach().cpu()
        if lat_t.dim() == 3 and lat_t.shape[0] == 1:
            return lat_t[0]
        if lat_t.dim() == 2:
            return lat_t
        if lat_t.dim() == 1 and lat_t.numel() == 9:
            return lat_t.view(3, 3)
        raise ValueError(f"Unsupported lattice shape from MatGL converter: {tuple(lat_t.shape)}")

    def _batch_graphs(self, atoms_list: list[Atoms]):
        graphs = []
        lattices = []
        state_attrs = []
        for atoms in atoms_list:
            g, lat, state_attr = self.graph_converter.get_graph(atoms)
            graphs.append(g)
            lattices.append(self._normalize_lattice(lat))
            state_attrs.append(np.asarray(state_attr, dtype=np.float32))
        if self.backend == "DGL":
            import dgl

            graph_batch = dgl.batch(graphs)
        else:
            from torch_geometric.data import Batch

            graph_batch = Batch.from_data_list(graphs)
        lat_batch = torch.stack(lattices, dim=0)
        state_attr_batch = torch.tensor(np.vstack(state_attrs), dtype=lat_batch.dtype)
        return graph_batch, lat_batch, state_attr_batch

    def _batch_curator_graphs(self, data: properties.Type):
        """Keep coordinates and their gradients on the native tensor path."""
        from torch_geometric.data import Batch, Data

        graphs, lattices = [], []
        for struct in split_batch_structures(data):
            positions = struct.positions
            lattice = struct.cell
            if lattice is None or not bool(struct.pbc.any()):
                lattice = torch.eye(3, dtype=positions.dtype, device=positions.device)
            node_type = self._type_map[struct.numbers]
            if bool((node_type < 0).any()):
                raise ValueError("Input contains an element unsupported by the MatGL model.")
            offsets = infer_cell_offsets(
                struct.edge_index, positions, struct.cell,
                edge_diff=struct.edge_diff,
                # Neighbor transforms may report image shifts for wrapped
                # positions; edge differences also retain the wrap correction.
                cell_displacements=(
                    struct.cell_displacements if struct.edge_diff is None else None
                ),
            ).detach()
            graphs.append(Data(
                num_nodes=struct.num_atoms,
                edge_index=struct.edge_index.T.contiguous(),
                node_type=node_type,
                frac_coords=torch.linalg.solve(lattice.T, positions.T).T,
                pbc_offset=offsets,
            ))
            lattices.append(lattice)
        lat_batch = torch.stack(lattices)
        return Batch.from_data_list(graphs), lat_batch, lat_batch.new_zeros((len(graphs), 2))

    def forward(self, data: properties.Type) -> properties.Type:
        if self.backend == "PYG" and properties.edge_idx in data:
            graph_batch, lat_batch, state_attr_batch = self._batch_curator_graphs(data)
        else:
            graph_batch, lat_batch, state_attr_batch = self._batch_graphs(batch_to_atoms(data))
        parameter = next(self.parameters())
        graph_batch = graph_batch.to(parameter.device)
        if self.backend == "PYG":
            graph_batch = graph_batch.apply(
                lambda value: value.to(dtype=parameter.dtype) if value.is_floating_point() else value
            )
        lat_batch = lat_batch.to(parameter)
        state_attr_batch = state_attr_batch.to(parameter)
        if self.potential is not None:
            output = self.potential(g=graph_batch, lat=lat_batch, state_attr=state_attr_batch)
            data[properties.energy] = output[0].reshape(-1)
            if properties.forces in self.model_outputs:
                data[properties.forces] = output[1]
            if properties.stress in self.model_outputs:
                # MatGL reports GPa; Curator uses eV / Angstrom^3.
                data[properties.stress] = output[2].reshape(-1, 9)[:, [0, 4, 8, 5, 2, 1]] / 160.21766208
            if properties.energy_hessian in self.model_outputs:
                size = data[properties.positions].shape[0]
                data[properties.energy_hessian] = output[3].reshape(size, 3, size, 3)
        else:
            data[properties.energy] = self.core_model(g=graph_batch, state_attr=state_attr_batch).reshape(-1)
        return data


def _load_matgl(spec: ExternalModelSpec, device: Optional[torch.device]) -> nn.Module:
    import matgl

    backend = spec.params.get("backend", "PYG").upper()
    target_layer = spec.params.get("target_layer", "final_layer")
    use_potential = parse_bool(spec.params.get("use_potential"), True)
    calc_forces = parse_bool(spec.params.get("calc_forces"), True)
    as_calculator = parse_bool(spec.params.get("as_calculator"), False)
    calc_stresses = parse_bool(spec.params.get("calc_stresses"), as_calculator)
    calc_hessian = parse_bool(spec.params.get("calc_hessian"), False)

    if backend not in {"PYG", "DGL"}:
        raise ValueError(f"Unsupported MatGL backend: {backend}")
    major = str(getattr(matgl, "__version__", "")).partition(".")[0]
    if (major.isdigit() and int(major) >= 4) or not hasattr(matgl, "set_backend"):
        if backend == "DGL":
            raise ValueError("The installed MatGL version only supports the PyG backend.")
    else:
        matgl.set_backend(backend)
    if as_calculator and calc_hessian:
        raise ValueError("MatGL Hessian output requires as_calculator=false.")
    model = matgl.load_model(_matgl_resource(spec.resource))
    if as_calculator:
        from matgl.ext.ase import PESCalculator

        potential, outputs = _configure_potential(
            model, use_potential=use_potential, calc_forces=calc_forces,
            calc_stresses=calc_stresses, calc_hessian=False,
        )
        if potential is None:
            raise ValueError("MatGL PESCalculator requires a Potential or use_potential=true.")
        potential.to(device or torch.device("cpu")).eval()
        calculator = PESCalculator(potential=potential, stress_unit="eV/A3")
        adapter = ASECalculatorAdapter(calculator, cutoff=potential.model.cutoff, model_outputs=outputs)
        adapter.species = tuple(potential.model.element_types)
        return adapter.eval()

    adapter = MatGLAdapter(
        model=model,
        backend=backend,
        target_layer=target_layer,
        use_potential=use_potential,
        calc_forces=calc_forces,
        calc_stresses=calc_stresses,
        calc_hessian=calc_hessian,
    )
    model = NeuralNetworkPotential(
        representation=adapter,
        output_modules=[GlobalRescaleShift([HeadConfig(
            key=properties.energy, scale_by=1.0, shift_by=0.0,
        )])],
        model_outputs=adapter.model_outputs,
    )
    bind_target_layer_aliases(model, target_layer, adapter.readout)
    model._curator_external_model_spec = format_external_model_spec(spec)
    model._curator_checkpoint_save_mode = "state_dict"
    # The graph backend is independent of Curator's equivariant wrappers.
    model._wrapper_config = WrapperConfig()
    if device is not None:
        model.to(device)
    model.eval()
    return model


register_adapter_loader("matgl", _load_matgl)

__all__ = ["MatGLAdapter"]
