"""Select a live neighbor backend without loading a training framework."""


def use_cuda_neighbors(backend, *, cuda_device, native_graph=True):
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("neighbor_backend must be 'cpu', 'cuda', or 'auto'")
    if backend == "cuda":
        if not cuda_device or not native_graph:
            raise ValueError("CUDA neighbors require a CUDA model and the default graph builder")
        # An explicit request must surface the original toolchain/build error.
        return True
    if backend == "cpu" or not native_graph or not cuda_device:
        return False

    from curator.native import _cuda_build

    return _cuda_build.available()


def torch_graphs(model, device, cutoff, backend, *, compute, transforms, return_cell_displacements=False):
    """Let a custom transform or model-owned graph builder retain its policy."""
    import torch
    from curator.data import BatchNeighborList, NeighborListTransform
    from curator.data.torch_neighbors import TorchNeighborGraphs
    from curator.layer import PairwiseDistance
    from curator.model import EnsembleModel, NeuralNetworkPotential

    def owns_search(member):
        if not isinstance(member, NeuralNetworkPotential) or not len(member.input_modules):
            return False
        first = member.input_modules[0]
        return (isinstance(first, PairwiseDistance) and first.batch_nl is not None
                and not getattr(first, "_default_neighbor_list", False))

    builders = (NeighborListTransform, BatchNeighborList, TorchNeighborGraphs)
    members = model.models if isinstance(model, EnsembleModel) else (model,)
    native_graph = (compute and not any(isinstance(t, builders) for t in transforms)
                    and not all(owns_search(member) for member in members))
    on_device = use_cuda_neighbors(backend, cuda_device=device.type == "cuda" and torch.version.hip is None,
                                   native_graph=native_graph)
    if not native_graph:
        return None, False
    return TorchNeighborGraphs(cutoff, return_cell_displacements=return_cell_displacements), on_device


def torch_inputs(data, device, graphs, on_device):
    """Build once on the selected device, keeping small host metadata for CUDA."""
    import torch

    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}
    if graphs is not None:
        inputs = graphs(inputs, cpu=not on_device, host=data)
    return inputs
