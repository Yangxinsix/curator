"""Run from the repository root after the CPU quick-start exports."""
from pathlib import Path

import torch
from ase.io import read

from curator.data import properties as p
from curator.data._data_reader import AseDataReader


def main():
    atoms = read("example/LiFePO4.traj", index=0)
    reader = AseDataReader(cutoff=5.0, default_dtype=torch.float64)
    scripted = torch.jit.load("compiled_model.pt", map_location="cpu").double().eval()

    def inputs():
        data = reader(atoms)
        for key in (p.energy, p.forces, p.stress, p.virial):
            data.pop(key, None)
        return data

    # Check an actual nonzero component independently of either predictor's
    # backward pass. Rebuild the periodic graph after each displacement.
    reference = scripted(inputs())
    forces = reference[p.forces].detach()
    i, j = divmod(int(forces.abs().argmax()), 3)
    step = 1e-6
    position = atoms.positions[i, j]
    atoms.positions[i, j] = position + step
    plus = scripted(inputs())[p.energy].item()
    atoms.positions[i, j] = position - step
    minus = scripted(inputs())[p.energy].item()
    atoms.positions[i, j] = position
    numerical = (minus - plus) / (2 * step)
    print(f"TorchScript F[{i},{j}] = {forces[i, j].item():.10g}, finite difference = {numerical:.10g}")
    assert forces[i, j].abs().item() > 1e-4
    torch.testing.assert_close(forces[i, j].item(), numerical, rtol=1e-5, atol=1e-6)

    # The ML-IAP Python object consumes edge vectors and returns per-atom
    # energies and dE/d(Rj-Ri). Reconstruct the public outputs without LAMMPS.
    mliap = torch.load(Path("mliap_model.pt"), weights_only=False, map_location="cpu")
    data = inputs()
    result = mliap.model.double().eval()(data)
    edges = result[p.edge_forces]
    source, target = data[p.edge_idx].unbind(1)
    net = torch.zeros_like(forces)
    net.index_add_(0, source, edges)
    net.index_add_(0, target, -edges)
    torch.testing.assert_close(net, forces, rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(result[p.atomic_energy].sum(), reference[p.energy].sum())


if __name__ == "__main__":
    main()
