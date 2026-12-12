"""Conservative physical outputs on a fixed graph, in Curator / ASE conventions."""

import jax
import jax.numpy as jnp


def node_mask(batch):
    return batch["node_mask"] & batch["graph_mask"][batch["_image_index"]]


def volume(cell):
    return jnp.abs((cell[:, 0] * jnp.cross(cell[:, 1], cell[:, 2])).sum(axis=1))


def _deform(batch, positions, eps):
    """Voigt xx, yy, zz, yz, xz, xy, with engineering shear components."""
    xx, yy, zz, yz, xz, xy = eps.T
    strain = jnp.stack((xx, xy/2, xz/2, xy/2, yy, yz/2, xz/2, yz/2, zz), axis=1)
    deformation = jnp.eye(3, dtype=eps.dtype) + strain.reshape(-1, 3, 3)
    r = jnp.einsum("ni,nij->nj", positions, deformation[batch["_image_index"]])
    return r, batch["cell"] @ deformation


def sampled_rows(batch):
    """Map [graphs, samples, (local atom, component)] to global row indices."""
    sample = batch["energy_hessian_sample_indices"]
    if sample.ndim != 3 or sample.shape[0] != len(batch["n_atoms"]) or sample.shape[2] != 2:
        raise ValueError("energy_hessian_sample_indices must have shape [graphs, samples, 2]")
    n = batch["n_atoms"][:, None]
    atom, axis = sample[..., 0], sample[..., 1]
    valid = (atom >= 0) & (atom < n) & (axis >= 0) & (axis < 3) & batch["graph_mask"][:, None]
    index = jnp.cumsum(n, axis=0) - n + atom
    return jnp.where(valid, index, 0), jnp.where(valid, axis, 0), valid


def _probes(batch, sampled):
    positions = batch["positions"]
    if sampled:
        # Independent graphs share the sample dimension without sharing a Hessian row.
        row, axis, valid = sampled_rows(batch)
        slot = jnp.arange(row.shape[1])[None, :]
        probes = jnp.zeros((row.shape[1], *positions.shape), dtype=positions.dtype)
        return probes.at[slot, row, axis].add(valid.astype(positions.dtype))
    probes = batch["energy_hessian_probe_vectors"]
    if probes.ndim != 3 or probes.shape[1:] != positions.shape:
        raise ValueError("energy_hessian_probe_vectors must have shape [probes, atoms, 3]")
    return jnp.where(node_mask(batch)[None, :, None], probes, 0).astype(positions.dtype)


def predict(model, params, batch, outputs=("energy", "forces")):
    """Return standardized outputs. Capture model and requested names outside jit.

    Deform both positions and cell so integer shifts follow the same strain.
    Selected Hessian rows and projections use Hessian-vector products, with
    no dense Hessian unless the full matrix is explicitly requested.
    """
    outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
    keys = set(outputs)
    if not keys:
        return {}
    pos = batch["positions"]
    graphs = batch["graph_mask"]
    image = batch["_image_index"]
    nodes = node_mask(batch)
    result = {}
    if "atomic_charge" in keys:
        result["atomic_charge"] = jnp.where(nodes, model.atomic_charge(params, batch, pos), 0)
    if "residual_forces" in keys:
        result["residual_forces"] = jnp.where(nodes[:, None], model.residual_forces(params, batch), 0)
    need_strain = bool(keys & {"stress", "virial"})
    need_forces = "forces" in keys

    def forward(positions, strain=None):
        data = batch
        if strain is not None:
            positions, cell = _deform(batch, positions, strain)
            data = {**batch, "positions": positions, "cell": cell}
        if "atomic_energy" in keys:
            atomic = jnp.where(nodes, model.atomic_energy(params, data, positions), 0)
            energies = jax.ops.segment_sum(atomic, image, num_segments=len(graphs))
        else:
            atomic = None
            energies = model.energy(params, data, positions)
        energies = jnp.where(graphs, energies, 0)
        return energies.sum(), (energies, atomic)

    if need_strain:
        strain = jnp.zeros((len(graphs), 6), dtype=pos.dtype)
        args = (0, 1) if need_forces else (1,)
        gradients, aux = jax.grad(forward, argnums=args, has_aux=True)(pos, strain)
        derivative = jnp.where(graphs[:, None], gradients[-1], 0)
        result["virial"] = -derivative
        if "stress" in keys:
            vol = volume(batch["cell"])
            safe = jnp.where(vol > 0, vol, 1)
            result["stress"] = jnp.where((vol > 0)[:, None], derivative / safe[:, None], 0)
    elif need_forces:
        gradients, aux = jax.grad(forward, argnums=(0,), has_aux=True)(pos)
    elif keys & {"energy", "atomic_energy"}:
        _, aux = forward(pos)
    if need_forces:
        result["forces"] = jnp.where(nodes[:, None], -gradients[0], 0)
    if "energy" in keys:
        result["energy"] = aux[0]
    if "atomic_energy" in keys:
        result["atomic_energy"] = aux[1]

    def derivative(positions):
        return jax.grad(lambda x: forward(x)[0])(positions)

    if "energy_hessian" in keys:
        matrix = jax.jacfwd(derivative)(pos)
        blocks = nodes[:, None] & nodes[None, :] & (image[:, None] == image[None, :])
        result["energy_hessian"] = jnp.where(blocks[:, None, :, None], matrix, 0)
    for key in ("energy_hessian_sampled", "energy_hessian_projected"):
        if key not in keys:
            continue
        probes = _probes(batch, key == "energy_hessian_sampled")
        if "energy_hessian" in result:
            product = jnp.einsum("aibj,pbj->pai", result["energy_hessian"], probes)
        else:
            product = jax.vmap(lambda v: jax.jvp(derivative, (pos,), (v,))[1])(probes)
        result[key] = jnp.where(nodes[None, :, None], product, 0)
    unknown = keys - result.keys()
    if unknown:
        raise ValueError(f"Unsupported JAX observables: {sorted(unknown)}")
    return {name: result[name] for name in outputs}


def graph_value(value, batch):
    """Broadcast global statistics or select a per-domain statistic per graph."""
    x = jnp.asarray(value, dtype=batch["positions"].dtype)
    if x.ndim == 0:
        return jnp.broadcast_to(x, batch["graph_mask"].shape)
    return x[batch["_domain"].reshape(-1)]


def _calibrate(values, batch, calibration, inverse):
    image = batch["_image_index"]
    graphs = batch["graph_mask"]
    nodes = node_mask(batch)
    scale = graph_value(calibration.scale, batch)
    if "energy" in values or "atomic_energy" in values:
        shift = graph_value(calibration.shift, batch)
        atomic_shift = shift[image]
        energy_shift = shift * batch["n_atoms"]
        references = getattr(calibration, "atomic_energies", None)
        if references is not None:
            table = jnp.asarray(references, dtype=scale.dtype)
            z = batch["atomic_numbers"]
            ref = table[z] if table.ndim == 1 else table[batch["_domain"][image], z]
            ref = jnp.where(nodes, ref, 0)
            atomic_shift = atomic_shift + ref
            energy_shift = energy_shift + jax.ops.segment_sum(ref, image, num_segments=len(graphs))
    result = {}
    for key, value in values.items():
        offset = 0
        if key == "energy":
            valid, factor, offset = graphs, scale, energy_shift
        elif key == "atomic_charge":
            valid, factor = nodes, 1.
        elif key == "atomic_energy":
            valid, factor, offset = nodes, scale[image], atomic_shift
        elif key in ("forces", "residual_forces"):
            valid, factor = nodes[:, None], scale[image, None] if key == "forces" else 1.
        elif key in ("stress", "virial"):
            valid, factor = graphs[:, None], scale[:, None]
        elif key == "energy_hessian":
            valid = nodes[:, None] & nodes[None, :] & (image[:, None] == image[None, :])
            valid, factor = valid[:, None, :, None], scale[image, None, None, None]
        elif key in ("energy_hessian_projected", "energy_hessian_sampled"):
            valid, factor = nodes[None, :, None], scale[image][None, :, None]
        else:
            raise ValueError(f"Unknown calibration for {key}")
        transformed = (value - offset) / factor if inverse else value * factor + offset
        result[key] = jnp.where(valid, transformed, 0)
    return result


def physical(predictions, batch, calibration):
    """Scale derivatives once. Only energy and atomic energy receive offsets."""
    return _calibrate(predictions, batch, calibration, inverse=False)


def standardized(labels, batch, calibration):
    return _calibrate(labels, batch, calibration, inverse=True)
