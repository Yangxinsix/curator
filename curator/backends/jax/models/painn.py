"""PaiNN matching curator.model.Painn and the single energy AtomwiseNN head."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class PaiNN:
    num_features: int = 128
    num_interactions: int = 3
    num_basis: int = 20
    cutoff: float = 5.0

    def shapes(self):
        """Curator ScalarLinearLayer already stores weights in (in, out) order."""
        f = self.num_features
        shapes = {"atom_embedding.weight": (119, f)}

        def linear(name, inputs, outputs, bias=True):
            shapes[name + ".weight"] = (inputs, outputs)
            if bias:
                shapes[name + ".bias"] = (outputs,)

        for i in range(self.num_interactions):
            msg, update = f"message_layers.{i}", f"update_layers.{i}"
            linear(f"{msg}.scalar_message_mlp.0", f, f)
            linear(f"{msg}.scalar_message_mlp.2", f, 3 * f)
            linear(f"{msg}.filter_layer", self.num_basis, 3 * f)
            linear(f"{update}.update_U", f, f, False)
            linear(f"{update}.update_V", f, f, False)
            linear(f"{update}.update_mlp.0", 2 * f, f)
            linear(f"{update}.update_mlp.2", f, 3 * f)
        linear("readout.readout_mlp.0.linear", f, f)
        linear("readout.readout_mlp.1.linear", f, 1)
        return shapes

    def initialize(self, seed, dtype):
        """Initialize on host, using the same distributions as the Torch layers."""
        rng = np.random.default_rng(seed)
        params = {}
        shapes = self.shapes()
        for name, shape in shapes.items():
            if name == "atom_embedding.weight":
                value = rng.standard_normal(shape)
            else:
                fan_in = shapes[name.rsplit(".", 1)[0] + ".weight"][0]
                bound = fan_in ** -0.5
                value = rng.uniform(-bound, bound, shape)
            params[name] = jnp.asarray(value, dtype=dtype)
        return params

    def from_torch(self, state, *, prefix="", dtype=None):
        """Convert a Curator PaiNN state dict, keeping calibration separate.

        Pass prefix="representation." for NeuralNetworkPotential. No model
        loading or unpickling is performed here.
        """
        params = {}
        for name, shape in self.shapes().items():
            value = state[prefix + name]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            if value.shape != shape:
                raise ValueError(f"{prefix + name}: expected {shape}, got {value.shape}")
            # A JAX array may otherwise alias CPU storage updated by Torch.
            params[name] = jnp.array(value, dtype=dtype, copy=True)
        extra = {key for key in state if key.startswith(prefix)} - {
            prefix + name for name in params
        }
        if extra:
            raise ValueError(f"Unsupported PaiNN parameters: {sorted(extra)}")
        return params

    def node_features(self, params, batch, positions):
        """Invariant features before the atomwise readout."""
        center, neighbor = batch["_edge_index"].T
        image = batch["_image_index"]
        cell = batch["cell"][image[center]]
        displacement = jnp.einsum("ei,eij->ej", batch["_cell_shift"], cell)
        vector = positions[neighbor] - positions[center] + displacement
        # Replace dummy geometry before norms, including in the second derivative.
        vector = jnp.where(batch["edge_mask"][:, None], vector, jnp.ones_like(vector))
        distance = jnp.linalg.norm(vector, axis=1, keepdims=True)
        direction = vector / distance
        n = jnp.arange(1, self.num_basis + 1)
        basis = jnp.sin(distance * n * jnp.pi / self.cutoff) / distance
        envelope = jnp.where(
            batch["edge_mask"][:, None] & (distance < self.cutoff),
            0.5 * (jnp.cos(distance * jnp.pi / self.cutoff) + 1),
            0.0,
        )

        def linear(name, x):
            return x @ params[name + ".weight"] + params.get(name + ".bias", 0.0)

        def mlp(name, x):
            return linear(name + ".2", jax.nn.silu(linear(name + ".0", x)))

        s = params["atom_embedding.weight"][batch["atomic_numbers"]]
        v = jnp.zeros((s.shape[0], 3, self.num_features), dtype=s.dtype)
        for i in range(self.num_interactions):
            msg = f"message_layers.{i}"
            filters = linear(f"{msg}.filter_layer", basis) * envelope
            message = mlp(f"{msg}.scalar_message_mlp", s)[neighbor] * filters
            gv, ge, ds = jnp.split(message, 3, axis=-1)
            dv = gv[:, None] * v[neighbor] + ge[:, None] * direction[:, :, None]
            s = s.at[center].add(ds)
            v = v.at[center].add(dv)

            update = f"update_layers.{i}"
            u = linear(f"{update}.update_U", v)
            w = linear(f"{update}.update_V", v)
            norm = jnp.sqrt(jnp.sum(w * w, axis=1) + 1.0e-8)
            changes = mlp(f"{update}.update_mlp", jnp.concatenate([norm, s], axis=-1))
            vv, sv, ss = jnp.split(changes, 3, axis=-1)
            s = s + (sv * jnp.sum(u * w, axis=1) + ss)
            v = v + vv[:, None] * u

        return s

    def atomic_energy(self, params, batch, positions):
        s = self.node_features(params, batch, positions)

        def linear(index, x):
            name = f"readout.readout_mlp.{index}.linear"
            return x @ params[name + ".weight"] + params[name + ".bias"]

        atomic = linear(1, jax.nn.silu(linear(0, s)))[:, 0]
        return jnp.where(batch["node_mask"], atomic, 0.0)

    def energy(self, params, batch, positions):
        atomic = self.atomic_energy(params, batch, positions)
        image = batch["_image_index"]
        return jax.ops.segment_sum(atomic, image, num_segments=batch["n_atoms"].shape[0])

    def predict(self, params, batch):
        """Return standardized energies and their conservative forces."""
        def total(positions):
            energies = self.energy(params, batch, positions)
            return jnp.sum(energies), energies

        grad, energies = jax.grad(total, has_aux=True)(batch["positions"])
        return energies, -grad
