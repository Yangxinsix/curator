"""Differentiable NEP descriptor with pair-specific Chebyshev expansions."""

import math
from dataclasses import dataclass

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np

from .descriptors import Descriptor, cosine_cutoff, descriptor_options, geometry


def build_nep(rep, species, avg_num_neighbors):
    options = descriptor_options(rep, species, avg_num_neighbors)
    if options.pop("num_elements", None) not in (None, len(options["species"])):
        raise ValueError("NEP num_elements must match the resolved species")
    return NEP(**options)


def _chebyshev_basis(distance, cutoff, size):
    x = 2.0 * (jnp.minimum(distance, cutoff) / cutoff - 1.0)**2 - 1.0
    polynomials = [jnp.ones_like(x)]
    if size:
        polynomials.append(x)
    for _ in range(2, size + 1):
        polynomials.append(2.0 * x * polynomials[-1] - polynomials[-2])
    return 0.5 * (jnp.stack(polynomials, axis=1) + 1.0) * cosine_cutoff(distance, cutoff)[:, None]


# Independent real Wigner 3j entries for (2, 2, 2) in Curator's e3nn basis.
# Torch stores these four constants in float32, even when training in FP64.
_Q222 = e3nn.clebsch_gordan(2, 2, 2)[[0, 0, 1, 2], [0, 1, 1, 2], [2, 3, 2, 2]].astype(np.float32)


def _q222(density):
    x0, x1, x2, x3, x4 = jnp.moveaxis(density, -1, 0)
    a, b, c, d = jnp.asarray(_Q222, dtype=density.dtype)
    return (
        3.0 * a * x2 * (x0**2 + x4**2)
        + 6.0 * b * x0 * x1 * x3
        + 3.0 * b * x4 * (x3**2 - x1**2)
        + 3.0 * c * x2 * (x1**2 + x3**2)
        + d * x2**3
    )


@dataclass(frozen=True)
class NEP(Descriptor):
    avg_num_neighbors: float = 20.0
    angular_cutoff: float | None = None
    n_max_radial: int = 6
    n_max_angular: int = 6
    basis_size_radial: int = 6
    basis_size_angular: int = 6
    l_max: int = 4
    num_neurons: int = 30
    include_q_222: bool = True
    include_q_1111: bool = False
    typewise_network: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.angular_cutoff is None:
            object.__setattr__(self, "angular_cutoff", self.cutoff)
        if not 0.0 < self.angular_cutoff < math.inf:
            raise ValueError("NEP angular_cutoff must be positive and finite")
        if min(self.n_max_radial, self.n_max_angular, self.basis_size_radial, self.basis_size_angular) < 0:
            raise ValueError("NEP descriptor and basis orders must be non-negative")
        if self.l_max < 1 or self.num_neurons < 1:
            raise ValueError("NEP l_max and num_neurons must be positive")
        if self.include_q_222 and self.l_max < 2:
            raise ValueError("NEP q_222 requires l_max >= 2")

    @property
    def descriptor_dim(self):
        angular = self.l_max + int(self.include_q_222) + int(self.include_q_1111)
        return self.n_max_radial + 1 + (self.n_max_angular + 1) * angular

    def shapes(self):
        n, h = self.num_elements, self.num_neurons
        hidden = (n, h) if self.typewise_network else (h,)
        shapes = {
            "radial_coefficients": (n * n, self.n_max_radial + 1, self.basis_size_radial + 1),
            "angular_coefficients": (n * n, self.n_max_angular + 1, self.basis_size_angular + 1),
            "readout.hidden_weight": (*hidden, self.descriptor_dim),
            "readout.hidden_bias": hidden,
            "readout.output_weight": (n, h),
            "readout.atomic_bias": (),
        }
        if not self.typewise_network:
            shapes["readout.type_hidden_bias"] = (n, h)
        return shapes

    def lora_targets(self):
        targets = {"readout.output_weight": "readout"}
        if not self.typewise_network:
            targets["readout.hidden_weight"] = "readout"
        return targets

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        params = {}
        for name, shape in self.shapes().items():
            if name.endswith("_coefficients"):
                value = rng.normal(0.0, 0.05, shape)
                n = np.arange(shape[1])
                value[:, n, n % shape[2]] += 1.0
            elif name == "readout.hidden_weight":
                bound = math.sqrt(6.0 / (self.num_neurons + self.descriptor_dim))
                value = rng.uniform(-bound, bound, shape)
            elif name == "readout.output_weight":
                bound = self.num_neurons**-0.5
                value = rng.uniform(-bound, bound, shape)
            else:
                value = np.zeros(shape)
            params[name] = jnp.asarray(value, dtype=dtype)
        return params

    def _torch_buffers(self):
        buffers = {
            "z_to_type": self._type_table(self.num_elements),
            "q_222_coefficients": _Q222 if self.include_q_222 else np.empty(0),
        }
        if self.typewise_network:
            buffers["type_hidden_bias"] = np.empty(0)
        return buffers

    def _descriptor(self, params, batch, positions, types):
        center, neighbor, vector, distance, active = geometry(batch, positions)
        pair = types[center] * self.num_elements + types[neighbor]
        radial = _chebyshev_basis(distance, self.cutoff, self.basis_size_radial)
        if self.angular_cutoff == self.cutoff and self.basis_size_angular == self.basis_size_radial:
            angular = radial
        else:
            angular = _chebyshev_basis(distance, self.angular_cutoff, self.basis_size_angular)

        def project(basis, coefficients):
            edge = jnp.einsum("ei,eci->ec", basis, coefficients[pair])
            return jnp.where(active[:, None], edge, 0.0)

        def aggregate(edge):
            total = jax.ops.segment_sum(edge, center, num_segments=positions.shape[0])
            return total / self.avg_num_neighbors

        blocks = [aggregate(project(radial, params["radial_coefficients"]))]
        angular_edge = project(angular, params["angular_coefficients"])
        harmonics = e3nn.sh(
            range(1, self.l_max + 1), vector / distance[:, None],
            normalize=False, normalization="norm", algorithm=("recursive", "dense", "custom_jvp"),
        )
        density = aggregate(angular_edge[:, :, None] * harmonics[:, None, :])
        # Degree l occupies [l^2 - 1, (l + 1)^2 - 1) because l=0 is omitted.
        for degree in range(1, self.l_max + 1):
            channels = density[..., degree**2 - 1 : (degree + 1)**2 - 1]
            blocks.append(jnp.sum(channels**2, axis=-1))
        if self.include_q_222:
            blocks.append(_q222(density[..., 3:8]))
        if self.include_q_1111:
            blocks.append(blocks[1]**2)
        return jnp.concatenate(blocks, axis=1)

    def atomic_energy(self, params, batch, positions):
        types = self.types(batch)
        descriptor = self._descriptor(params, batch, positions, types)
        weight, bias = params["readout.hidden_weight"], params["readout.hidden_bias"]
        project = batch.get("_projection")
        if self.typewise_network:
            if project is None:
                hidden = jnp.einsum("nhi,ni->nh", weight[types], descriptor)
            else:
                hidden = project(weight[types], descriptor[:, :, None])[:, :, 0]
            hidden = hidden + bias[types]
        else:
            hidden = descriptor @ weight.T if project is None else project(descriptor, weight.T)
            hidden = hidden + bias + params["readout.type_hidden_bias"][types]
        atomic = jnp.sum(jnp.tanh(hidden) * params["readout.output_weight"][types], axis=1)
        return jnp.where(batch["node_mask"], atomic + params["readout.atomic_bias"], 0.0)
