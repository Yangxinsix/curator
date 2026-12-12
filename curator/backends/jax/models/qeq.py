"""Constrained Gaussian charge equilibration for PaiNN.

A scalar head predicts a short-range energy, electronegativity and positive
hardness. At each geometry a constrained quadratic minimum gives the charges.
All energy terms share Curator's outer energy calibration. The physical force
comes from the complete energy. The auxiliary residual is the negative
gradient of the local electronegativity and hardness terms, with the charge
response included. It is distinct from a stationarity error.

The older Torch model projects predicted charges onto the total charge and
uses a point-charge Ewald correction. Here a Gaussian density has standard
deviation sigma (angstrom) and a finite self energy. Periodic systems use a
symmetric reciprocal cube, omitting the zero mode for a uniform neutralizing
background. Converge reciprocal_shell with cell size and sigma. The dense
solve scales cubically in the padded atom count and suits small batches.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve
from jax.scipy.special import erf
import numpy as np
from scipy.constants import e, epsilon_0

from ..ops import sum_per_graph
from .painn import PaiNN


COULOMB = 1.0e10 * e / (4 * math.pi * epsilon_0)
_OUTPUT = "readout.readout_mlp.1.linear"


@lru_cache(maxsize=8)
def _half_grid(shell):
    # The contribution for h equals that for -h. Skip zero and retain one half.
    values = range(-shell, shell + 1)
    return np.array([h for h in product(values, repeat=3) if h > (0, 0, 0)], dtype=np.int32)


def _free_kernel(positions, sigma):
    delta = positions[:, None] - positions[None, :]
    radius_sq = jnp.sum(delta * delta, axis=-1)
    small = radius_sq < (sigma * 1e-2) ** 2
    radius = jnp.sqrt(jnp.where(small, 1., radius_sq))
    # Preserve the finite diagonal and its derivatives at coincident points.
    t = radius_sq / (sigma * sigma)
    near = (1 - t / 12 + t * t / 160) / (math.sqrt(math.pi) * sigma)
    return jnp.where(small, near, erf(radius / (2 * sigma)) / radius)


def _periodic_kernel(positions, cell, image, periodic, sigma, shell):
    safe_cell = jnp.where(periodic[:, None, None], cell, jnp.eye(3, dtype=cell.dtype))
    inv = jnp.linalg.inv(safe_cell)
    fractional = jnp.einsum("ni,nij->nj", positions, inv[image])
    modes = jnp.asarray(_half_grid(shell), positions.dtype)
    reciprocal = (2 * jnp.pi) * jnp.einsum("ki,gji->gkj", modes, inv)
    k2 = jnp.sum(reciprocal ** 2, axis=-1)
    prefactor = (8 * jnp.pi) / jnp.abs(jnp.linalg.det(safe_cell))[:, None]
    # Apply half of the Gaussian attenuation to each feature before the Gram
    # product. A square root after exp would give NaN gradients on underflow.
    weights = jnp.sqrt(prefactor / k2) * jnp.exp(-0.5 * sigma ** 2 * k2)
    phase = (2 * jnp.pi) * (fractional @ modes.T)
    cosine = weights[image] * jnp.cos(phase)
    sine = weights[image] * jnp.sin(phase)
    return cosine @ cosine.T + sine @ sine.T


def coulomb_kernel(batch, positions, *, sigma, reciprocal_shell):
    """Dense, block-diagonal Gaussian kernel in eV per squared unit charge."""
    image, cell = batch["_image_index"], batch["cell"]
    periodic = jnp.all(batch["pbc"], axis=-1) & batch["graph_mask"]
    mask = batch["node_mask"] & batch["graph_mask"][image]
    blocks = mask[:, None] & mask[None, :] & (image[:, None] == image[None, :])
    free = _free_kernel(positions, sigma)

    def with_periodic():
        lattice = _periodic_kernel(positions, cell, image, periodic, sigma, reciprocal_shell)
        return jnp.where(periodic[image, None], lattice, free)

    kernel = jax.lax.cond(jnp.any(periodic), with_periodic, lambda: free)
    # The runner validates boundary conditions on the host. Also prevent a
    # traced direct call from silently interpreting partial PBC as isolated.
    invalid = jnp.any(batch["pbc"], axis=1) & ~periodic
    kernel = jnp.where(invalid[image, None], jnp.nan, kernel)
    return jnp.where(blocks, COULOMB * kernel, 0.)


def equilibrate(kernel, chi, hardness, batch):
    """Solve both unconstrained response and unit-potential response together."""
    image, mask = batch["_image_index"], batch["node_mask"]
    graphs = len(batch["n_atoms"])
    constraint = mask.astype(kernel.dtype)
    rhs = jnp.stack((-chi * constraint, constraint), axis=-1)
    matrix = kernel + jnp.diag(jnp.where(mask, hardness, 1.))
    response = solve(matrix, rhs, assume_a="pos")
    total = jax.ops.segment_sum(response, image, num_segments=graphs)
    target = batch.get("total_charge", jnp.zeros(graphs, dtype=kernel.dtype))
    potential = (target - total[:, 0]) / jnp.where(batch["graph_mask"], total[:, 1], 1.)
    charges = response[:, 0] + response[:, 1] * potential[image]
    return jnp.where(mask, charges, 0.)


@dataclass(frozen=True)
class QEq(PaiNN):
    sigma: float = 0.8
    reciprocal_shell: int = 8
    hardness_floor: float = 1.0

    def __post_init__(self):
        if type(self.reciprocal_shell) is not int or self.reciprocal_shell < 1:
            raise ValueError("qeq_reciprocal_shell must be a positive integer")
        for name in ("sigma", "hardness_floor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"qeq_{name} must be finite and positive")

    def shapes(self):
        shapes = super().shapes()
        shapes[_OUTPUT + ".weight"] = (self.num_features, 3)
        shapes[_OUTPUT + ".bias"] = (3,)
        return shapes

    def _terms(self, params, batch, positions):
        """Evaluate at zero common electronegativity bias.

        A constant shift b adds b * Q to each graph. Including it in the
        solve lets cancellation noise perturb charges and the otherwise
        zero gradient of b on neutral structures.
        """
        features = self.node_features(params, batch, positions)
        hidden = "readout.readout_mlp.0.linear"
        x = jax.nn.silu(features @ params[hidden + ".weight"] + params[hidden + ".bias"])
        short, chi, raw = (x @ params[_OUTPUT + ".weight"]).T
        bias = params[_OUTPUT + ".bias"]
        short = short + bias[0]
        hardness = jax.nn.softplus(raw + bias[2]) + self.hardness_floor
        kernel = coulomb_kernel(batch, positions, sigma=self.sigma, reciprocal_shell=self.reciprocal_shell)
        charge = equilibrate(kernel, chi, hardness, batch)
        local = chi * charge + 0.5 * hardness * charge ** 2
        electrostatic = 0.5 * charge * (kernel @ charge)
        energy = jnp.where(batch["node_mask"], short + local + electrostatic, 0.)
        return energy, local, charge

    def energy(self, params, batch, positions):
        atomic, _, _ = self._terms(params, batch, positions)
        total = sum_per_graph(atomic, batch)
        charge = batch.get("total_charge", 0.)
        return total + params[_OUTPUT + ".bias"][1] * jnp.where(batch["graph_mask"], charge, 0.)

    def atomic_energy(self, params, batch, positions):
        # Preserve the original local partition, including b * q_i.
        atomic, _, charges = self._terms(params, batch, positions)
        return atomic + params[_OUTPUT + ".bias"][1] * charges

    def atomic_charge(self, params, batch, positions):
        return self._terms(params, batch, positions)[2]

    def residual_forces(self, params, batch):
        def local(positions):
            return self._terms(params, batch, positions)[1].sum()

        return -jax.grad(local)(batch["positions"])


def build_qeq(rep, species, avg_num_neighbors):
    """Construct a PaiNN trunk with three scalar charge-equilibration outputs."""
    return QEq(
        num_features=rep.get("num_features", 128),
        num_interactions=rep.get("num_interactions", 3),
        num_basis=rep.get("num_basis", 20),
        cutoff=rep.get("cutoff", 5.),
        sigma=rep.get("qeq_sigma", 0.8),
        reciprocal_shell=rep.get("qeq_reciprocal_shell", 8),
        hardness_floor=rep.get("qeq_hardness_floor", 1.),
    )
