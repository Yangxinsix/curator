"""Training-only precision for learned projections and FP16 loss scaling."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp


@jax.tree_util.register_static
@dataclass(frozen=True)
class Projection:
    """Use low-precision operands with FP32 outputs and master gradients."""

    dtype: str

    def __post_init__(self):
        if self.dtype not in ("float16", "bfloat16"):
            raise ValueError(f"Invalid JAX projection dtype {self.dtype!r}")

    def __call__(self, inputs, weights):
        if inputs.dtype == jnp.float64 or weights.dtype == jnp.float64:
            return inputs @ weights
        return jnp.matmul(inputs.astype(self.dtype), weights.astype(self.dtype),
                          preferred_element_type=jnp.float32)


class LossScale(NamedTuple):
    """Adjust once per logical optimizer window, independently of batch count."""

    value: jax.Array
    good_steps: jax.Array

    GROWTH_INTERVAL = 2000
    MIN_SCALE = 2. ** -24
    MAX_SCALE = 2. ** 24

    @classmethod
    def create(cls, value=32768., good_steps=0):
        if (type(value) not in (float, int) or not isfinite(value)
                or not cls.MIN_SCALE <= value <= cls.MAX_SCALE):
            raise ValueError("Invalid FP16 loss scale")
        if type(good_steps) is not int or not 0 <= good_steps < cls.GROWTH_INTERVAL:
            raise ValueError("Invalid FP16 loss scale growth counter")
        return cls(jnp.asarray(value, jnp.float32), jnp.asarray(good_steps, jnp.int32))

    @classmethod
    def restore(cls, progress):
        saved = progress.get("loss_scale")
        if not isinstance(saved, dict) or set(saved) != set(cls._fields):
            raise ValueError("Missing or incomplete FP16 loss scale in checkpoint")
        return cls.create(**saved)

    def update(self, used, overflow):
        count = self.good_steps + jnp.asarray(used, jnp.int32)
        grow = count >= self.GROWTH_INTERVAL
        value = jnp.where(overflow, self.value / 2., jnp.where(grow, self.value * 2., self.value))
        return type(self)(jnp.clip(value, self.MIN_SCALE, self.MAX_SCALE), jnp.where(grow | overflow, 0, count))
