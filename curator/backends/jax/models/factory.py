"""Resolve model shapes once and reconstruct checkpoints without loading Python objects."""

from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import checkpoint
from . import finetune
from ..data.frames import species_number
from .painn import PaiNN
from ..registry import TARGETS, model_name
from ..tasks.calibration import Calibration

try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64


@dataclass(frozen=True)
class MultiDomain:
    """Share trunk parameters and select a readout for each homogeneous domain batch."""

    base: object
    names: tuple[str, ...]

    @property
    def cutoff(self):
        return self.base.cutoff

    def _names(self, key):
        if key.startswith("readout."):
            return [f"readout.domain{i}.{key[8:]}" for i in range(len(self.names))]
        return [key]

    def _expand(self, mapping):
        return {name: value for key, value in mapping.items() for name in self._names(key)}

    def shapes(self):
        return self._expand(self.base.shapes())

    def initialize(self, seed, dtype):
        return self._expand(self.base.initialize(seed, dtype))

    def parameter_groups(self):
        return self._expand(finetune.parameter_groups(self.base))

    def trainable_mask(self):
        return self._expand(finetune.trainable_mask(self.base))

    def lora_targets(self):
        return self._expand(finetune.linear_targets(self.base))

    def _select(self, params, batch):
        index = batch["_domain"][0]
        result = {}
        for key in self.base.shapes():
            names = self._names(key)
            result[key] = params[key] if len(names) == 1 else jnp.stack([params[k] for k in names])[index]
        return result

    def atomic_energy(self, params, batch, positions):
        return self.base.atomic_energy(self._select(params, batch), batch, positions)

    def energy(self, params, batch, positions):
        return self.base.energy(self._select(params, batch), batch, positions)

    def atomic_charge(self, params, batch, positions):
        return self.base.atomic_charge(self._select(params, batch), batch, positions)

    def residual_forces(self, params, batch):
        return self.base.residual_forces(self._select(params, batch), batch)

    def predict(self, params, batch):
        return self.base.predict(self._select(params, batch), batch)


def _wrapper(cfg):
    """Keep the numerical implementation out of weight and resume identity."""
    wrapper = cfg.get("wrapper")
    if wrapper and "backend" in wrapper:
        return dict(wrapper, backend=None), wrapper["backend"]
    return wrapper, None


def model_from_spec(spec, *, backend=None):
    if backend is not None and spec.get("name") != "mace":
        raise ValueError("JAX wrapper.backend requires a MACE model")
    if "name" not in spec:  # v1 and unwrapped PaiNN
        return PaiNN(**spec)
    name = spec["name"]
    rep = dict(spec["representation"])
    if name == "painn":
        base = PaiNN(**{k: rep[k] for k in PaiNN.__dataclass_fields__ if k in rep})
    elif name in (*TARGETS.values(), "qeq"):
        module = import_module(f".{name}", __package__)
        builder = getattr(module, "build_" + name)
        options = {"backend": backend} if name == "mace" else {}
        base = builder(rep, spec["species"], spec["avg_num_neighbors"], **options)
    else:
        raise ValueError(f"Unknown JAX model {name!r}")
    if len(spec["domains"]) > 1:
        if not any(k.startswith("readout.") for k in base.shapes()):
            raise ValueError(f"{name} requires a readout for multi-domain training")
        base = MultiDomain(base, tuple(spec["domains"]))
    return finetune.prepare_model(base, spec)


def check_frames(spec, frames):
    if spec.get("name") == "qeq":
        for frame in frames:
            if frame.pbc.any() and (not frame.pbc.all() or abs(np.linalg.det(frame.cell)) < 1e-10):
                raise ValueError("JAX QEq requires isolated structures or nonsingular 3D periodic cells")
    if spec.get("name", "painn") in ("painn", "qeq"):
        return
    unknown = {int(z) for frame in frames for z in frame.numbers} - set(spec["species"])
    if unknown:
        raise ValueError(f"Dataset contains atomic numbers outside the model species: {sorted(unknown)}")


def build_model(cfg, domains):
    rep = dict(cfg["model"]["representation"])
    name = model_name(cfg["model"])
    species = rep.get("species")
    if species in (None, "auto"):
        species = sorted({z for domain in domains.values() for z in domain.species})
    else:
        species = [species_number(z) for z in species]
    atoms = sum(d.statistics["n_atoms"] for d in domains.values())
    avg = sum(d.avg_num_neighbors * d.statistics["n_atoms"] for d in domains.values()) / atoms
    wrapper, backend = _wrapper(cfg)
    spec = dict(name=name, representation=rep, species=species, avg_num_neighbors=avg or 1.,
                domains=list(domains), finetune=cfg.get("finetune", "full"), wrapper=wrapper)
    for domain in domains.values():
        check_frames(spec, domain.train)
        check_frames(spec, domain.validation)
        cutoff = max(rep["cutoff"], rep.get("angular_cutoff") or 0)
        if cutoff > domain.topology["cutoff"]:
            raise ValueError(f"data.cutoff for {domain.name} must cover the model cutoff {cutoff}")
    model = model_from_spec(spec, backend=backend)
    return model, asdict(model) if type(model) is PaiNN else spec


def load_model(path, raw=False, *, backend=None):
    """Load EMA by default for validation, distillation, transfer and export."""
    path = checkpoint.resolve(path)
    info = checkpoint.metadata(path)
    with enable_x64(info["dtype"] == "float64"):
        model = model_from_spec(info["model"], backend=backend)
        params = checkpoint.restore(path, model, info["dtype"], raw=raw)
    return model, params, Calibration(**info["calibration"]), info


def save_weights(path, model, params, calibration, dtype):
    """Write converted PaiNN weights with physical calibration and no optimizer."""
    if type(model) is not PaiNN or np.ndim(calibration.scale):
        raise ValueError("Only single-domain PaiNN weight conversion is supported")
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("JAX weights require a .npz path")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(format=checkpoint.FORMAT, model=asdict(model), dtype=np.dtype(dtype).name,
                calibration=asdict(calibration), topology=dict(cutoff=model.cutoff, max_neighbors=None),
                weights={"energy": 1., "forces": 100.}, weights_only=True)
    checkpoint.save(path, info, params, params, None)
    return path


def transfer(cfg, domains, calibration, seed, dtype, *, saved=None):
    """Initialize a run from weights, or retain a pretrained model's calibration."""
    source = cfg.get("model_path")
    wrapper, backend = _wrapper(cfg)
    if saved and saved.get("pretrained_model"):
        # A resumed fine-tune must not need access to the original teacher.
        spec = dict(saved["model"], domains=list(domains), finetune=cfg.get("finetune"),
                    wrapper=wrapper)
        return model_from_spec(spec, backend=backend), spec, Calibration(**saved["calibration"]), None
    if not source:
        model, spec = build_model(cfg, domains)
        return model, spec, calibration, None
    old, params, old_calibration, info = load_model(source["path"])
    old, params = finetune.merge_lora(old, params)
    original = info["model"]
    if isinstance(old, MultiDomain) and old.names != tuple(domains):
        raise ValueError("Weight transfer requires matching domain names and order")
    if source["mode"] == "model":
        spec = dict(original)
        if "name" not in spec:
            spec = dict(name="painn", representation=spec, species=[], avg_num_neighbors=1.)
        spec.update(domains=list(domains), finetune=cfg.get("finetune"), wrapper=wrapper)
        model = model_from_spec(spec, backend=backend)
        for domain in domains.values():
            check_frames(spec, domain.train)
            check_frames(spec, domain.validation)
            cutoff = max(model.cutoff, spec["representation"].get("angular_cutoff") or 0)
            if cutoff > domain.topology["cutoff"]:
                raise ValueError("data.cutoff must cover the pretrained model's cutoff")
        calibration = old_calibration
    else:
        model, spec = build_model(cfg, domains)
        if spec.get("name", "painn") not in ("painn", "qeq") and spec.get("species") != original.get("species"):
            raise ValueError("Weight transfer requires matching species and ordering")
    if len(domains) > 1 and not isinstance(old, MultiDomain):
        old = MultiDomain(old, tuple(domains))
        params = old._expand(params)
    params = finetune.initialize_from(model, old, params, seed=seed, dtype=dtype)
    return model, spec, calibration, params
