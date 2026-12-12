"""Physical validation metrics from already reduced, unweighted errors."""

from collections import defaultdict
from collections.abc import Mapping
from math import fsum, sqrt

from ase.data import chemical_symbols


UNITS = {
    "energy": "eV", "atomic_energy": "eV", "atomic_charge": "e",
    "forces": "eV/Angstrom", "residual_forces": "eV/Angstrom",
    "stress": "eV/Angstrom^3", "virial": "eV",
    "energy_hessian": "eV/Angstrom^2", "energy_hessian_sampled": "eV/Angstrom^2",
    "energy_hessian_projected": "eV/Angstrom^2",
}

# Each domain supplies (sum of absolute errors, sum of squared errors, count).
# Optional qualifiers identify per-atom values or a species by atomic number.
Target = str | tuple[str, str | int]
Totals = Mapping[Target, tuple[float, float, int]]


def _scores(key, parts, suffix):
    name, qualifier = key if isinstance(key, tuple) else (key, None)
    if qualifier is not None:
        suffix = "_" + ("pa" if qualifier == "pa" else chemical_symbols[qualifier]) + suffix
    prefix = f"val_{name}_"
    count = sum(n for _, _, n in parts)
    result = {prefix + "component_count" + suffix: count}
    if count:
        result[prefix + "mae" + suffix] = fsum(a for a, _, _ in parts) / count
        result[prefix + "rmse" + suffix] = sqrt(fsum(s for _, s, _ in parts) / count)
    return result


def summarize(domains: Mapping[str, Totals]) -> dict[str, float]:
    """Pool valid components before taking roots. Never score an empty target.

    Domain aliases use names, independent of dataloader order. Legacy losses
    and configured metrics keep their own weighting and reduction rules.
    """
    scalars = {}
    pooled = defaultdict(list)
    for domain, totals in domains.items():
        for key, values in totals.items():
            if len(domains) > 1:
                scalars.update(_scores(key, [values], f"/domain/{domain}"))
            pooled[key].append(values)
    for key, parts in pooled.items():
        scalars.update(_scores(key, parts, "_global"))
    return scalars


def metric_info(name, metrics, properties, *, engine, domains):
    """Identify the denominator and units of a monitored validation scalar."""
    if name == "val_total_loss":
        reduction = "sum_of_target_losses"
        if len(domains) > 1:
            reduction = "domain_structure_weighted" if engine == "lightning" else "pooled_by_target"
        return dict(aggregation=reduction, unit=None)
    for target in sorted(properties, key=len, reverse=True):
        prefix = f"val_{target}_"
        if not name.startswith(prefix):
            continue
        metric = name[len(prefix):]
        score, _, _ = metric.partition("_")
        if score.partition("/")[0] not in ("mae", "rmse"):
            break
        unit = UNITS.get(properties[target])
        if unit and metric.startswith(("mae_pa", "rmse_pa")):
            unit += "/atom"
        if metric.endswith("_global") or "/domain/" in metric:
            suffix = metric[len(score.partition("/")[0]):]
            return dict(aggregation="valid_components", unit=unit,
                        count=metrics.get(prefix + "component_count" + suffix))
        return dict(aggregation="configured", unit=unit)
    return dict(aggregation="configured", unit=None)
