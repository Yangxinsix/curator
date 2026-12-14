"""Observation masks and additive reductions for Curator training objectives."""

from collections import OrderedDict

import torch
from torch import distributed as dist
from ase.data import chemical_symbols

from curator.data import properties as p
from curator.data.atoms_data import is_atomwise_target
from .losses import SpeciesBalancedLoss, StructureBalancedLoss
from .metrics import LabelWiseMetricBase, SizeIndependentMetricBase


def observation_layout(batch, key, value, *, label=None, sample_indices=None, blocks=None):
    """Map graph weights and availability onto target rows, never onto predictions.

    Labels are normally masked per graph. Node padding and non-finite target
    components are independent omissions. Neither sample nor domain weight
    changes the count of actual observations.
    """
    dense_hessian = key == p.energy_hessian and blocks is None and value.ndim == 4
    counts = batch.get(p.n_atoms)
    mask = batch.get("masks", {}).get(label) if label is not None else None
    graph_mask = batch.get("graph_mask")
    device = value.device
    if counts is not None:
        graphs = counts.numel()
    elif graph_mask is not None:
        graphs = graph_mask.numel()
    elif mask is not None:
        graphs = mask.numel()
    elif dense_hessian and p.image_idx not in batch:
        graphs = 1
    else:
        graphs = value.shape[0]
    active = torch.ones(graphs, device=device, dtype=torch.bool)
    for flag in (graph_mask, mask):
        if flag is not None:
            active = active & flag.reshape(-1).to(device=device, dtype=torch.bool)
    weight = torch.ones(graphs, device=device, dtype=value.dtype)
    for name in ("weight", "domain_weight"):
        if name in batch:
            weight = weight * torch.as_tensor(batch[name], device=device, dtype=value.dtype).reshape(-1)

    graph = torch.arange(graphs, device=device)
    atomwise = is_atomwise_target(key) or key in (p.energy_hessian, p.energy_hessian_projected)
    if blocks is not None:
        # A sampled Hessian has one [samples, selected atoms, xyz] block per graph.
        graph = torch.cat([graph[i].expand(b.numel() // value.shape[-1]) for i, b in enumerate(blocks)])
    elif atomwise and p.image_idx in batch:
        graph = batch[p.image_idx].reshape(-1).to(device=device)
    elif atomwise and counts is not None:
        graph = torch.repeat_interleave(graph, counts.reshape(-1).to(device=device))
    elif dense_hessian:
        if graphs != 1:
            raise ValueError("A batched Hessian requires n_atoms or image indices.")
        graph = graph.new_zeros(value.shape[2])
    valid = active[graph]
    if atomwise and blocks is None and "node_mask" in batch:
        valid = valid & batch["node_mask"].to(device=device)
    # Sampling selects row atoms only. The columns still span the original batch.
    column_graph, column_valid = graph, valid
    if sample_indices is not None and blocks is None:
        graph, valid = graph[sample_indices], valid[sample_indices]

    row_shape = (-1,) + (1,) * (value.ndim - 1)
    if key == p.energy_hessian_projected and counts is not None:
        row_shape = (1, -1, 1)
    if dense_hessian:
        # Off-diagonal structure blocks are collator padding, not observations.
        if value.shape[0] != len(graph) or value.shape[2] != len(column_graph):
            raise ValueError("Hessian atom axes do not match the batch.")
        within = graph[:, None] == column_graph[None, :]
        valid = (within & valid[:, None] & column_valid[None, :])[:, None, :, None]
    else:
        valid = valid.reshape(row_shape)
    valid = valid.expand_as(value)
    if label is not None or key == p.stress:
        valid = valid & torch.isfinite(value)
    if key == p.stress:
        # GradientOutput uses zero stress for missing or zero-volume cells.
        # Those placeholders cannot serve as predictions for real labels.
        labeled = valid.flatten(1).any(dim=1) if valid.ndim > 1 else valid
        if p.cell in batch:
            cell = batch[p.cell].detach().reshape(-1, 3, 3)
            volume = (cell[:, 0] * cell[:, 1].cross(cell[:, 2], dim=-1)).sum(dim=1).abs()
            labeled = labeled & ~((volume > 0) & torch.isfinite(volume))[graph]
        if labeled.any():
            raise ValueError("A stress label requires a nonzero cell volume.")
    return valid, weight[graph].reshape(row_shape), graph


def weighted_sum(loss_fn, prediction, target, batch, valid, weight, graph):
    """Return the weighted numerator and unweighted valid denominator."""
    # Mask before arithmetic so NaN targets cannot poison mixed derivatives.
    prediction = prediction.masked_fill(~valid, 0)
    target = target.masked_fill(~valid, 0)
    if loss_fn is None:
        errors = prediction.square()  # penalty
    elif isinstance(loss_fn, (SpeciesBalancedLoss, StructureBalancedLoss)):
        errors = loss_fn.loss_fn(prediction, target)
        if errors.ndim == 0:
            raise ValueError("Balanced losses require a nested loss with reduction='none'.")
        if valid.ndim == 4:
            # Dense Hessian rows contain structural padding even when every
            # physical component has a label. Pool only within-graph errors.
            observed = valid if errors.shape == valid.shape else valid.all(dim=-1)
            present = observed.flatten(1).sum(dim=1)
            values = errors.masked_fill(~observed, 0.).flatten(1).sum(dim=1)
        else:
            present = valid.reshape(valid.shape[0], -1).all(dim=1)
            values = (errors.flatten(1).mean(dim=1) if errors.ndim > 1 else errors) * present
        groups = batch[p.Z].reshape(-1) if isinstance(loss_fn, SpeciesBalancedLoss) else graph
        _, group = torch.unique(groups, return_inverse=True)
        totals = values.new_zeros(values.shape).index_add_(0, group, values * weight.flatten())
        n = values.new_zeros(values.shape).index_add_(0, group, present.to(values.dtype))
        return (totals / n.clamp_min(1)).sum(), (n > 0).sum()
    else:
        if getattr(loss_fn, "requires_batch", False):
            errors = loss_fn(prediction, target, batch)
        else:
            errors = loss_fn(prediction, target)
        if errors.ndim == 0:
            # Opaque custom scalar losses have no way to remove rows or
            # distribute individual weights once reduction has happened.
            if not valid.all() or not torch.all(weight == weight.flatten()[0]):
                raise ValueError("Masks or nonuniform weights require a loss with reduction='none'.")
            return errors * weight.flatten()[0] * valid.numel(), valid.sum()
        if errors.shape != valid.shape:
            # Vector losses emit one error per vector, not one per Cartesian component.
            if errors.shape != valid.shape[:-1]:
                raise ValueError(f"Cannot align loss shape {errors.shape} with mask {valid.shape}.")
            valid = valid.all(dim=-1)
            weight = weight.squeeze(-1)
    return (errors * weight).masked_fill(~valid, 0).sum(), valid.sum()


def combine_losses(parts, subset, *, sync=False):
    """Reduce microbatches by valid observations, with DDP gradient compensation.

    Each part is a pair of dictionaries (local means, counts). The total is a
    sum of separate target means. No single count can normalize both energies
    and force components. Rebuild it only after reducing each target.
    """
    total = f"{subset}_total_loss"
    keys = [key for key in parts[0][0] if key != total]
    counts = torch.stack([sum(count[key] for _, count in parts) for key in keys])
    sums = torch.stack([sum(loss[key] * count[key] for loss, count in parts) for key in keys])
    if sync and dist.is_available() and dist.is_initialized():
        # One collective for all outputs, including those absent on this rank.
        stats = torch.stack((sums.detach().double(), counts.double()))
        dist.all_reduce(stats)
        # DDP averages parameter gradients. Preserve the global forward value,
        # but differentiate only the local sum, multiplied by world size.
        sums = stats[0].to(sums.dtype) + (sums - sums.detach()) * dist.get_world_size()
        counts = stats[1].long()
    means = sums / counts.clamp_min(1)
    loss_dict = OrderedDict([(total, means.sum()), *zip(keys, means.unbind())])
    counts_dict = OrderedDict([(total, counts.sum()), *zip(keys, counts.unbind())])
    return loss_dict, counts_dict


def normalized_labels(batch, outputs, rescale_layers):
    """Use the same physical forces for direct and energy-derived supervision."""
    if p.forces in batch and any(out.prediction_property == p.energy_gradient_forces for out in outputs):
        # These heads can have different scales. Share storage before undoing
        # either calibration, keeping the original labels for physical metrics.
        batch = {**batch, p.energy_gradient_forces: batch[p.forces]}
    for layer in rescale_layers:
        batch = layer.unscale(batch, force_process=True)
    return batch


def loss_fn(outputs, pred, batch, subset, *, scale_factor=None, sync=True):
    """Shared loss path for Lightning and the compatibility training loop."""
    means, counts = {}, {}
    for output in outputs:
        key = f"{subset}_{output.name}_loss"
        mean, counts[key] = output.calculate_loss(pred, batch, True)
        means[key] = mean if scale_factor is None else mean * scale_factor(output, batch)
    if sync and dist.is_available() and dist.is_initialized():
        return combine_losses([(means, counts)], subset, sync=True)
    total = f"{subset}_total_loss"
    return ({total: sum(means.values()), **means}, {total: sum(counts.values()), **counts})


class _PhysicalTotals:
    """Fixed slots let ranks with different labels and elements reduce once."""

    def __init__(self, outputs, device):
        self.rows = {}
        self.species = {}
        for out in outputs:
            if getattr(out, "only_train", False):
                continue
            name = out.name
            metrics = out.metrics["val"].values() if out.metrics else ()
            self.rows[name] = len(self.rows)
            if (p.energy in (name, out.prediction_property, out.target_property) or out.per_atom_loss
                    or any(isinstance(m, SizeIndependentMetricBase) for m in metrics)):
                self.rows[name, "pa"] = len(self.rows)
            if (isinstance(out.loss_fn, SpeciesBalancedLoss)
                    or any(isinstance(m, LabelWiseMetricBase) for m in metrics)):
                start = len(self.rows)
                for z in range(len(chemical_symbols)):
                    self.rows[name, z] = len(self.rows)
                self.species[name] = slice(start, len(self.rows))
        self.data = torch.zeros((len(self.rows), 3), dtype=torch.float64, device=device)
        self.result = None

    @torch.no_grad()
    def add(self, name, prediction, reference, valid, batch, graph):
        self.result = None
        residual = (prediction.double() - reference.double()).masked_fill(~valid, 0.)
        absolute, squared = residual.abs(), residual.square()
        count = valid.sum(dtype=torch.float64)
        self.data[self.rows[name]] += torch.stack((absolute.sum(), squared.sum(), count))
        if (name, "pa") in self.rows and p.n_atoms in batch:
            size = batch[p.n_atoms].reshape(-1)[graph].clamp_min(1)
            per_atom = residual / size
            self.data[self.rows[name, "pa"]] += torch.stack((per_atom.abs().sum(), per_atom.square().sum(), count))
        if name in self.species:
            # Sum the observed Cartesian components of each atom before grouping.
            rows = torch.stack([
                x.flatten(1).sum(1) if x.ndim > 1 else x for x in (absolute, squared, valid)
            ], dim=1)
            numbers = batch[p.Z].reshape(-1).long().masked_fill(rows[:, 2] == 0, 0)
            self.data[self.species[name]].index_add_(0, numbers, rows)

    def compute(self):
        if self.result is None:
            totals = self.data.clone()
            if totals.numel() and dist.is_available() and dist.is_initialized():
                dist.all_reduce(totals)
            self.result = {
                key: (absolute, squared, int(count))
                for key, (absolute, squared, count) in zip(self.rows, totals.tolist())
                if count or not isinstance(key, tuple) or key[1] == "pa"
            }
        return dict(self.result)


class EpochSummary:
    """Add local numerators online and synchronize once at the epoch boundary."""

    def __init__(self, outputs, stage, *, device=None):
        self.stage = stage
        self.physical = _PhysicalTotals(outputs, device) if stage == "val" else None
        self.sums = {}
        self.counts = {}
        self.metrics = {
            out.name: {k: metric.clone() for k, metric in out.metrics[stage].items()}
            for out in outputs if out.metrics
        }
        for bank in self.metrics.values():
            for metric in bank.values():
                metric.reset()

    def physical_totals(self) -> dict[str | tuple[str, str | int], tuple[float, float, int]]:
        """Unweighted physical absolute sums, square sums and valid scalar counts.

        Keys are output names, (name, "pa") for size normalization and (name, Z)
        for observed species. All ranks must call this at the validation boundary.
        """
        return self.physical.compute() if self.physical is not None else {}

    def update(self, losses, counts):
        for key, value in losses.items():
            if key != f"{self.stage}_total_loss":
                self.sums[key] = self.sums.get(key, 0) + value.detach() * counts[key]
                self.counts[key] = self.counts.get(key, 0) + counts[key]

    def compute(self):
        means = {k: value / self.counts[k].clamp_min(1) for k, value in self.sums.items()}
        losses, counts = combine_losses([(means, self.counts)], self.stage, sync=True)
        result = dict(losses)
        result.update({k[:-5] + "_count": n.double() for k, n in counts.items() if k in means})
        if self.stage == "val":
            result["val_total_count"] = counts["val_total_loss"].double()
        for target, bank in self.metrics.items():
            for name, metric in bank.items():
                # A replica can have no labels even if its peers have updates.
                # All ranks must enter the same torchmetrics collectives.
                updated = losses[f"{self.stage}_total_loss"].new_tensor(int(metric.update_called))
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(updated)
                if not updated:
                    continue
                value = metric.compute()
                values = value if isinstance(value, dict) else {name: value}
                for key, number in values.items():
                    result[f"{self.stage}_{target}_{key}"] = number
        return result
