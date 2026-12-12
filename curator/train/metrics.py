import torch
from torchmetrics import Metric
from ase.data import chemical_symbols
from abc import ABC, abstractmethod

class AtomsMetric(Metric, ABC):
    @abstractmethod
    def compute_error(self, pred, target):
        """Abstract method for error calculation."""
        pass

    @abstractmethod
    def get_metric_name(self):
        """Abstract method for returning the metric name."""
        pass

class LabelWiseMetricBase(AtomsMetric):
    def __init__(self, label_key, value_key, dist_sync_on_step=False, compute_overall=True):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        
        self.label_key = label_key
        self.value_key = value_key
        self.compute_overall = compute_overall
        
        # Fixed element slots can be summed across ranks even if their species differ.
        self.add_state("errors", default=torch.zeros(len(chemical_symbols)), dist_reduce_fx="sum")
        self.add_state("counts", default=torch.zeros(len(chemical_symbols), dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: dict, targets: dict):
        labels = preds[self.label_key].reshape(-1)
        error = self.compute_error(preds[self.value_key], targets[self.value_key])
        labels = labels.reshape((-1,) + (1,) * (error.ndim - 1)).expand_as(error)
        valid = torch.isfinite(targets[self.value_key])
        self.errors.index_add_(0, labels[valid], error[valid].to(self.errors))
        self.counts.index_add_(0, labels[valid], torch.ones_like(labels[valid], dtype=torch.long))

    def compute(self):
        name = self.get_metric_name()
        means = self.errors / self.counts.clamp_min(1)
        overall = self.errors.sum() / self.counts.sum().clamp_min(1)
        if name == "rmse":
            means, overall = means.sqrt(), overall.sqrt()
        results = {name: overall} if self.compute_overall else {}
        for z in self.counts.nonzero().flatten().tolist():
            results[f"{name}_{chemical_symbols[z]}"] = means[z]
        return results


class PerSpeciesMAE(LabelWiseMetricBase):
    def compute_error(self, pred, target):
        # MAE error calculation
        return torch.abs(pred - target)

    def get_metric_name(self):
        return "mae"

class PerSpeciesRMSE(LabelWiseMetricBase):
    def compute_error(self, pred, target):
        # RMSE error calculation (we'll accumulate squared errors and compute square root later)
        return (pred - target) ** 2

    def get_metric_name(self):
        return "rmse"

class SizeIndependentMetricBase(AtomsMetric):
    def __init__(self, size_key, value_key, dist_sync_on_step=False, compute_overall=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        
        self.size_key = size_key
        self.value_key = value_key
        self.compute_overall = compute_overall
        
        # Register states for size-independent metrics
        self.add_state("size_independent_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("size_independent_count", default=torch.tensor(0), dist_reduce_fx="sum")
        
        if self.compute_overall:
            # Register states for overall metrics without size division
            self.add_state("size_dependent_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state("size_dependent_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: dict, targets: dict):
        # Assume preds and targets are dictionaries with 'size' and 'value' keys
        normalized_pred = self.safe_divide(preds[self.value_key], preds[self.size_key])
        normalized_target = self.safe_divide(targets[self.value_key], targets[self.size_key])

        self.size_independent_error += self.compute_error(normalized_pred, normalized_target).sum()
        self.size_independent_count += preds[self.value_key].numel()

        if self.compute_overall:
            self.size_dependent_error += self.compute_error(preds[self.value_key], targets[self.value_key]).sum()
            self.size_dependent_count += preds[self.value_key].numel()

    def compute(self):
        # Calculate size-independent metric
        size_independent_metric = self.size_independent_error / self.size_independent_count
        
        results = {self.get_metric_name(): size_independent_metric}

        if self.compute_overall:
            size_dependent_metric = self.size_dependent_error / self.size_dependent_count
            results[self.get_overall_metric_name()] = size_dependent_metric
        
        return results

    @staticmethod
    def safe_divide(a: torch.Tensor, b: torch.Tensor):
        # Ensure b is broadcastable with a
        if a.dim() == 2 and b.dim() == 1:
            b = b.unsqueeze(1)  # Convert b to shape (n, 1) to broadcast with (n, m)

        return a / b

    def compute_error(self, pred, target):
        raise NotImplementedError("This method should be implemented by subclasses")

    def get_metric_name(self):
        raise NotImplementedError("This method should be implemented by subclasses")

    def get_overall_metric_name(self):
        raise NotImplementedError("This method should be implemented by subclasses")
    
class PerAtomMAE(SizeIndependentMetricBase):
    def compute_error(self, pred, target):
        # MAE error calculation
        return torch.abs(pred - target)

    def get_metric_name(self):
        return "mae_pa"

    def get_overall_metric_name(self):
        return "mae"
    
class PerAtomRMSE(SizeIndependentMetricBase):
    def compute_error(self, pred, target):
        # RMSE error calculation
        return (pred - target) ** 2

    def compute(self):
        # Calculate RMSE from accumulated squared errors
        size_independent_rmse = torch.sqrt(self.size_independent_error / self.size_independent_count)
        
        results = {self.get_metric_name(): size_independent_rmse}

        if self.compute_overall:
            size_dependent_rmse = torch.sqrt(self.size_dependent_error / self.size_dependent_count)
            results[self.get_overall_metric_name()] = size_dependent_rmse
        
        return results

    def get_metric_name(self):
        return "rmse_pa"

    def get_overall_metric_name(self):
        return "rmse"
