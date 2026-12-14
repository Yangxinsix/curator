from pathlib import Path
from torch import nn
from typing import Optional, Dict, Any, Callable
import copy
from torchmetrics import Metric
import torch
from collections import OrderedDict
from omegaconf import OmegaConf
from curator.data import properties
from curator.data.atoms_data import is_atomwise_target
from .metrics import AtomsMetric
from .sampling import OutputSampler
from .reduction import observation_layout, weighted_sum

class ModelOutput(nn.Module):
    """ Base class for model outputs."""
    def __init__(
        self,
        name: str,
        loss_fn: Optional[nn.Module] = None,
        loss_weight: float = 1.0,
        metrics: Optional[Dict[str, Metric]] = None,
        prediction_property: Optional[str] = None,
        target_property: Optional[str] = None,
        num_samples: Optional[int] = None,
        sample_indices: Optional[Any] = None,
        sample_index_key: Optional[str] = None,
        sample_fn: Optional[Callable] = None,
        is_penalty: bool = False,
        per_atom_loss: bool = False,
        only_train: bool = False,
        # per_species_loss: bool=False,
        # per_species_metrics: bool=False,
    ) -> None:
        """ Base class for model outputs. 

        Args:
            name (str): Name of the output
            loss_fn (Optional[nn.Module], optional): Loss function. Defaults to None.
            loss_weight (float, optional): Loss weight. Defaults to 1.0.
            metrics (Optional[Dict[str, Metric]], optional): Metrics. Defaults to None.
            target_property (Optional[str], optional): Target property. Defaults to None.
            per_atom_loss (bool, optional): Whether to compute the loss from values
                normalized by the number of atoms. Defaults to False.
        """
        super().__init__()
        self.name = name
        self.prediction_property = prediction_property or name
        self.target_property = target_property or name
        self.is_penalty = is_penalty
        self.per_atom_loss = per_atom_loss
        self.only_train = bool(only_train)
        self.loss_fn = loss_fn
        self.loss_weight = loss_weight
        self.sampler = OutputSampler(
            num_samples=num_samples,
            sample_indices=sample_indices,
            sample_index_key=sample_index_key,
            sample_fn=sample_fn,
        )
        if metrics is not None:
            self.train_metrics = nn.ModuleDict(metrics)
            self.val_metrics = nn.ModuleDict({k: v.clone() for k, v in metrics.items()})
            self.test_metrics = nn.ModuleDict({k: v.clone() for k, v in metrics.items()})
            
            self.metrics = {
                "train": self.train_metrics,
                "val": self.val_metrics,
                "test": self.test_metrics,
            }
        else:
            self.metrics = None

        self.loss = 0.0
        self.num_obs = 0

    def _resolve_inputs(self, pred: Dict, target: Optional[Dict] = None, apply_sampling: bool = False):
        if target is not None:
            pred = dict(target, **pred)
            target = dict(target)
        if not apply_sampling:
            return pred, target
        if (self.prediction_property == properties.energy_gradient_forces
                and self.target_property == properties.forces and target is not None
                and self.prediction_property in target):
            target[self.target_property] = target[self.prediction_property]
        return self.sampler.resolve_inputs(
            pred,
            target,
            prediction_property=self.prediction_property,
            target_property=self.target_property,
        )

    def sample(
        self,
        data: Dict,
        key: str,
        peer: Optional[Dict] = None,
        indices: Optional[Any] = None,
    ):
        return self.sampler.sample(data, key, peer=peer, indices=indices)

    def _flatten_value(self, value):
        if isinstance(value, list):
            if len(value) == 0:
                raise ValueError(f"{self.__class__.__name__} received an empty list for '{self.prediction_property}'.")
            if all(v.dim() > 0 and v.shape[-1] == value[0].shape[-1] for v in value):
                return torch.cat([v.reshape(-1, v.shape[-1]) for v in value], dim=0)
            return torch.cat([v.reshape(-1) for v in value])
        return value

    def _resolve_value_pair(
        self,
        pred: Dict,
        target: Optional[Dict] = None,
        apply_sampling: bool = False,
    ):
        pred, target = self._resolve_inputs(pred, target, apply_sampling=apply_sampling)
        pred_value = self._flatten_value(pred[self.prediction_property])
        if target is None:
            return pred_value, None
        target_value = self._flatten_value(target[self.target_property])
        return pred_value, target_value

    def _label_key(self):
        return None if self.is_penalty else self.target_property

    def _layout_key(self):
        # A custom reference field can still correspond to a standard atomwise head.
        for key in (self.target_property, self.prediction_property, self.name):
            if is_atomwise_target(key) or key in (
                properties.stress, properties.energy_hessian, properties.energy_hessian_projected,
            ):
                return key
        return self.target_property

    def _skip_loss(self, target):
        missing = self.loss_fn is None or target is None or self.target_property not in target
        return self.loss_weight == 0 or (not self.is_penalty and missing)

    def calculate_loss(self, pred: Dict, target: Optional[Dict] = None, return_num_obs=True):
        if getattr(self, "only_train", False) and not self.training:
            # Training-only derivatives are absent from evaluation predictions.
            sample = next((v for v in pred.values() if torch.is_tensor(v) and v.is_floating_point()), None)
            zero = sample.new_zeros(()) if sample is not None else torch.zeros(())
            return (zero, zero.long()) if return_num_obs else zero
        if self._skip_loss(target):
            # Keep a zero path to the model on a rank with no local labels.
            value = self._flatten_value(pred[self.prediction_property])
            loss = value.reshape(-1)[:0].sum()
            return (loss, loss.new_zeros((), dtype=torch.long)) if return_num_obs else loss

        predictions, batch = self._resolve_inputs(pred, target, apply_sampling=True)
        batch = batch or {}
        raw = predictions[self.prediction_property]
        prediction = self._flatten_value(raw)
        reference = (torch.zeros_like(prediction) if self.is_penalty
                     else self._flatten_value(batch[self.target_property]))
        if prediction.shape != reference.shape:
            if prediction.numel() != reference.numel():
                raise ValueError(f"Incompatible {self.name} prediction and target shapes: "
                                 f"{prediction.shape}, {reference.shape}")
            reference = reference.reshape_as(prediction)
        if prediction.ndim == 0:
            prediction, reference = prediction.reshape(1), reference.reshape(1)
        indices = None
        if self.sampler.enabled():
            indices = predictions.get(self.sampler.sample_indices_key(self.prediction_property))
        reference = reference.to(prediction)
        valid, weight, graph = observation_layout(
            batch, self._layout_key(), reference, label=self._label_key(),
            sample_indices=indices, blocks=raw if isinstance(raw, list) else None,
        )
        if self.per_atom_loss and properties.n_atoms in batch:
            n = batch[properties.n_atoms].reshape(-1)[graph].to(prediction).clamp_min(1)
            scale = n.reshape((-1,) + (1,) * (prediction.ndim - 1))
            prediction, reference = prediction / scale, reference / scale

        loss_fn = None if self.is_penalty else self.loss_fn
        if getattr(loss_fn, "reduction", None) in ("mean", "sum"):
            # Keep the caller's loss module and its configured reduction intact.
            loss_fn = copy.copy(loss_fn)
            loss_fn.reduction = "none"
        numerator, count = weighted_sum(
            loss_fn, prediction, reference, batch, valid, weight, graph,
        )
        numerator = numerator * self.loss_weight
        if getattr(self.loss_fn, "reduction", None) == "sum":
            count = (count > 0).long()
        loss = numerator / count.clamp_min(1)
        self.loss = self.loss + numerator.detach()
        self.num_obs = self.num_obs + count
        return (loss, count) if return_num_obs else loss

    def update_metrics(self, pred: Dict, target: Dict, subset: str) -> None:
        self.calculate_metrics(pred, target, subset)

    def calculate_metrics(self, pred: Dict, target: Dict, subset: str, *, metrics=None, physical=None):
        if metrics is None and self.metrics:
            metrics = self.metrics.get(subset)
        if not metrics and physical is None:
            return {}
        if subset != "train" and getattr(self, "only_train", False):
            return {}
        label = self._label_key()
        if label is not None and label not in target:
            return {}
        pred, target = self._resolve_inputs(pred, target, apply_sampling=False)
        raw = pred[self.prediction_property]
        p = self._flatten_value(raw).detach()
        y = (torch.zeros_like(p) if self.is_penalty else
             self._flatten_value(target[self.target_property]).detach().reshape_as(p))
        if p.ndim == 0:
            p, y = p.reshape(1), y.reshape(1)
        # Metrics cover all labeled rows, even for sampled or disabled losses.
        valid, weight, graph = observation_layout(
            target, self._layout_key(), y, label=label, blocks=raw if isinstance(raw, list) else None,
        )
        if label is None and not self.is_penalty:
            valid = valid & torch.isfinite(y)
        if physical is not None:
            physical.add(self.name, p, y, valid, target, graph.reshape(weight.shape))
        if not metrics:
            return {}
        filtered = p[valid], y[valid]
        if not filtered[0].numel():
            return {}
        batch_val = OrderedDict()
        for name, metric in metrics.items():
            if isinstance(metric, AtomsMetric):
                metadata = getattr(metric, "size_key", getattr(metric, "label_key", None))
                inputs = {metric.value_key: filtered[0]}
                labels = {metric.value_key: filtered[1]}
                if metadata is not None:
                    rows = target[metadata].reshape((-1,) + (1,) * (y.ndim - 1))
                    inputs[metadata] = labels[metadata] = rows.expand_as(y)[valid]
                values = metric(inputs, labels)
            else:
                values = {name: metric(*filtered)}
            for key, result in values.items():
                batch_val[f"{subset}_{self.name}_{key}"] = result
        return batch_val

    def accumulate_loss(self):
        if torch.is_tensor(self.num_obs):
            return self.loss / self.num_obs.clamp_min(1)
        return 0.0

    def accumulate_metrics(self, subset):
        if self.metrics is None or subset not in self.metrics:
            return {}
        
        all_metrics = {}
        for k, v in self.metrics[subset].items():
            if not v.update_called:
                continue
            result = v.compute()
            if isinstance(result, dict):
                all_metrics.update(result)
            else:
                all_metrics[k] = result
        return all_metrics
    
    def reset_loss(self) -> None:
        self.loss = 0.0
        self.num_obs = 0

    def reset_metrics(self, subset: Optional[str]=None) -> None:
        if self.metrics is None:
            return
        
        if subset is None:
            for k1 in self.metrics:
                for k2 in self.metrics[k1]:
                    self.metrics[k1][k2].reset()
        else:
            for k in self.metrics[subset]:
                self.metrics[subset][k].reset()
    

class DistillOutput(ModelOutput):
    """Minimal teacher-student distillation loss for a single property."""

    def __init__(
        self,
        name: str,
        teacher_model_path: Optional[str],
        student_property: Optional[str] = None,
        teacher_property: Optional[str] = None,
        teacher_output_property: Optional[str] = None,
        loss_fn: Optional[nn.Module] = None,
        loss_weight: float = 1.0,
        metrics: Optional[Dict[str, Metric]] = None,
        num_samples: Optional[int] = None,
        sample_indices: Optional[Any] = None,
        sample_index_key: Optional[str] = None,
        sample_fn: Optional[Callable] = None,
        teacher_cfg: Optional[Any] = None,
        only_train: bool = True,
        cache_key: Optional[str] = None,
        teacher_projection_probe_key: Optional[str] = None,
        online_teacher_columns: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            name=name,
            loss_fn=loss_fn if loss_fn is not None else nn.MSELoss(),
            loss_weight=loss_weight,
            metrics=metrics,
            prediction_property=student_property or name,
            target_property=student_property or name,
            num_samples=num_samples,
            sample_indices=sample_indices,
            sample_index_key=sample_index_key,
            sample_fn=sample_fn,
            is_penalty=False,
            only_train=only_train,
        )
        self.teacher_model_path = str(teacher_model_path) if teacher_model_path is not None else None
        self.student_property = student_property or name
        self.teacher_property = teacher_property or self.student_property
        self.teacher_output_property = teacher_output_property or self.student_property
        self.teacher_cfg = (
            OmegaConf.create(teacher_cfg)
            if isinstance(teacher_cfg, dict)
            else teacher_cfg
        )
        self.cache_key = cache_key or self.teacher_model_path or self.name
        self.teacher_projection_probe_key = teacher_projection_probe_key
        self.online_teacher_columns = dict(online_teacher_columns or {})
        self._teacher_state: Dict[str, Any] = {}
        self._student_rescale_layers = []

    def __getstate__(self):
        # Lightning serializes outputs for fine-tuning. The online teacher
        # belongs to the process-local cache and can be reconstructed lazily.
        state = super().__getstate__()
        state["_teacher_state"] = {}
        return state

    def bind_rescale_layers(self, layers) -> None:
        self._student_rescale_layers = list(layers)

    def _teacher_target_from_batch(self, target: Dict) -> torch.Tensor:
        if self.teacher_property not in target:
            raise KeyError(
                f"Offline distillation batch is missing '{self.teacher_property}'. "
                f"Available keys: {sorted(target.keys())}"
            )
        return self._normalize_teacher_value(target[self.teacher_property], target)

    def _normalize_teacher_value(self, value, target: Dict):
        """Express a physical teacher prediction in the student's loss units."""
        if self.student_property == properties.node_feature_distill:
            # Hidden features live in representation space, not physical units.
            return value
        key = self.student_property
        if key in {properties.energy_hessian, properties.energy_hessian_sampled,
                   properties.energy_hessian_projected}:
            for layer in self._student_rescale_layers:
                rescale = (layer.domain_modules[layer._get_domain(target)]
                           if hasattr(layer, "domain_modules") else layer)
                if (hasattr(rescale, "energy_derivatives") and key not in rescale.energy_derivatives
                        and key not in getattr(rescale, "force_derivatives", ())):
                    # Old standalone rescale layers assumed a conservative
                    # Hessian when the force producer had not been bound.
                    for scale in rescale.scales:
                        if scale.key == properties.energy:
                            value = ([v / scale.scale for v in value] if isinstance(value, list)
                                     else value / scale.scale)
                else:
                    # Bound layers know whether the differentiated force was
                    # direct or conservative. Use their actual calibration.
                    value = layer.unscale({**target, key: value}, force_process=True)[key]
            return value

        normalized = target.copy()
        normalized[self.student_property] = value
        for layer in self._student_rescale_layers:
            normalized = layer.unscale(normalized, force_process=True)
        return normalized[self.student_property]

    def _resolve_teacher_model(self, reference: torch.Tensor):
        teacher = self._teacher_state.get("model")
        if teacher is None:
            from curator.utils import find_best_model, load_model

            if not self.teacher_model_path:
                raise ValueError(f"{self.__class__.__name__} requires `teacher_model_path`.")
            from curator.model.adapter import is_external_model_spec

            teacher_path = self.teacher_model_path
            if not is_external_model_spec(teacher_path):
                teacher_path = Path(teacher_path)
            if isinstance(teacher_path, Path) and teacher_path.is_dir():
                resolved = find_best_model(teacher_path)
                if resolved is None:
                    raise FileNotFoundError(
                        f"Could not find a teacher checkpoint under '{teacher_path}'."
                    )
                teacher_path = resolved[0]

            teacher = load_model(
                teacher_path,
                device=reference.device,
                load_compiled=False,
                load_weights_only=False,
                cfg=self.teacher_cfg,
            )
            columns = getattr(self, "online_teacher_columns", None)
            if not columns and self.teacher_output_property == properties.node_final_feature:
                columns = {self.teacher_output_property: self.teacher_property}
            if columns:
                from .distill import prepare_teacher_model_for_offline_distillation

                prepare_teacher_model_for_offline_distillation(teacher, columns)
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            self._teacher_state["model"] = teacher

        teacher.to(device=reference.device)
        if reference.is_floating_point():
            teacher.to(dtype=reference.dtype)
        return teacher

    def _teacher_prediction(self, pred: Dict, target: Dict) -> Dict:
        cache = target.setdefault("__distill_teacher_cache__", {})
        cached = cache.get(self.cache_key)
        if cached is not None:
            return cached

        student_value = pred[self.student_property]
        reference = student_value[0] if isinstance(student_value, list) else student_value
        teacher = self._resolve_teacher_model(reference)
        teacher_input = {
            key: value
            for key, value in target.items()
            if not (isinstance(key, str) and key.startswith("__distill_teacher_cache__"))
        }
        if properties.energy_hessian_projected in getattr(self, "online_teacher_columns", {}):
            probes = properties.energy_hessian_probe_vectors
            teacher_input[probes] = pred[probes]
        # Differentiate the teacher to obtain derivatives, then keep only physical labels.
        with torch.enable_grad():
            teacher_pred = teacher(teacher_input)
        teacher_pred = {k: v.detach() if torch.is_tensor(v) else v for k, v in teacher_pred.items()}

        cache[self.cache_key] = teacher_pred
        return teacher_pred

    def _resolve_inputs(self, pred: Dict, target: Optional[Dict] = None, apply_sampling: bool = False):
        if target is None:
            raise ValueError("DistillOutput requires the current batch as `target`.")

        source_target = target
        pred = dict(source_target, **pred)
        target = dict(source_target)

        if self.teacher_model_path:
            teacher_pred = self._teacher_prediction(pred, source_target)
            if self.teacher_output_property not in teacher_pred:
                raise KeyError(
                    f"Teacher prediction is missing '{self.teacher_output_property}'. "
                    f"Available keys: {sorted(teacher_pred.keys())}"
                )
            teacher_value = teacher_pred[self.teacher_output_property]
            if apply_sampling:
                teacher_value = self._normalize_teacher_value(teacher_value, target)
        elif apply_sampling:
            teacher_value = self._teacher_target_from_batch(target)
        else:
            # Metrics compare physical predictions with physical targets.
            teacher_value = target[self.teacher_property]

        if (self.student_property == properties.node_feature_distill
                and teacher_value.shape != pred[self.student_property].shape):
            raise ValueError(
                f"Expected teacher node features shaped {tuple(pred[self.student_property].shape)}, "
                f"got {tuple(teacher_value.shape)}. Set task.teacher_node_features to the teacher width."
            )
        if self.teacher_projection_probe_key is not None:
            if self.teacher_projection_probe_key not in pred:
                raise KeyError(
                    "Dynamic projected-Hessian distillation requires probe key "
                    f"'{self.teacher_projection_probe_key}'. Available keys: {sorted(pred.keys())}"
                )
            from curator.layer._energy_hessian import project_hessian

            teacher_value = project_hessian(
                teacher_value,
                pred[self.teacher_projection_probe_key],
            )

        target[self.target_property] = teacher_value
        if not apply_sampling:
            # The sampled Hessian head only emits the selected physical rows.
            # Gather the matching teacher entries without drawing new indices
            # or applying the student's loss normalization.
            if (self.student_property == properties.energy_hessian_sampled
                    and torch.is_tensor(teacher_value) and teacher_value.ndim == 4):
                indices = self.sampler.resolve_sample_indices(pred, self.student_property, peer=target)
                if indices is None:
                    raise ValueError("Sampled Hessian metrics require the student's row indices.")
                target[self.target_property], _ = self.sampler.sample(
                    target, self.target_property, indices=indices,
                )
            return pred, target
        return self.sampler.resolve_inputs(
            pred,
            target,
            prediction_property=self.prediction_property,
            target_property=self.target_property,
        )

    def _label_key(self):
        # A missing experimental target does not mask a teacher prediction.
        return None if self.teacher_model_path else self.teacher_property

    def _skip_loss(self, target):
        return self.loss_weight == 0
