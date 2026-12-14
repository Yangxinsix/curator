from ._ops import Linear
from e3nn import o3
from e3nn.nn import Activation
from e3nn.util.jit import compile_mode
from os import PathLike
from typing import Optional, Callable
import numpy as np
import torch
from curator.data import properties


class FeatureProjection(torch.nn.Module):
    """Map final scalar node features to the teacher width before comparison."""

    is_prediction_head = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        input_key: str = properties.node_final_feature,
        output_key: str = properties.node_feature_distill,
        only_train: bool = False,
    ) -> None:
        super().__init__()
        if min(in_features, out_features) < 1:
            raise ValueError("Feature projection widths must be positive.")
        self.linear = torch.nn.Linear(in_features, out_features)
        self.input_key = input_key
        self.output_key = output_key
        self.only_train = bool(only_train)
        self.model_outputs = [output_key]

    def forward(self, data: properties.Type) -> properties.Type:
        if getattr(self, "only_train", False) and not self.training:
            return data
        if self.input_key not in data:
            raise KeyError(f"Student representation did not provide '{self.input_key}'.")
        data[self.output_key] = self.linear(data[self.input_key])
        return data


class ProjectedElementEmbedding(torch.nn.Module):
    """Project a fixed [element, channel] table into the student's embedding."""

    def __init__(
        self,
        embeddings,
        out_features: int,
        index_offset: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(embeddings, (str, PathLike)):
            embeddings = np.load(embeddings, allow_pickle=False)
        table = torch.as_tensor(embeddings).detach().to(torch.get_default_dtype())
        if table.ndim != 2 or not table.numel():
            raise ValueError("embeddings must have shape [num_elements, num_features].")
        if not torch.isfinite(table).all():
            raise ValueError("embeddings must contain finite values.")
        self.register_buffer("embeddings", table.clone())
        self.projection = torch.nn.Linear(table.shape[1], out_features)
        self.index_offset = int(index_offset)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        # embedding rejects negative indices instead of wrapping to the last row.
        values = torch.nn.functional.embedding(indices + self.index_offset, self.embeddings)
        return self.projection(values)


class AtomwiseLinear(torch.nn.Module):
    def __init__(
        self,
        irreps_in: Optional[o3.Irreps]=None,
        irreps_out: Optional[o3.Irreps]=None,
        field: str=properties.node_feat,
        out_field: Optional[str]=None,
    ):
        super().__init__()
        self.irreps_in: Optional[o3.Irreps] = irreps_in
        if irreps_out is None:
            irreps_out = irreps_in
        self.irreps_out = irreps_out
        
        self.linear = Linear(
            irreps_in=self.irreps_in, irreps_out=self.irreps_out
        )
        self.field = field
        self.out_field = out_field if out_field is not None else self.field

    def forward(self, data: properties.Type) -> properties.Type:
        data[self.out_field] = self.linear(data[self.field])
        return data


@compile_mode("script") 
class AtomwiseNonLinear(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        MLP_irreps: o3.Irreps,
        gate: Optional[Callable],
        irreps_out: o3.Irreps=o3.Irreps("1x0e"),
    ):
        super().__init__()
        self.MLP_irreps = MLP_irreps
        self.linear_1 = Linear(irreps_in=irreps_in, irreps_out=self.MLP_irreps)
        self.non_linearity = Activation(irreps_in=self.MLP_irreps, acts=[gate])
        self.linear_2 = Linear(
            irreps_in=self.MLP_irreps, irreps_out=irreps_out
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n_nodes, irreps]  # [..., ]
        x = self.non_linearity(self.linear_1(x))
        return self.linear_2(x)  # [n_nodes, 1]
