import torch
from torch import nn
from .._ops import ScalarLinear

class PainnUpdate(nn.Module):
    """Update function"""
    def __init__(self, num_features: int):
        super().__init__()
        self.num_features = num_features

        self.update_U = ScalarLinear(num_features, num_features, bias=False)
        self.update_V = ScalarLinear(num_features, num_features, bias=False)
        
        self.update_mlp = nn.Sequential(
            ScalarLinear(num_features * 2, num_features, bias=True),
            nn.SiLU(),
            ScalarLinear(num_features, num_features * 3, bias=True),
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Historical checkpoints stored a fixed Cartesian bias in both maps.
        state_dict.pop(prefix + "update_U.bias", None)
        state_dict.pop(prefix + "update_V.bias", None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def __setstate__(self, state):
        super().__setstate__(state)
        # Pickled model objects bypass __init__ and state-dict loading.
        self.update_U.bias = None
        self.update_V.bias = None
        
    def forward(
        self, 
        node_feat: torch.Tensor,
    ) -> torch.Tensor:
        node_scalar, node_vector = torch.split(node_feat, [self.num_features * 1, self.num_features * 3], dim=1)
        node_vector = node_vector.reshape([-1, 3, self.num_features])

        Uv = self.update_U(node_vector)
        Vv = self.update_V(node_vector)
        
        # Force training differentiates this norm twice, including at Vv = 0.
        # Keep the regularizer representable when running in FP16.
        norm_input = Vv.float() if Vv.dtype == torch.float16 else Vv
        Vv_norm = torch.sqrt(norm_input.square().sum(dim=1) + 1.0e-8).to(Vv.dtype)
        mlp_input = torch.cat((Vv_norm, node_scalar), dim=1)
        mlp_output = self.update_mlp(mlp_input)
        
        a_vv, a_sv, a_ss = torch.split(
            mlp_output,                                        
            self.num_features,                                       
            dim = 1,
        )
        
        delta_v = a_vv.unsqueeze(1) * Uv
        inner_prod = torch.sum(Uv * Vv, dim=1)
        delta_s = a_sv * inner_prod + a_ss
        
        residual_node_feat = torch.cat([delta_s, delta_v.reshape(-1, self.num_features * 3)], dim=1)
        node_feat = node_feat + residual_node_feat
        
        return node_feat
