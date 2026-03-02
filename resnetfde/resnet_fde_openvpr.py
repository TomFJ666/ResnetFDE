"""
    ResNet backbone enhanced with Fractional Differential Equations (FDE).
    
    Drop-in replacement for OpenVPRLab's ResNet backbone.
    Place this file at: src/models/backbones/resnet_fde.py
    
    Core Idea:
    ----------
    ResNet's residual connection y_{n+1} = y_n + f(y_n) can be viewed as an Euler 
    discretization of the ODE dy/dt = f(y). We extend this to the fractional case:
        D^β y = f(t, y)
    where D^β is the Caputo fractional derivative with order β ∈ (0, 1].
    
    When β = 1, this reduces to the standard ODE (i.e., standard ResNet).
    When β < 1, the fractional derivative introduces a "memory effect" — the current 
    state depends on the entire history, not just the previous step.
    
    Dependencies:
    -------------
    pip install torchfde  (https://github.com/zknus/torchfde)
"""

import torch
import torch.nn as nn
import torchvision
from torchfdemain.torchfde import fdeint


# ============================================================================
# FDE Dynamics Networks
# ============================================================================

class FDEDynamics(nn.Module):
    """Dynamics f(t, y) for the FDE solver.
    
    Uses depthwise-separable convolutions for efficiency.
    GroupNorm is used instead of BatchNorm because the FDE solver calls this
    function multiple times per forward pass (BN statistics would be incorrect).
    """
    def __init__(self, channels, hidden_ratio=1.0):
        super().__init__()
        hidden = max(int(channels * hidden_ratio), 1)
        num_groups = min(32, hidden)
        while hidden % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        
        out_groups = min(32, channels)
        while channels % out_groups != 0 and out_groups > 1:
            out_groups -= 1
        
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.GroupNorm(out_groups, channels),
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                m.weight.data *= 0.01  # small initial dynamics for stability
    
    def forward(self, t, y):
        return self.net(y)


class FDEDynamicsLightweight(nn.Module):
    """Lightweight dynamics for channel-reduced FDE."""
    def __init__(self, channels):
        super().__init__()
        num_groups = min(8, channels)
        while channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                m.weight.data *= 0.01
    
    def forward(self, t, y):
        return self.net(y)


# ============================================================================
# FDE Block
# ============================================================================

class FDEBlock(nn.Module):
    """Fractional Differential Equation block.
    
    Solves D^β y(t) = f(t, y(t)) from t=0 to t=T.
    Output has same shape as input: (B, C, H, W).
    """
    def __init__(self, channels, beta=0.8, t_end=1.0, step_size=0.25,
                 method='predictor', learnable_beta=False, channel_reduce=None,
                 fde_memory=None):
        super().__init__()
        
        self.channels = channels
        self.t_end = t_end
        self.step_size = step_size
        self.method = method
        self.fde_memory = fde_memory
        
        # Fractional order
        if learnable_beta:
            self._beta_raw = nn.Parameter(torch.tensor(self._inv_sigmoid(beta)))
        else:
            self.register_buffer('_beta_raw', torch.tensor(beta))
        self.learnable_beta = learnable_beta
        
        # Channel reduction for memory efficiency
        if channel_reduce is not None and channel_reduce < channels:
            self.reduce = nn.Conv2d(channels, channel_reduce, 1, bias=False)
            self.expand = nn.Conv2d(channel_reduce, channels, 1, bias=False)
            self.dynamics = FDEDynamicsLightweight(channel_reduce)
            self.fde_channels = channel_reduce
        else:
            self.reduce = None
            self.expand = None
            self.dynamics = FDEDynamics(channels)
            self.fde_channels = channels
        
        # Learnable gate for residual
        self.gate = nn.Parameter(torch.tensor(0.1))
    
    @property
    def beta(self):
        if self.learnable_beta:
            return 0.1 + 0.9 * torch.sigmoid(self._beta_raw)
        return self._beta_raw.item()
    
    @staticmethod
    def _inv_sigmoid(x):
        x_clamped = max(min((x - 0.1) / 0.9, 0.999), 0.001)
        return -torch.log(torch.tensor(1.0 / x_clamped - 1.0)).item()
    
    def _solve_fde(self, y0):
        B, C, H, W = y0.shape
        y0_flat = y0.reshape(-1)
        dynamics = self.dynamics
        
        def f(t, y_flat):
            y_4d = y_flat.reshape(B, C, H, W)
            return dynamics(t, y_4d).reshape(-1)
        
        options = {}
        if self.fde_memory is not None:
            options['memory'] = self.fde_memory
        
        beta_val = self.beta if isinstance(self.beta, float) else self.beta.item()
        
        y_out_flat = fdeint(
            f, y0_flat, beta_val, self.t_end,
            step_size=self.step_size,
            method=self.method,
            options=options if options else None
        )
        return y_out_flat.reshape(B, C, H, W)
    
    def forward(self, x):
        identity = x
        
        if self.reduce is not None:
            x = self.reduce(x)
        
        y = self._solve_fde(x)
        
        if self.expand is not None:
            y = self.expand(y)
        
        return identity + self.gate * y


# ============================================================================
# OpenVPRLab-Compatible ResNetFDE Backbone
# ============================================================================

class ResNetFDE(nn.Module):
    """ResNet backbone with FDE enhancement.
    
    Drop-in replacement for OpenVPRLab's ResNet class.
    All parameters are flat (no nested dicts) for direct YAML compatibility.
    Exposes `out_channels` for automatic aggregator configuration.
    
    Args:
        backbone_name (str): ResNet architecture. Default: "resnet50".
        pretrained (bool): Use ImageNet weights. Default: True.
        crop_last_block (bool): Remove layer4. Default: True.
        num_unfrozen_blocks (int): Blocks to unfreeze from end. Default: 1.
        
        # ---- FDE Parameters (new) ----
        fde_strategy (str): "append", "replace", or "parallel". Default: "append".
        fde_beta (float): Fractional order in (0, 1]. Default: 0.8.
        fde_t_end (float): Integration end time. Default: 1.0.
        fde_step_size (float): Solver step size. Default: 0.25.
        fde_method (str): Solver method. Default: "predictor".
        fde_learnable_beta (bool): Make beta learnable. Default: False.
        fde_channel_reduce (int or None): Channel reduction dim. Default: None.
        fde_memory (int or None): Short memory length. Default: None.
    """
    
    AVAILABLE_MODELS = {
        "resnet18": torchvision.models.resnet18,
        "resnet34": torchvision.models.resnet34,
        "resnet50": torchvision.models.resnet50,
        "resnet101": torchvision.models.resnet101,
        "resnet152": torchvision.models.resnet152,
        "resnext50": torchvision.models.resnext50_32x4d,
    }
    
    def __init__(
        self,
        backbone_name="resnet50",
        pretrained=True,
        crop_last_block=True,
        num_unfrozen_blocks=1,
        # FDE parameters (all flat, prefixed with fde_)
        fde_strategy="append",
        fde_beta=0.8,
        fde_t_end=1.0,
        fde_step_size=0.25,
        fde_method="predictor",
        fde_learnable_beta=False,
        fde_channel_reduce=None,
        fde_memory=None,
    ):
        super().__init__()
        
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.num_unfrozen_blocks = num_unfrozen_blocks
        self.crop_last_block = crop_last_block
        self.fde_strategy = fde_strategy
        
        if backbone_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Backbone {backbone_name} is not recognized! "
                f"Supported backbones are: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        # ---- Load ResNet ----
        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = self.AVAILABLE_MODELS[backbone_name](weights=weights)
        
        all_layers = [
            nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool),
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        ]
        
        if crop_last_block:
            all_layers.remove(resnet.layer4)
        
        nb_layers = len(all_layers)
        
        # Output channels
        if backbone_name in ["resnet18", "resnet34"]:
            self.out_channels = all_layers[-1][-1].conv2.out_channels
        else:
            self.out_channels = all_layers[-1][-1].conv3.out_channels
        
        # ---- FDE Strategy ----
        self._parallel_last_block = None
        
        if fde_strategy == "replace":
            last_layer = all_layers.pop()
            if backbone_name in ["resnet18", "resnet34"]:
                fde_in_channels = all_layers[-1][-1].conv2.out_channels
            else:
                fde_in_channels = all_layers[-1][-1].conv3.out_channels
            self.out_channels = fde_in_channels  # update!
            nb_layers = len(all_layers)
            
        elif fde_strategy == "append":
            fde_in_channels = self.out_channels
            
        elif fde_strategy == "parallel":
            fde_in_channels = self.out_channels
            # Keep a copy of the last block for parallel path
            self._parallel_last_block = all_layers.pop()
            nb_layers = len(all_layers)
            self.fusion_weight = nn.Parameter(torch.tensor(0.5))
            
        else:
            raise ValueError(
                f"Unknown fde_strategy: {fde_strategy}. "
                f"Choose from: 'replace', 'append', 'parallel'"
            )
        
        # ---- Freeze / Unfreeze ----
        assert (
            isinstance(num_unfrozen_blocks, int)
            and 0 <= num_unfrozen_blocks <= nb_layers
        ), f"num_unfrozen_blocks must be an integer between 0 and {nb_layers} (inclusive)"
        
        if pretrained:
            self.frozen_layers = nn.Sequential(
                *all_layers[:nb_layers - num_unfrozen_blocks]
            )
            self.unfrozen_layers = nn.Sequential(
                *all_layers[nb_layers - num_unfrozen_blocks:]
            )
            self.frozen_layers.requires_grad_(False)
        else:
            if self.num_unfrozen_blocks > 0:
                print("Warning: num_unfrozen_blocks is ignored when pretrained=False. Setting it to 0.")
                self.num_unfrozen_blocks = 0
            self.frozen_layers = nn.Identity()
            self.unfrozen_layers = nn.Sequential(*all_layers)
        
        # ---- FDE Block ----
        self.fde_block = FDEBlock(
            channels=fde_in_channels,
            beta=fde_beta,
            t_end=fde_t_end,
            step_size=fde_step_size,
            method=fde_method,
            learnable_beta=fde_learnable_beta,
            channel_reduce=fde_channel_reduce,
            fde_memory=fde_memory,
        )
        
        # Register parallel block as a submodule (if used)
        if self._parallel_last_block is not None:
            self.parallel_block = self._parallel_last_block
    
    def forward(self, x):
        # Frozen layers
        with torch.no_grad():
            x = self.frozen_layers(x)
        x = x.detach()
        
        # Unfrozen ResNet layers
        x = self.unfrozen_layers(x)
        
        # FDE integration
        if self.fde_strategy == "append" or self.fde_strategy == "replace":
            x = self.fde_block(x)
            
        elif self.fde_strategy == "parallel":
            x_resnet = self.parallel_block(x)
            x_fde = self.fde_block(x)
            w = torch.sigmoid(self.fusion_weight)
            x = w * x_resnet + (1 - w) * x_fde
        
        return x
