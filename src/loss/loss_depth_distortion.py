from dataclasses import dataclass

import torch
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor

from ..dataset.types import BatchedExample
from ..misc.nn_module_tools import convert_to_buffer
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossDepthDistortionCfg:
    weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool
    
@dataclass
class LossDepthDistortionCfgWrapper:
    depth_distortion: LossDepthDistortionCfg


class LossDepthDistortion(
    Loss[LossDepthDistortionCfg, LossDepthDistortionCfgWrapper]
):
    
    def loss_weight(self, global_step: int) -> float:
        max_weight = self.cfg.weight

        if self.cfg.warmup_steps:
            warmup_steps = self.cfg.warmup_steps
            scale = min(1.0, float(global_step - self.cfg.apply_after_step) / warmup_steps)
        else:
            scale = 1.0
    
        return max_weight * scale
    
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=prediction.depth.device)
        
        if self.cfg.has_weight_schedule:
            weight = self.loss_weight(global_step)
        else:
            weight = self.cfg.weight
        
        return weight * prediction.distortion_map.mean()
