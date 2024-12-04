from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossOpacityRegularizationCfg:
    weights: list[float]
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool


@dataclass
class LossOpacityRegularizationCfgWrapper:
    opacity_reg: LossOpacityRegularizationCfg


class LossOpacityRegularization(
    Loss[LossOpacityRegularizationCfg, LossOpacityRegularizationCfgWrapper]
):
    EPS: int = 1e-3

    def loss_weight(self, global_step: int, max_weight: float) -> float:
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
        valid_depth_mask: Tensor | None,
        num_gaussians_level: int = 0
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=prediction.depth.device)
        
        max_weight = self.cfg.weights[num_gaussians_level]
        if self.cfg.has_weight_schedule:
            weight = self.loss_weight(global_step, max_weight)
        else:
            weight = max_weight

        # opacities = torch.clamp(gaussians.opacities, self.EPS, 1 - self.EPS)
        # # mean_abs_opacity = torch.mean(torch.abs(opacities))
        # return weight * (
        #     torch.mean(torch.log(opacities) + torch.log(1 - opacities))
        # )
        return weight * torch.mean(torch.abs(gaussians.opacities))
