from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossSmoothnessCfg:
    weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool
    
    
@dataclass
class LossSmoothnessCfgWrapper:
    smoothness: LossSmoothnessCfg


class LossSmoothness(
    Loss[LossSmoothnessCfg, LossSmoothnessCfgWrapper]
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
        depth: Tensor,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=depth.device)
        
        if self.cfg.has_weight_schedule:
            weight = self.loss_weight(global_step)
        else:
            weight = self.cfg.weight

        far = batch["context"]["far"][..., None, None]
        near = batch["context"]["near"][..., None, None]
        # disparity_min = 1. / far
        # disparity_max = 1. / near
        # # depth cannot be 0, it is between near and far
        # disparity = 1. / depth
        # disparity_sigmoid = (disparity - disparity_min) / (disparity_max - disparity_min)
        # This is equivalent to:
        disparity_sigmoid = ((far - depth) * near) / ((far - near) * depth)

        mean_disparity = disparity_sigmoid.mean(dim=(2, 3), keepdim=True)
        disparity_sigmoid = disparity_sigmoid / (mean_disparity + 1e-7)

        # grad_disp_x: (B, V, H, W-1), grad_disp_y: (B, V, H-1, W)
        grad_disp_x = torch.abs(disparity_sigmoid[:, :, :, :-1] - disparity_sigmoid[:, :, :, 1:])
        grad_disp_y = torch.abs(disparity_sigmoid[:, :, :-1, :] - disparity_sigmoid[:, :, 1:, :])

        image = batch["context"]["image"]

        # grad_img_x: (B, V, H, W-1), grad_img_y: (B, V, H-1, W)
        grad_img_x = torch.mean(torch.abs(image[:, :, :, :, :-1] - image[:, :, :, :, 1:]), 2)
        grad_img_y = torch.mean(torch.abs(image[:, :, :, :-1, :] - image[:, :, :, 1:, :]), 2)

        grad_disp_x *= torch.exp(-grad_img_x)
        grad_disp_y *= torch.exp(-grad_img_y)

        return weight * (grad_disp_x.mean() + grad_disp_y.mean())
