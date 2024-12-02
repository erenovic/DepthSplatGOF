from dataclasses import dataclass

from jaxtyping import Float
import torch
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossDepthCfg:
    weight: float


@dataclass
class LossDepthCfgWrapper:
    depth_loss: LossDepthCfg


class LossDepth(Loss[LossDepthCfg, LossDepthCfgWrapper]):
    @torch.no_grad()
    def forward(
        self,
        prediction: DecoderOutput,
        depth: Tensor,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        clamp_large_error: float,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        if "depth" not in batch["context"]: return 0.0

        delta = depth - batch["context"]["depth"]

        if valid_depth_mask is not None and valid_depth_mask.max() > 0.5 and valid_depth_mask.min() < 0.5:
            delta = delta[~valid_depth_mask]
        else:
            delta = delta[batch["context"]["depth"] > 0.1]

        if clamp_large_error > 0:
            valid_mask = (delta ** 2) < clamp_large_error
            delta = delta[valid_mask]

        return self.cfg.weight * (delta.abs()).mean()
