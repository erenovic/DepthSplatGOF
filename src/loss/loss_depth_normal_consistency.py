from dataclasses import dataclass

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from typing import Tuple
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss
from src.geometry.projection import get_fov


@dataclass
class LossDepthNormalConsistencyCfg:
    weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool


@dataclass
class LossDepthNormalConsistencyCfgWrapper:
    depth_normal_consistency: LossDepthNormalConsistencyCfg


class LossDepthNormalConsistency(
    Loss[LossDepthNormalConsistencyCfg, LossDepthNormalConsistencyCfgWrapper]
):
    @classmethod
    def depths_to_points(
        cls, 
        depthmap: Float[Tensor, "batch height width"],
        extrinsics: Float[Tensor, "batch 4 4"],
        intrinsics: Float[Tensor, "batch 3 3"],
        near: Float[Tensor, "batch"],
        far: Float[Tensor, "batch"],
        scale_invariant: bool
    ):
        B, H, W = depthmap.shape

        # Make sure everything is in a range where numerical issues don't appear.
        if scale_invariant:
            scale = 1 / near
            extrinsics = extrinsics.clone()
            extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
            near = near * scale
            far = far * scale
        
        fov_x, fov_y = get_fov(intrinsics).unbind(dim=-1)
        c2w = extrinsics

        fx = W / (2 * (fov_x / 2.).tan())
        fy = H / (2 * (fov_y / 2.).tan())

        intrins = torch.zeros(B, 3, 3).to(depthmap.device)  # Initialize a tensor of shape (B, 3, 3)
        intrins[:, 0, 0] = fx
        intrins[:, 1, 1] = fy
        intrins[:, 0, 2] = W / 2.
        intrins[:, 1, 2] = H / 2.
        intrins[:, 2, 2] = 1
        
        grid_x, grid_y = torch.meshgrid(
            torch.arange(W, device=depthmap.device).float() + 0.5, 
            torch.arange(H, device=depthmap.device).float() + 0.5, 
            indexing='xy'
        )
        points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
       
        rays_d = torch.bmm(
            torch.bmm(
                repeat(points, 'n d -> b n d', b=B), 
                intrins.inverse().transpose(1, 2)
            ),
            c2w[:,:3,:3].transpose(1, 2)
        )
        rays_o = c2w[:, :3, 3]

        points = depthmap.reshape(B, -1, 1) * rays_d + repeat(rays_o, 'b xyz -> b n xyz', n=H*W)
        return points
    
    def loss_weight(self, global_step: int) -> float:
        max_weight = self.cfg.weight

        if self.cfg.warmup_steps:
            warmup_steps = self.cfg.warmup_steps
            scale = min(1.0, float(global_step - self.cfg.apply_after_step) / warmup_steps)
        else:
            scale = 1.0
    
        return max_weight * scale
    
    @classmethod
    def depth_to_normal(
        cls, 
        depth: Float[Tensor, "batch height width"],
        extrinsics: Float[Tensor, "batch 4 4"],
        intrinsics: Float[Tensor, "batch 3 3"],
        near: Float[Tensor, "batch"],
        far: Float[Tensor, "batch"],
        scale_invariant: bool
    ) -> Tuple[Tensor, Tensor]:
        """
            view: view camera
            depth: depthmap 
        """
        B, H, W = depth.shape

        points = cls.depths_to_points(
            depth,
            extrinsics,
            intrinsics,
            near, far,
            scale_invariant
        ).reshape(B, H, W, 3)

        output = torch.zeros_like(points)
        dx = torch.cat([points[:, 2:, 1:-1] - points[:, :-2, 1:-1]], dim=0)
        dy = torch.cat([points[:, 1:-1, 2:] - points[:, 1:-1, :-2]], dim=1)

        normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
        output[:, 1:-1, 1:-1, :] = normal_map
        return output, points
    
    def forward(
        self,
        prediction: DecoderOutput,
        depth: Tensor,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        scale_invariant: bool,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=prediction.depth.device)
        
        if self.cfg.has_weight_schedule:
            weight = self.loss_weight(global_step)
        else:
            weight = self.cfg.weight

        b, v, _, _, _ = batch['target']['image'].shape
        
        c2w = rearrange(batch['target']['extrinsics'], "b v i j -> (b v) i j")

        depth_normal, _ = self.depth_to_normal(
            rearrange(prediction.depth, "b v i j -> (b v) i j"),
            c2w,
            rearrange(batch['target']['intrinsics'], "b v i j -> (b v) i j"),
            rearrange(batch['target']['near'], "b v -> (b v)"),
            rearrange(batch['target']['far'], "b v -> (b v)"),
            scale_invariant=scale_invariant
        )
        depth_normal = depth_normal.permute(0, 3, 1, 2)

        predicted_normal = rearrange(prediction.normal, "b v c h w -> (b v) c h w")

        normal2 = torch.bmm(c2w[:, :3, :3], predicted_normal.reshape(b*v, 3, -1))
        render_normal_world = normal2.reshape(b*v, 3, *predicted_normal.shape[2:])
        
        normal_error = 1 - (render_normal_world * depth_normal).sum(dim=1)
        return weight * normal_error.mean()
