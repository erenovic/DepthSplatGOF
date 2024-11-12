from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor
from pathlib import Path
from typing import Optional
from einops import rearrange

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss

from src.model.encoder.unimatch.mv_unimatch import MultiViewUniMatch


@dataclass
class TeacherDepthPredictorCfg:
    num_scales: int
    upsample_factor: int
    lowest_feature_resolution: int
    monodepth_vit_type: str
    depth_unet_channels: int
    grid_sample_disable_cudnn: bool

    costvolume_nearest_n_views: Optional[int] = None
    multiview_trans_nearest_n_views: Optional[int] = None


@dataclass
class LossDepthPredictorTeacherCfg:
    weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool

    teacher_depth_model_path: Path
    teacher_depth_model_cfg: TeacherDepthPredictorCfg
    

@dataclass
class LossDepthPredictorTeacherCfgWrapper:
    depth_predictor_teacher: LossDepthPredictorTeacherCfg


class LossDepthPredictorTeacher(
    Loss[LossDepthPredictorTeacherCfg, LossDepthPredictorTeacherCfgWrapper]
):
    def __init__(self, cfg: LossDepthPredictorTeacherCfgWrapper) -> None:
        super().__init__(cfg)
        _cfg = cfg.depth_predictor_teacher

        self.teacher_cfg = _cfg.teacher_depth_model_cfg
        
        self.teacher = MultiViewUniMatch(
            num_scales=_cfg.teacher_depth_model_cfg.num_scales,
            upsample_factor=_cfg.teacher_depth_model_cfg.upsample_factor,
            lowest_feature_resolution=_cfg.teacher_depth_model_cfg.lowest_feature_resolution,
            vit_type=_cfg.teacher_depth_model_cfg.monodepth_vit_type,
            unet_channels=_cfg.teacher_depth_model_cfg.depth_unet_channels,
            grid_sample_disable_cudnn=_cfg.teacher_depth_model_cfg.grid_sample_disable_cudnn,
        )

        # Load the teacher model
        pretrained_model = torch.load(_cfg.teacher_depth_model_path, map_location='cpu')['model']
        self.teacher.load_state_dict(pretrained_model, strict=True)
        self.teacher.requires_grad_(False)
            
    def loss_weight(self, global_step: int) -> float:
        max_weight = self.cfg.weight

        if self.cfg.warmup_steps:
            warmup_steps = self.cfg.warmup_steps
            scale = min(1.0, float(global_step - self.cfg.apply_after_step) / warmup_steps)
        else:
            scale = 1.0
    
        return max_weight * scale
    
    def run_teacher(self, batch: BatchedExample, supervise_intermediate_depth: bool) -> Tensor:
        if supervise_intermediate_depth: self.teacher.train()

        context = batch["context"]
        b, v, _, h, w = context["image"].shape

        if (
            self.teacher_cfg.costvolume_nearest_n_views is not None
            or self.teacher_cfg.multiview_trans_nearest_n_views is not None
        ):
            assert self.teacher_cfg.costvolume_nearest_n_views is not None
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)

                cameras_dist_index = cameras_dist_index[
                    :, :, :self.teacher_cfg.costvolume_nearest_n_views
                ]
        else:
            cameras_dist_index = None
        
        # Estimate using the teacher
        with torch.no_grad():
            teacher_results_dict = self.teacher(
                context["image"],
                attn_splits_list=[2],
                min_depth=1. / context["far"],
                max_depth=1. / context["near"],
                intrinsics=context["intrinsics"],
                extrinsics=context["extrinsics"],
                nn_matrix=cameras_dist_index,
            )

        # list of [B, V, H, W], with all the intermediate depths
        depth_preds = teacher_results_dict['depth_preds']

        # [B, V, H, W]
        depth = depth_preds[-1]

        # convert format
        # [B, V, H*W, 1, 1]
        depths = rearrange(depth, "b v h w -> b v (h w) () ()")

        if supervise_intermediate_depth and len(depth_preds) > 1:
            # supervise all the intermediate depth predictions
            num_depths = len(depth_preds)

            # [B, V, H*W, 1, 1]
            intermediate_depths = torch.cat(
                depth_preds[:(num_depths - 1)], dim=0)
            intermediate_depths = rearrange(
                intermediate_depths, "b v h w -> b v (h w) () ()")

            # concat in the batch dim
            depths = torch.cat((intermediate_depths, depths), dim=0)

            b *= num_depths

        # return depth prediction for supervision
        depths = rearrange(
            depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
        ).squeeze(-1).squeeze(-1)
        # print(depths.shape)  # [B, V, H, W]

        return depths
    
    def forward(
        self,
        prediction: DecoderOutput,
        depth: Tensor,
        batch: BatchedExample,
        teacher_depth: Tensor,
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

        return weight * torch.nn.functional.l1_loss(depth, teacher_depth)
