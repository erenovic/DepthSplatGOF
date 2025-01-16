from dataclasses import dataclass
from typing import Literal, Optional, List, Tuple

import torch
from einops import rearrange, repeat
from torch import nn
import torch.nn.functional as F

from src.dataset.camera_datasets.camera import Camera
from src.dataset.shims.patch_shim import apply_patch_shim
from src.dataset.types import BatchedExample, DataShim
from src.geometry.projection import sample_image_grid, get_world_rays
from src.model.types import Gaussians
from src.model.encoder.common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg
from src.model.encoder.encoder import Encoder
from src.model.encoder.visualization.encoder_visualizer_depthsplat_cfg import EncoderVisualizerDepthSplatCfg

from src.model.encoder.unimatch.mv_unimatch import MultiViewUniMatch, set_num_views
from src.model.encoder.unimatch.ldm_unet.unet import UNetModel
from src.model.encoder.unimatch.feature_upsampler import ResizeConvFeatureUpsampler
from src.model.encoder.feature_volume.feature_volume import FeatureVolume, FeatureVolumeCfg
from src.model.encoder.feature_extractor import FeatureExtractor


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int
    no_mapping: bool


@dataclass
class EncoderDepthSplatCfg:
    name: Literal["depthsplat"]
    d_feature: int
    num_depth_candidates: int
    num_surfaces: int
    visualizer: EncoderVisualizerDepthSplatCfg
    gaussian_adapter: GaussianAdapterCfg
    opacity_mapping: OpacityMappingCfg
    feature_volume: FeatureVolumeCfg
    min_opacity_for_pruning: float
    gaussians_per_pixel: int
    unimatch_weights_path: str | None
    downscale_factor: int
    shim_patch_size: int
    multiview_trans_attn_split: int
    costvolume_unet_feat_dim: int
    costvolume_unet_channel_mult: List[int]
    costvolume_unet_attn_res: List[int]
    depth_unet_feat_dim: int
    depth_unet_attn_res: List[int]
    depth_unet_channel_mult: List[int]

    # mv_unimatch
    num_scales: int
    upsample_factor: int
    lowest_feature_resolution: int
    depth_unet_channels: int
    grid_sample_disable_cudnn: bool

    # depthsplat color branch
    large_gaussian_head: bool
    color_large_unet: bool
    init_sh_input_img: bool
    feature_upsampler_channels: int
    gaussian_regressor_channels: int

    # loss config
    supervise_intermediate_depth: bool
    return_depth: bool

    # only depth
    train_depth_only: bool

    # monodepth config
    monodepth_vit_type: str

    # multi-view matching
    costvolume_nearest_n_views: Optional[int] = None
    multiview_trans_nearest_n_views: Optional[int] = None

    num_gaussian_levels: Optional[int] = 1


class EncoderDepthSplat(Encoder[EncoderDepthSplatCfg]):
    def __init__(self, cfg: EncoderDepthSplatCfg) -> None:
        super().__init__(cfg)

        self.min_opacity_for_pruning = cfg.min_opacity_for_pruning

        # Just MultiViewUniMatch upto feature extraction without plane sweeping
        self.feature_extractor = FeatureExtractor(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
            num_depth_candidates=cfg.num_depth_candidates,
        )

        self.depth_predictor = MultiViewUniMatch(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
            num_depth_candidates=cfg.num_depth_candidates,
        )

        if self.cfg.train_depth_only:
            return

        # upsample to the original resolution
        self.feature_upsampler = ResizeConvFeatureUpsampler(num_scales=cfg.num_scales,
                                                            lowest_feature_resolution=cfg.lowest_feature_resolution,
                                                            out_channels=self.cfg.feature_upsampler_channels,
                                                            vit_type=self.cfg.monodepth_vit_type,
                                                            )
        feature_upsampler_channels = self.cfg.feature_upsampler_channels
        
        # gaussians adapter
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        # unet
        # concat(img, features, sdf_features, depth, match_prob)
        in_channels = 3 + feature_upsampler_channels + 1 + 1
        channels = self.cfg.gaussian_regressor_channels

        modules = [
            nn.Conv2d(in_channels, channels, 3, 1, 1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        ]

        if self.cfg.color_large_unet or self.cfg.gaussian_regressor_channels == 16:
            unet_channel_mult = [1, 2, 4, 4, 4]
        else:
            unet_channel_mult = [1, 1, 1, 1, 1]
        unet_attn_resolutions = [16]

        modules.append(
            UNetModel(
                image_size=None,
                in_channels=channels,
                model_channels=channels,
                out_channels=channels,
                num_res_blocks=1,
                attention_resolutions=unet_attn_resolutions,
                channel_mult=unet_channel_mult,
                num_head_channels=32 if self.cfg.gaussian_regressor_channels >= 32 else 16,
                dims=2,
                postnorm=False,
                num_frames=2,
                use_cross_view_self_attn=True,
            )
        )

        modules.append(nn.Conv2d(channels, channels, 3, 1, 1))

        self.gaussian_regressor = nn.Sequential(*modules)

        # predict gaussian parameters: scale, q, sh
        num_gaussian_parameters = self.gaussian_adapter.d_in + 2

        # predict opacity (try using SDF network for that)
        num_gaussian_parameters += 1

        # concat(img, features, unet_out, match_prob)
        in_channels = 3 + feature_upsampler_channels + channels + 1

        if self.cfg.feature_upsampler_channels != 128:
            self.gaussian_head = nn.Sequential(
                nn.Conv2d(in_channels, num_gaussian_parameters,
                            3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters,
                            num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )
        else:
            self.gaussian_head = nn.Sequential(
                nn.Conv2d(
                    in_channels, num_gaussian_parameters * 2, 3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters * 2,
                            num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )

        self.feature_volume = FeatureVolume(in_channels, cfg.feature_volume)

        # # Uncertainty mask takes the depth_prob_distr and generates a mask
        # # close to 1 for certain depths and close to 0 for uncertain depths
        # n_depths = cfg.num_depth_candidates
        # self.uncertainty_mask_head = nn.Sequential(
        #     nn.Conv2d(n_depths, n_depths//2, 3, 1, 1, padding_mode='replicate'),
        #     nn.GELU(),
        #     nn.Conv2d(n_depths//2, 1, 3, 1, 1, padding_mode='replicate'),
        #     nn.Sigmoid()
        # )

        if self.cfg.init_sh_input_img:
            nn.init.zeros_(self.gaussian_head[-1].weight[10:])
            nn.init.zeros_(self.gaussian_head[-1].bias[10:])

        # init scale
        # first 3: opacity, offset_xy
        nn.init.zeros_(self.gaussian_head[-1].weight[3:6])
        nn.init.zeros_(self.gaussian_head[-1].bias[3:6])

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None
    ):
        device = context["image"].device
        b, v, _, h, w = context["image"].shape

        if (
            self.cfg.costvolume_nearest_n_views is not None
            or self.cfg.multiview_trans_nearest_n_views is not None
        ):
            assert self.cfg.costvolume_nearest_n_views is not None
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)

                cameras_dist_index = cameras_dist_index[:,
                                                        :, :self.cfg.costvolume_nearest_n_views]
        else:
            cameras_dist_index = None

        # depth prediction
        results_dict = self.depth_predictor(
            context["image"],
            attn_splits_list=[2],
            min_depth=1. / context["far"],
            max_depth=1. / context["near"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            nn_matrix=cameras_dist_index,
        )

        # list of [B, V, H, W], with all the intermediate depths
        depth_preds = results_dict['depth_preds']

        # [B, V, H, W]
        depth = depth_preds[-1]

        if self.cfg.train_depth_only:
            # convert format
            # [B, V, H*W, 1, 1]
            depths = rearrange(depth, "b v h w -> b v (h w) () ()")

            if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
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

            return {
                "gaussians": None,
                "depths": depths
            }

        # update the num_views in unet attention, useful for random input views
        set_num_views(self.gaussian_regressor, v)

        feature_results_dict = self.feature_extractor(
            context["image"],
            attn_splits_list=[2],
            nn_matrix=cameras_dist_index,
        )

        # features [BV, C, H, W]
        features = self.feature_upsampler(
            feature_results_dict["features_cnn"],
            feature_results_dict["features_mv"],
            feature_results_dict["features_mono"],
        )

        # # features [BV, C, H, W]
        # features = self.feature_upsampler(
        #     results_dict["features_cnn"],
        #     results_dict["features_mv"],
        #     results_dict["features_mono"],
        # )

        # match prob from softmax
        # [BV, D, H, W] in feature resolution
        match_prob = results_dict['match_probs'][-1]
        match_prob = torch.max(match_prob, dim=1, keepdim=True)[0]  # [BV, 1, H, W]
        match_prob = F.interpolate(
            match_prob, size=depth.shape[-2:], mode='nearest')

        match_entropy = -torch.sum(match_prob * torch.log(match_prob + 1e-6), dim=1, keepdim=True)

        # unet input
        concat = torch.cat((
            rearrange(context["image"], "b v c h w -> (b v) c h w"),
            # rearrange(depth.detach(), "b v h w -> (b v) () h w"),
            rearrange(depth, "b v h w -> (b v) () h w"),
            # match_prob.detach(),
            match_prob,
            features,
        ), dim=1)

        out = self.gaussian_regressor(concat)

        concat = [out,
                    rearrange(context["image"],
                            "b v c h w -> (b v) c h w"),
                    features,
                    # match_prob.detach(),
                    match_prob]

        out = torch.cat(concat, dim=1)

        volume_mask, up_coords = self.feature_volume.construct_3d_volume(
            features2D=out, 
            cost_volume=results_dict["cost_volume"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            img_shape=(h, w),
        )   # [B, C, VOL_DIM, VOL_DIM, VOL_DIM]
        

        gaussians = self.gaussian_head(out)  # [BV, C, H, W]
        gaussians = rearrange(gaussians, "(b v) c h w -> b v c h w", b=b, v=v)

        depths = rearrange(depth, "b v h w -> b v (h w) () ()")

        # [B, V, H*W, 84]
        raw_gaussians = rearrange(
            gaussians, "b v c h w -> b v (h w) c")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:

            # supervise all the intermediate depth predictions
            num_depths = len(depth_preds)

            # [B, V, H*W, 1, 1]
            intermediate_depths = torch.cat(
                depth_preds[:(num_depths - 1)], dim=0)
            
            intermediate_depths = rearrange(
                intermediate_depths, "b v h w -> b v (h w) () ()")

            # concat in the batch dim
            depths = torch.cat((intermediate_depths, depths), dim=0)

            # # shared color head
            # uncertainty_mask = torch.cat([uncertainty_mask] * num_depths, dim=0)
            # depth_prob_distr = torch.cat([depth_prob_distr] * num_depths, dim=0)

            raw_gaussians = torch.cat(
                [raw_gaussians] * num_depths, dim=0)

            self.feature_volume.feature_volume = torch.cat(
                [self.feature_volume.feature_volume] * num_depths, dim=0)

            b *= num_depths

        # [B, V, H*W, 1, 1]
        opacities = raw_gaussians[..., :1].sigmoid().unsqueeze(-1)
        raw_gaussians = raw_gaussians[..., 1:]

        # Convert the features and depths into Gaussians.
        xy_ray, _ = sample_image_grid((h, w), device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
        gaussians = rearrange(
            raw_gaussians,
            "... (srf c) -> ... srf c",
            srf=self.cfg.num_surfaces,
        )
        offset_xy = gaussians[..., :2].sigmoid()
        pixel_size = 1 / \
            torch.tensor((w, h), dtype=torch.float32, device=device)
        xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size

        sh_input_images = context["image"]

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            context_extrinsics = torch.cat(
                [context["extrinsics"]] * len(depth_preds), dim=0)
            context_intrinsics = torch.cat(
                [context["intrinsics"]] * len(depth_preds), dim=0)

            gaussians = self.gaussian_adapter.forward(
                rearrange(context_extrinsics, "b v i j -> b v () () () i j"),
                rearrange(context_intrinsics, "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                # depths.detach(),
                depths,
                opacities,
                rearrange(
                    gaussians[..., 2:],
                    "b v r srf c -> b v r srf () c",
                ),
                (h, w),
                input_images=sh_input_images.repeat(
                    len(depth_preds), 1, 1, 1, 1) if self.cfg.init_sh_input_img else None,
            )

        else:
            gaussians = self.gaussian_adapter.forward(
                rearrange(context["extrinsics"],
                          "b v i j -> b v () () () i j"),
                rearrange(context["intrinsics"],
                          "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                # depths.detach(),
                depths,
                opacities,
                rearrange(
                    gaussians[..., 2:],
                    "b v r srf c -> b v r srf () c",
                ),
                (h, w),
                input_images=sh_input_images if self.cfg.init_sh_input_img else None,
            )

        # Estimate opacities and sdf_values from volume
        opacity_scalings, sdf_values, sdf_features = self.feature_volume.get_opacities_from_feature_volume(
            positions=rearrange(
                gaussians.means,
                "b v r srf spp xyz -> b () () (v r srf spp) xyz"
            ),
        )
        opacity_scalings = rearrange(
            opacity_scalings,
            "b (v r srf spp) c -> b v r srf spp c", v=v, r=h*w, srf=1, spp=1
        )[..., 0]

        gaussians.opacities = opacity_scalings * gaussians.opacities

        # sdf_features = rearrange(
        #     sdf_features, "b (v h w) c -> b v h w c", v=v, h=h, w=w
        # ).permute(0, 1, 4, 2, 3)  # [B, V, C, H, W]

        # Dump visualizations if needed.
        if visualization_dump is not None:
            visualization_dump["entropy"] = rearrange(
                match_entropy, "(b v) 1 h w -> b v h w", b=b, v=v
            )
            visualization_dump["depth"] = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            )
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b v r srf spp xyzw -> b (v r srf spp) xyzw"
            )

        # If not in training, save the view_ids for Gaussians to prune them during mesh generation
        # We apply frustum masking during mesh generation, so we can use the view ids
        # even if they are inside the frustum of a view but not generated by that view 
        if not self.training:
            view_ids = torch.arange(0, gaussians.means.shape[1]).to(
                gaussians.means.device
            ).requires_grad_(False)
            b = gaussians.means.shape[0]
            r, srf, spp, xyz = gaussians.means.shape[2:]
            view_ids = repeat(
                view_ids, "v -> b v r srf spp", 
                b=b, r=r, srf=srf, spp=spp
            ).type(torch.uint16)
            view_ids = rearrange(view_ids, "b v r srf spp -> b (v r srf spp)")
        else:
            view_ids = None

        gaussians = Gaussians(
            means=rearrange(
                gaussians.means,
                "b v r srf spp xyz -> b (v r srf spp) xyz",
            ),
            covariances=rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            harmonics=rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            opacities=rearrange(
                gaussians.opacities,
                "b v r srf spp -> b (v r srf spp)",
            ),
            scales=rearrange(
                gaussians.scales,
                "b v r srf spp xyz -> b (v r srf spp) xyz",
            ),
            rotations=rearrange(
                gaussians.rotations,
                "b v r srf spp wxyz -> b (v r srf spp) wxyz",
            ),
            # probabilities=rearrange(
            #     depth_prob_distr,
            #     "b v r srf spp distr -> b (v r srf spp) distr",
            # ) if self.min_opacity_for_pruning > 0.0 else None,
            # mask=rearrange(
            #     uncertainty_mask,
            #     "b v r srf spp -> b (v r srf spp)",
            # ) if self.min_opacity_for_pruning > 0.0 else None,
            probabilities=None,
            mask=None,
            filter_3D=None,
            view_ids=view_ids
        )

        if self.cfg.return_depth:
            # return depth prediction for supervision
            depths = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)
            # print(depths.shape)  # [B, V, H, W]

            return {
                "gaussians": gaussians,
                "depths": depths,
                "depth_probs": results_dict['match_probs'][-1],  # [BV, D, H, W]
                "sdf": sdf_values,
                "volume_mask": volume_mask,
                "up_coords": up_coords
            }

        return gaussians

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size
                * self.cfg.downscale_factor,
            )

            return batch

        return data_shim

    @property
    def sampler(self):
        return None
    
    @torch.no_grad()
    def get_gaussians_from_camera(self, cameras: list[Camera]) -> Tuple[Gaussians, dict]:
        scene_names = [camera.image_name for camera in cameras]
        extrinsics = torch.stack([camera.extrinsics for camera in cameras]).unsqueeze(0)
        intrinsics = torch.stack([camera.intrinsics for camera in cameras]).unsqueeze(0)
        nears = torch.stack([camera.znear for camera in cameras]).transpose(0, 1)
        fars = torch.stack([camera.zfar for camera in cameras]).transpose(0, 1)
        images = torch.stack([camera.original_image for camera in cameras]).unsqueeze(0)

        context_dict = {
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "near": nears,
            "far": fars,
            "image": images,
        }

        visualization_dump = {}
        gaussians = self.forward(
            context_dict, global_step=0, deterministic=False, scene_names=scene_names,
            visualization_dump=visualization_dump
        )
        return gaussians, visualization_dump
