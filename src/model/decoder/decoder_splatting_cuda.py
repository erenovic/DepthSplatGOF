from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
import torch.nn.functional as F
from torch import nn

from ...dataset import DatasetCfg
from ..types import Gaussians
from .cuda_splatting import DepthRenderingMode, render_cuda, render_depth_cuda
from .decoder import Decoder, DecoderOutput

from .gof_render import render


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    scale_invariant: bool
    d_color_feats: int


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
        dataset_cfg: DatasetCfg,
    ) -> None:
        super().__init__(cfg, dataset_cfg)
        self.register_buffer(
            "background_color",
            torch.tensor(dataset_cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

        feat_dim = self.cfg.d_color_feats
        mlp_input_feat_dim = feat_dim
        self.color_mlp = nn.Sequential(
            nn.Linear(mlp_input_feat_dim+3+1, feat_dim),
            nn.ReLU(True),
            nn.Linear(feat_dim, 3),
            nn.Sigmoid()
        )

    def forward(
        self,
        gaussians: Gaussians,
        context_images: Tensor,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        num_depth: int = 1,
    ) -> DecoderOutput:
        assert context_images is not None
        b, v, _, _ = extrinsics.shape
        # color = render_cuda(
        #     rearrange(extrinsics, "b v i j -> (b v) i j"),
        #     rearrange(intrinsics, "b v i j -> (b v) i j"),
        #     rearrange(near, "b v -> (b v)"),
        #     rearrange(far, "b v -> (b v)"),
        #     image_shape,
        #     repeat(self.background_color, "c -> (b v) c", b=b, v=v),
        #     repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
        #     repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
        #     repeat(gaussians.harmonics, "b g c d_sh -> (b v) g c d_sh", v=v),
        #     repeat(gaussians.opacities, "b g -> (b v) g", v=v),
        # )
        # color = rearrange(color, "(b v) c h w -> b v c h w", b=b, v=v)
        gaussian_means = repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v)
        gaussian_scales = repeat(gaussians.scales, "b g xyz -> (b v) g xyz", v=v)
        gaussian_color_feats = repeat(gaussians.color_feats, "b g f -> (b v) g f", v=v)
        near = repeat(near, "b v -> (b v)", v=v)
        far = repeat(far, "b v -> (b v)", v=v)
        extrinsics = rearrange(extrinsics, "b v i j -> (b v) i j")

        if context_images is not None:
            context_images = repeat(
                context_images,
                "b v c h w -> (b n_depth) (v h w) c",
                n_depth=num_depth
            )
            dc_colors = repeat(context_images, "b g c -> (b v) g c", v=v)

        # Make sure everything is in a range where numerical issues don't appear.
        if self.cfg.scale_invariant:
            scale = 1 / near
            extrinsics = extrinsics.clone()
            extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
            # gaussian_covariances = gaussian_covariances * (scale[:, None, None, None] ** 2)
            gaussian_scales = gaussian_scales * scale[:, None, None]
            gaussian_means = gaussian_means * scale[:, None, None]
            near = near * scale
            far = far * scale

        ob_view = gaussian_means - extrinsics[..., :3, 3].unsqueeze(1)
        ob_dist = ob_view.norm(dim=-1, keepdim=True)
        ob_view = ob_view / ob_dist

        gaussian_color = self.color_mlp(
            torch.cat(
                (
                    gaussian_color_feats.reshape(-1, gaussian_color_feats.shape[-1]),
                    ob_view.reshape(-1, 3),
                    ob_dist.reshape(-1, 1),
                ),
                dim=-1
            )
        ) # + dc_colors.reshape(-1, 3)   # (B*V*G, 3)

        gaussian_color = rearrange(
            gaussian_color, 
            "(b v g) c -> (b v) g c", 
            b=b, v=v, g=gaussian_color_feats.shape[1]
        )

        render_pkg = render(
            extrinsics,
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            near,
            far,
            image_shape,
            repeat(self.background_color, "c -> (b v) c", b=b, v=v),
            gaussian_means,
            repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
            gaussian_scales,
            repeat(gaussians.rotations, "b g xyzw -> (b v) g xyzw", v=v),
            # repeat(gaussians.harmonics, "b g c d -> (b v) g c d", v=v),
            None,
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
            repeat(gaussians.mask, "b g -> (b v) g", v=v) if gaussians.mask is not None else None,
            precomp_color=gaussian_color,
            scale_invariant=self.cfg.scale_invariant,
            use_sh=True,
            kernel_size=0.0,
            subpixel_offset=None,
        )

        color = rearrange(render_pkg[:, :3], "(b v) c h w -> b v c h w", b=b, v=v)
        normal = rearrange(F.normalize(render_pkg[:, 3:6], p=2, dim=1), "(b v) c h w -> b v c h w", b=b, v=v)
        depth = rearrange(render_pkg[:, 6], "(b v) h w -> b v h w", b=b, v=v)
        accumulated_alpha = rearrange(render_pkg[:, 7], "(b v) h w -> b v h w", b=b, v=v)
        distortion_map = rearrange(render_pkg[:, 8], "(b v) h w -> b v h w", b=b, v=v)

        return DecoderOutput(
            color=color,
            depth=depth,
            normal=normal,
            distortion_map=distortion_map,
            accumulated_alpha=accumulated_alpha
        )

    def render_depth(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        mode: DepthRenderingMode = "depth",
    ) -> Float[Tensor, "batch view height width"]:
        b, v, _, _ = extrinsics.shape
        result = render_depth_cuda(
            rearrange(extrinsics, "b v i j -> (b v) i j"),
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            image_shape,
            repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
            repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
            mode=mode,
        )
        return rearrange(result, "(b v) h w -> b v h w", b=b, v=v)
