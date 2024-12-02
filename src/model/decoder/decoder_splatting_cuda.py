from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
import torch.nn.functional as F

from ...dataset import DatasetCfg
from ..types import Gaussians
from .cuda_splatting import DepthRenderingMode, render_depth_cuda
from .decoder import Decoder, DecoderOutput

from .gof_render import render
from src.dataset.camera_datasets.camera import Camera


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    scale_invariant: bool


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

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
    ) -> DecoderOutput:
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

        render_pkg = render(
            rearrange(extrinsics, "b v i j -> (b v) i j"),
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            image_shape,
            repeat(self.background_color, "c -> (b v) c", b=b, v=v),
            repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
            repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v) if gaussians.covariances is not None else None,
            repeat(gaussians.scales, "b g xyz -> (b v) g xyz", v=v),
            repeat(gaussians.rotations, "b g xyzw -> (b v) g xyzw", v=v),
            repeat(gaussians.harmonics, "b g c d -> (b v) g c d", v=v),
            repeat(gaussians.opacities, "b g -> (b v) g", v=v),
            repeat(gaussians.mask, "b g -> (b v) g", v=v) if gaussians.mask is not None else None,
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

    def render_from_cameras(self, gaussians: Gaussians, cameras: list[Camera]) -> DecoderOutput:
        extrinsics = torch.stack([camera.extrinsics for camera in cameras]).unsqueeze(0)
        intrinsics = torch.stack([camera.intrinsics for camera in cameras]).unsqueeze(0)
        nears = torch.stack([camera.znear for camera in cameras]).transpose(0, 1)
        fars = torch.stack([camera.zfar for camera in cameras]).transpose(0, 1)

        h, w = cameras[0].image_height, cameras[0].image_width

        decoder_output = self.forward(
            gaussians=gaussians,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            near=nears, far=fars,
            image_shape=(h, w),
            depth_mode=None
        )
        return decoder_output