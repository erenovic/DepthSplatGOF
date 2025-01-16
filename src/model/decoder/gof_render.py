#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from math import isqrt
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from einops import rearrange
from jaxtyping import Float, Bool
from typing import Dict
from torch import Tensor

from src.geometry.projection import get_fov, get_projection_matrix
from src.dataset.camera_datasets.camera import Camera
from src.model.types import Gaussians

def render(
    extrinsics: Float[Tensor, "batch 4 4"],
    intrinsics: Float[Tensor, "batch 3 3"],
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "batch 3"],
    gaussian_means: Float[Tensor, "batch gaussian 3"],
    gaussian_covariances: Float[Tensor, "batch gaussian 3 3"] | None,
    gaussian_scaling: Float[Tensor, "batch gaussian 3"],
    gaussian_rotation: Float[Tensor, "batch gaussian 4"],
    gaussian_sh_coefficients: Float[Tensor, "batch gaussian 3 d_sh"],
    gaussian_opacities: Float[Tensor, "batch gaussian"],
    gaussian_mask: Bool[Tensor, "batch gaussian"] | None,
    scale_invariant: bool,
    use_sh: bool = True,
    subpixel_offset: bool = None,
    kernel_size: float = 0.0,
    return_stats: bool = False,
) -> Tensor | Dict:
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    assert use_sh or gaussian_sh_coefficients.shape[-1] == 1

    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        scale = 1 / near
        extrinsics = extrinsics.clone()
        extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
        # gaussian_covariances = gaussian_covariances * (scale[:, None, None, None] ** 2)
        gaussian_scaling = gaussian_scaling * scale[:, None, None]
        gaussian_means = gaussian_means * scale[:, None, None]
        near = near * scale
        far = far * scale

    _, _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()

    b, _, _ = extrinsics.shape
    h, w = image_shape

    fov_x, fov_y = get_fov(intrinsics).unbind(dim=-1)
    tan_fov_x = (0.5 * fov_x).tan()
    tan_fov_y = (0.5 * fov_y).tan()

    projection_matrix = get_projection_matrix(near, far, fov_x, fov_y)
    projection_matrix = rearrange(projection_matrix, "b i j -> b j i")
    view_matrix = rearrange(extrinsics.inverse(), "b i j -> b j i")
    full_projection = view_matrix @ projection_matrix

    all_renderings = []
    # all_mean_gradients = torch.zeros_like(
    #     gaussian_means, requires_grad=True, device=gaussian_means.device
    # ) + 0

    for i in range(b):

        if gaussian_mask is not None:
            mask = (gaussian_mask[i].float() - gaussian_opacities[i]).detach() + gaussian_opacities[i]
            means = gaussian_means[i]
            # covariances = gaussian_covariances[i] * mask[..., None, None]
            scaling = gaussian_scaling[i] * mask[..., None]
            rotation = gaussian_rotation[i]
            sh_coefficients = shs[i]
            opacities = gaussian_opacities[i] * mask
        else:
            means = gaussian_means[i]
            # covariances = gaussian_covariances[i]
            scaling = gaussian_scaling[i]
            rotation = gaussian_rotation[i]
            sh_coefficients = shs[i]
            opacities = gaussian_opacities[i]

        # Set up a tensor for the gradients of the screen-space means.
        mean_gradients = torch.zeros_like(means, requires_grad=True, device=means.device) + 0
        try:
            mean_gradients.retain_grad()
        except Exception:
            # print("Could not retain grad for mean_gradients")
            pass

        if subpixel_offset is None:
            subpixel_offset = torch.zeros((int(image_shape[0]), int(image_shape[1]), 2), dtype=torch.float32, device=means.device)
        
        raster_settings = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tan_fov_x[i].item(),
            tanfovy=tan_fov_y[i].item(),
            near=0.2, far=far[i].item(),
            kernel_size=kernel_size,
            subpixel_offset=subpixel_offset,
            bg=background_color[i],
            scale_modifier=1.0,
            viewmatrix=view_matrix[i],
            projmatrix=full_projection[i],
            sh_degree=degree,
            campos=extrinsics[i, :3, 3],
            prefiltered=False,  # This matches the original usage.
            debug=False,
        )

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        row, col = torch.triu_indices(3, 3)

        # scales = pc.get_scaling_with_3D_filter

        # Rasterize visible Gaussians to image, obtain their radii (on screen). 
        rendered_image, radii = rasterizer(
            means3D=means,
            means2D=mean_gradients,
            shs=sh_coefficients,
            opacities=opacities[..., None],
            cov3D_precomp=None,
            view2gaussian_precomp=None,
            colors_precomp=None,
            scales=scaling,
            rotations=rotation,
        )
        
        all_renderings.append(rendered_image)
        # all_mean_gradients[i] = mean_gradients

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.

    if return_stats:
        return {
            "render": torch.stack(all_renderings),
            "viewspace_points": mean_gradients,
            # "viewspace_points_all": all_mean_gradients,
            "visibility_filter": radii > 0,
            "radii": radii
        }
    
    return torch.stack(all_renderings)


def integrate(
    points3D: Float[Tensor, "points 3"],
    view: Camera,
    gaussians: Gaussians,
    background_color: Float[Tensor, "3"],
    scale_invariant: bool,
    use_sh: bool = True,
    subpixel_offset: bool = None,
    kernel_size: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    integrate Gaussians to the points, we also render the image for visual comparison. 
    
    Background tensor (bg_color) must be on GPU!
    """
    assert use_sh or gaussians.harmonics.shape[-1] == 1

    if gaussians.mask is not None:
        gaussian_means = gaussians.means[0][gaussians.mask[0]]
        # gaussian_covariances = gaussians.covariances[0][gaussians.mask[0]]
        gaussian_scaling = gaussians.scales[0][gaussians.mask[0]]
        gaussian_rotation = gaussians.rotations[0][gaussians.mask[0]]
        gaussian_sh_coefficients = gaussians.harmonics[0][gaussians.mask[0]]
        gaussian_opacities = gaussians.opacities[0][gaussians.mask[0]]
    else:
        gaussian_means = gaussians.means[0]
        # gaussian_covariances = gaussians.covariances[0]
        gaussian_scaling = gaussians.scales[0]
        gaussian_rotation = gaussians.rotations[0]
        gaussian_sh_coefficients = gaussians.harmonics[0]
        gaussian_opacities = gaussians.opacities[0]

    image_shape = (view.image_height, view.image_width)
    extrinsics = view.extrinsics
    near = view.znear
    far = view.zfar
    view_matrix = view.world_view_transform
    full_projection_matrix = view.full_proj_transform
    camera_center = view.camera_center

    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        scale = 1 / view.znear
        extrinsics = extrinsics.clone()
        extrinsics[:3, 3] = extrinsics[:3, 3] * scale[None]
        # gaussian_covariances = gaussian_covariances * (scale[None, None] ** 2)
        gaussian_scaling = gaussian_scaling * scale[None, None]
        gaussian_means = gaussian_means * scale[None]
        near = near * scale
        far = far * scale

        camera_center = extrinsics[:3, 3]
        projection_matrix = get_projection_matrix(
            near, far, 
            torch.tensor([view.FoVx], device=near.device), 
            torch.tensor([view.FoVy], device=near.device)
        )[0]
        projection_matrix = rearrange(projection_matrix, "i j -> j i")
        view_matrix = rearrange(extrinsics.inverse(), "i j -> j i")
        full_projection_matrix = view_matrix @ projection_matrix

    _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "g xyz n -> g n xyz").contiguous()
    
    fov_x, fov_y = view.FoVx, view.FoVy
    tan_fov_x = math.tan(0.5 * fov_x)
    tan_fov_y = math.tan(0.5 * fov_y)

    # Set up a tensor for the gradients of the screen-space means.
    mean_gradients = torch.zeros_like(gaussian_means, requires_grad=True)
    try:
        mean_gradients.retain_grad()
    except Exception:
        pass

    if subpixel_offset is None:
        subpixel_offset = torch.zeros((int(image_shape[0]), int(image_shape[1]), 2), dtype=torch.float32, device=gaussian_means.device)
        
    raster_settings = GaussianRasterizationSettings(
        image_height=image_shape[0],
        image_width=image_shape[1],
        tanfovx=tan_fov_x,
        tanfovy=tan_fov_y,
        near=0.2, far=far,
        kernel_size=kernel_size,
        subpixel_offset=subpixel_offset,
        bg=background_color,
        scale_modifier=1.0,
        viewmatrix=view_matrix,
        projmatrix=full_projection_matrix,
        sh_degree=degree,
        campos=camera_center,
        prefiltered=False,  # This matches the original usage.
        debug=False,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # row, col = torch.triu_indices(3, 3)

    # scales = pc.get_scaling_with_3D_filter

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, alpha_integrated, color_integrated, radii = rasterizer.integrate(
        points3D=points3D,
        means3D=gaussian_means,
        means2D=mean_gradients,
        shs=shs,
        opacities=gaussian_opacities[..., None],
        cov3D_precomp=None,
        view2gaussian_precomp=None,
        colors_precomp=None,
        scales=gaussian_scaling,
        rotations=gaussian_rotation
        # cov3D_precomp=gaussian_covariances[i, :, row, col],
    )
    
    return (rendered_image, alpha_integrated, color_integrated)


def integrate_batch(
    points3D: Float[Tensor, "points 3"],
    batch: dict,
    view_index: int,
    gaussians: Gaussians,
    background_color: Float[Tensor, "3"],
    scale_invariant: bool,
    use_sh: bool = True,
    subpixel_offset: bool = None,
    kernel_size: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    integrate Gaussians to the points, we also render the image for visual comparison. 
    
    Background tensor (bg_color) must be on GPU!
    """
    assert use_sh or gaussians.harmonics.shape[-1] == 1

    if gaussians.mask is not None:
        gaussian_means = gaussians.means[0][gaussians.mask[0]]
        # gaussian_covariances = gaussians.covariances[0][gaussians.mask[0]]
        gaussian_scaling = gaussians.scales[0][gaussians.mask[0]]
        gaussian_rotation = gaussians.rotations[0][gaussians.mask[0]]
        gaussian_sh_coefficients = gaussians.harmonics[0][gaussians.mask[0]]
        gaussian_opacities = gaussians.opacities[0][gaussians.mask[0]]
    else:
        gaussian_means = gaussians.means[0]
        # gaussian_covariances = gaussians.covariances[0]
        gaussian_scaling = gaussians.scales[0]
        gaussian_rotation = gaussians.rotations[0]
        gaussian_sh_coefficients = gaussians.harmonics[0]
        gaussian_opacities = gaussians.opacities[0]

    views = batch["context"]
    image_shape = (views["image"].shape[-2], views["image"].shape[-1])
    intrinsics = views["intrinsics"][0, view_index]
    extrinsics = views["extrinsics"][0, view_index]
    near = views["near"][0, view_index]
    far = views["far"][0, view_index]
    fov_x, fov_y = get_fov(intrinsics.unsqueeze(0)).unbind(dim=-1)

    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        scale = 1 / near
        extrinsics = extrinsics.clone()
        extrinsics[:3, 3] = extrinsics[:3, 3] * scale[None]
        # gaussian_covariances = gaussian_covariances * (scale[None, None] ** 2)
        gaussian_scaling = gaussian_scaling * scale[None, None]
        gaussian_means = gaussian_means * scale[None]
        near = near * scale
        far = far * scale

    camera_center = extrinsics[:3, 3]

    projection_matrix = get_projection_matrix(near[None, ...], far[None, ...], fov_x, fov_y)[0]
    projection_matrix = rearrange(projection_matrix, "i j -> j i")
    view_matrix = rearrange(extrinsics.inverse(), "i j -> j i")
    full_projection_matrix = view_matrix @ projection_matrix

    _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "g xyz n -> g n xyz").contiguous()
    
    tan_fov_x = math.tan(0.5 * fov_x.item())
    tan_fov_y = math.tan(0.5 * fov_y.item())

    # Set up a tensor for the gradients of the screen-space means.
    mean_gradients = torch.zeros_like(gaussian_means, requires_grad=True)
    try:
        mean_gradients.retain_grad()
    except Exception:
        pass

    if subpixel_offset is None:
        subpixel_offset = torch.zeros((int(image_shape[0]), int(image_shape[1]), 2), dtype=torch.float32, device=gaussian_means.device)
        
    raster_settings = GaussianRasterizationSettings(
        image_height=image_shape[0],
        image_width=image_shape[1],
        tanfovx=tan_fov_x,
        tanfovy=tan_fov_y,
        near=0.2, far=far,
        kernel_size=kernel_size,
        subpixel_offset=subpixel_offset,
        bg=background_color,
        scale_modifier=1.0,
        viewmatrix=view_matrix,
        projmatrix=full_projection_matrix,
        sh_degree=degree,
        campos=camera_center,
        prefiltered=False,  # This matches the original usage.
        debug=False,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # row, col = torch.triu_indices(3, 3)

    # scales = pc.get_scaling_with_3D_filter

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, alpha_integrated, color_integrated, radii = rasterizer.integrate(
        points3D=points3D,
        means3D=gaussian_means,
        means2D=mean_gradients,
        shs=shs,
        opacities=gaussian_opacities[..., None],
        cov3D_precomp=None,
        view2gaussian_precomp=None,
        colors_precomp=None,
        scales=gaussian_scaling,
        rotations=gaussian_rotation
        # cov3D_precomp=gaussian_covariances[i, :, row, col],
    )
    
    return (rendered_image, alpha_integrated, color_integrated)