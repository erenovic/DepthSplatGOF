import torch
from torch import Tensor
from jaxtyping import Float
import os
from pathlib import Path
from os import makedirs
from tqdm import tqdm
import numpy as np
import trimesh

from src.dataset.camera import Camera
from tetranerf.utils.extension import cpp
from src.gof_binding.surfacing.utils.tetmesh import marching_tetrahedra
from src.model.decoder.gof_render import integrate
from src.gof_binding.surfacing.utils.general_utils import build_rotation
from src.model.types import Gaussians


@torch.no_grad()
def get_tetra_points(
    xyz: Float[Tensor, "gaussians 3"],
    rotation: Float[Tensor, "gaussians 4"],
    scale: Float[Tensor, "gaussians 3"],
    near: float,
    scale_invariant: bool,
):
    M = trimesh.creation.box()
    M.vertices *= 2

    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        _scale = 1 / near
        scale = scale * _scale
        xyz = xyz * _scale
    
    rots = build_rotation(rotation)
    # scale = self.get_scaling_with_3D_filter * 3. # TODO test
    scale = scale * 3.0
    # filter points with small opacity for bicycle scene
    # opacity = self.get_opacity_with_3D_filter
    # mask = (opacity > 0.1).squeeze(-1)
    # xyz = xyz[mask]
    # scale = scale[mask]
    # rots = rots[mask]
    
    vertices = M.vertices.T    
    vertices = torch.from_numpy(vertices).float().cuda().unsqueeze(0).repeat(xyz.shape[0], 1, 1)
    # scale vertices first
    vertices = vertices * scale.unsqueeze(-1)
    vertices = torch.bmm(rots, vertices).squeeze(-1) + xyz.unsqueeze(-1)
    vertices = vertices.permute(0, 2, 1).reshape(-1, 3).contiguous()
    # concat center points
    vertices = torch.cat([vertices, xyz], dim=0)
    
    # scale is not a good solution but use it for now
    scale = scale.max(dim=-1, keepdim=True)[0]
    scale_corner = scale.repeat(1, 8).reshape(-1, 1)
    vertices_scale = torch.cat([scale_corner, scale], dim=0)
    
    return vertices, vertices_scale


@torch.no_grad()
def evaluate_alpha(
    points: Float[Tensor, "points 3"], 
    views: list[Camera], 
    gaussians: Gaussians, 
    background: Float[Tensor, "3"], 
    scale_invariant: bool,
    kernel_size: float = 0.0, 
    return_color: bool = False,
):
    final_alpha = torch.ones((points.shape[0]), dtype=torch.float32, device="cuda")
    
    if return_color:
        final_color = torch.ones((points.shape[0], 3), dtype=torch.float32, device="cuda")
    
    with torch.no_grad():
        for _, view in enumerate(tqdm(views, desc="Rendering progress")):
            rendered_image, alpha_integrated, color_integrated = integrate(
                points, 
                view, 
                gaussians, 
                background, 
                scale_invariant=scale_invariant,
                use_sh=True,
                subpixel_offset=None,
                kernel_size=kernel_size
            )
            if return_color: 
                final_color = torch.where(
                    (alpha_integrated < final_alpha).reshape(-1, 1), 
                    color_integrated, 
                    final_color
                )
            final_alpha = torch.min(final_alpha, alpha_integrated)
            
        alpha = 1 - final_alpha

    if return_color:
        return alpha, final_color
    
    return alpha


@torch.no_grad()
def marching_tetrahedra_with_binary_search(
    render_path: Path, 
    views: list[Camera], 
    gaussians: Gaussians, 
    background: Float[Tensor, "3"],
    scale_invariant: bool,
    kernel_size: float = 0.0, 
    filter_mesh: bool = False, 
    texture_mesh: bool = False,
    n_binary_steps: int = 8
) -> Path:
    makedirs(render_path, exist_ok=True)
    
    # generate tetra points here
    points, points_scale = get_tetra_points(
        gaussians.means[0], 
        gaussians.rotations[0],
        gaussians.scales[0],
        near=views[0].znear.item(),
        scale_invariant=scale_invariant
    )

    # load cell if exists
    if os.path.exists(os.path.join(render_path, "cells.pt")):
        print("load existing cells")
        cells = torch.load(os.path.join(render_path, "cells.pt"))
    else:
        # create cell and save cells
        print("create cells and save")
        cells = cpp.triangulate(points)
        # we should filter the cell if it is larger than the gaussians
        torch.save(cells, os.path.join(render_path, "cells.pt"))
    
    # evaluate alpha
    alpha = evaluate_alpha(points, views, gaussians, background, scale_invariant, kernel_size)

    vertices = points.cuda()[None]
    tets = cells.cuda().long()

    def alpha_to_sdf(alpha):    
        sdf = alpha - 0.5
        sdf = sdf[None]
        return sdf
    
    sdf = alpha_to_sdf(alpha)
    
    torch.cuda.empty_cache()
    verts_list, scale_list, faces_list, _ = marching_tetrahedra(vertices, tets, sdf, points_scale[None])
    torch.cuda.empty_cache()

    end_points, end_sdf = verts_list[0]
    end_scales = scale_list[0]
    
    faces=faces_list[0].cpu().numpy()
    points = (end_points[:, 0, :] + end_points[:, 1, :]) / 2.
        
    left_points = end_points[:, 0, :]
    right_points = end_points[:, 1, :]
    left_sdf = end_sdf[:, 0, :]
    right_sdf = end_sdf[:, 1, :]
    left_scale = end_scales[:, 0, 0]
    right_scale = end_scales[:, 1, 0]
    distance = torch.norm(left_points - right_points, dim=-1)
    scale = left_scale + right_scale
    
    for step in range(n_binary_steps):
        print("binary search in step {}".format(step))
        mid_points = (left_points + right_points) / 2

        alpha = evaluate_alpha(mid_points, views, gaussians, background, scale_invariant, kernel_size)
        mid_sdf = alpha_to_sdf(alpha).squeeze().unsqueeze(-1)
        
        ind_low = ((mid_sdf < 0) & (left_sdf < 0)) | ((mid_sdf > 0) & (left_sdf > 0))

        left_sdf[ind_low] = mid_sdf[ind_low]
        right_sdf[~ind_low] = mid_sdf[~ind_low]
        left_points[ind_low.flatten()] = mid_points[ind_low.flatten()]
        right_points[~ind_low.flatten()] = mid_points[~ind_low.flatten()]
    
        points = (left_points + right_points) / 2
        if step not in [n_binary_steps-1]:
            continue
        
        if texture_mesh:
            _, color = evaluate_alpha(points, views, gaussians, background, scale_invariant, kernel_size, return_color=True)
            vertex_colors=(color.cpu().numpy() * 255).astype(np.uint8)
        else:
            vertex_colors=None

        mesh = trimesh.Trimesh(vertices=points.cpu().numpy(), faces=faces, vertex_colors=vertex_colors, process=False)
        
        # filter
        if filter_mesh:
            mask = (distance <= scale).cpu().numpy()
            face_mask = mask[faces].all(axis=1)
            mesh.update_vertices(mask)
            mesh.update_faces(face_mask)
        
        mesh_path = render_path / f"mesh_binary_search_{step}.ply"
        mesh.export(mesh_path)

    return mesh_path