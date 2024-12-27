import torch
from torch import Tensor
from jaxtyping import Float, UInt16
import os
from pathlib import Path
from os import makedirs
from tqdm import tqdm
import numpy as np
import trimesh
from einops import einsum, rearrange
import open3d as o3d

from src.dataset.camera_datasets.camera import Camera
from tetranerf.utils.extension import cpp
from src.surfacing.utils.tetmesh import marching_tetrahedra
from src.model.decoder.gof_render import integrate_batch as integrate
from src.gof_binding.utils.general_utils import build_rotation
from src.model.types import Gaussians
from src.logging import cyan


def get_frustum_mask(
    points: Tensor, 
    view_ids: Tensor | None, 
    context: dict, 
    near: Tensor, far: Tensor
):
    assert len(context["intrinsics"]) == 1, "Only single batch input supported"
    H, W = context["image"].shape[-2:]
    intrinsics = context["intrinsics"][0]

    view_matrices = context["extrinsics"][0].inverse()

    ones = torch.ones_like(points[:, 0]).unsqueeze(-1)
    # homo_points: (N, 4)
    homo_points = torch.cat([points, ones], dim=-1)

    # uv_points: (n_view, N, 4, 4)
    # Apply batch matrix multiplication to get uv_points for all cameras
    view_points = einsum(view_matrices, homo_points, "n_view b c, N c -> n_view N b")
    view_points = view_points[:, :, :3]

    uv_points = einsum(intrinsics, view_points, "n_view b c, n_view N c -> n_view N b")

    # If view_ids provided, only apply filtering to points from their respective views
    if view_ids is not None:
        idx_tensor = view_ids.expand(-1, uv_points.shape[-1])
        uv_points = torch.gather(
            uv_points, dim=0, index=idx_tensor[None, ...].type(torch.int64)
        )
        view_points = torch.gather(
            view_points, dim=0, index=idx_tensor[None, ...].type(torch.int64)
        )
        near = near.min(dim=-1, keepdim=True)
        far = far.max(dim=-1, keepdim=True)

    # Apply near-far culling
    depth = view_points[:, :, -1]
    cull_near_fars = (depth >= near.transpose(0, 1)) & (depth <= far.transpose(0, 1))

    z = uv_points[:, :, -1:]

    uv_points = uv_points[:, :, :2] / z
    u, v = uv_points[:, :, 0], uv_points[:, :, 1]

    # Apply frustum mask
    mask = torch.any(cull_near_fars & (u >= 0) & (u < 1) & (v >= 0) & (v < 1), dim=0)
    return mask
    

@torch.no_grad()
def get_tetra_points(
    xyz: Float[Tensor, "gaussians 3"],
    rotation: Float[Tensor, "gaussians 4"],
    scale: Float[Tensor, "gaussians 3"],
    view_ids: UInt16[Tensor, "gaussians"] | None,
    near: Float[Tensor, "1 3"],
    far: Float[Tensor, "1 3"],
    context: dict,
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

    if view_ids is not None:
        view_ids = view_ids.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, M.vertices.T.shape[-1] + 1)
        view_ids = view_ids.permute(0, 2, 1).reshape(-1, 1).contiguous()
    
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

    # Mask out vertices outside of context views
    vertex_mask = get_frustum_mask(vertices, view_ids, context, near, far)
    # vertex_mask = torch.ones(vertices.shape[0], dtype=torch.bool, device="cuda")
    return vertices[vertex_mask], vertices_scale[vertex_mask]


@torch.no_grad()
def evaluate_alpha(
    points: Float[Tensor, "points 3"], 
    batch: dict, 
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
        num_views = batch["context"]["extrinsics"].shape[1]

        for view_id in tqdm(range(num_views), desc="Rendering progress"):
            rendered_image, alpha_integrated, color_integrated = integrate(
                points, 
                batch, 
                view_id,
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
    batch,
    gaussians: Gaussians, 
    background: Float[Tensor, "3"],
    scale_invariant: bool,
    kernel_size: float = 0.0, 
    filter_mesh: bool = False, 
    texture_mesh: bool = False,
    n_binary_steps: int = 8
) -> Path:
    makedirs(render_path, exist_ok=True)

    near = batch["context"]["near"]
    far = batch["context"]["far"]
    
    # generate tetra points here
    points, points_scale = get_tetra_points(
        gaussians.means[0], 
        gaussians.rotations[0],
        gaussians.scales[0],
        # gaussians.view_ids[0] if gaussians.view_ids is not None else None,
        view_ids=None,
        near=near,
        far=far,
        context=batch["context"],
        scale_invariant=scale_invariant,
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
    alpha = evaluate_alpha(points, batch, gaussians, background, scale_invariant, kernel_size)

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
        mid_points = (left_points + right_points) / 2

        alpha = evaluate_alpha(mid_points, batch, gaussians, background, scale_invariant, kernel_size)
        mid_sdf = alpha_to_sdf(alpha).squeeze().unsqueeze(-1)
        
        ind_low = ((mid_sdf < 0) & (left_sdf < 0)) | ((mid_sdf > 0) & (left_sdf > 0))

        left_sdf[ind_low] = mid_sdf[ind_low]
        right_sdf[~ind_low] = mid_sdf[~ind_low]
        left_points[ind_low.flatten()] = mid_points[ind_low.flatten()]
        right_points[~ind_low.flatten()] = mid_points[~ind_low.flatten()]
    
        points = (left_points + right_points) / 2

        print("Binary search in step {}, number of points: {}".format(step, points.shape[0]))

        if step not in [n_binary_steps-1]:
            continue
        
        if texture_mesh:
            _, color = evaluate_alpha(points, batch, gaussians, background, scale_invariant, kernel_size, return_color=True)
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


def subsample_mesh(mesh_path: Path, subsample_ratio: float):
    # NOTE: Temporary solution: Subsample meshes to have fewer faces, required for
    # mesh cleaning with frustum
    estimated_mesh: o3d.geometry.TriangleMesh = o3d.io.read_triangle_mesh(str(mesh_path))
    num_faces = np.asarray(estimated_mesh.triangles).shape[0]
    # Subsample number of faces to have a similar number of faces to training config
    tgt_number_of_triangles = int(num_faces * subsample_ratio)
    print(cyan(f"Reducing number of faces from {num_faces} to {tgt_number_of_triangles}"))

    reduced_mesh = estimated_mesh.simplify_quadric_decimation(
        target_number_of_triangles=tgt_number_of_triangles
    )
    # Save reduced_mesh to temp and load back as trimesh
    temp_path = "/tmp/reduced_mesh.ply"
    o3d.io.write_triangle_mesh(temp_path, reduced_mesh)

    return Path(temp_path)


def rescale_and_transform_vertices(
    vertices: np.ndarray, scale_matrix: np.ndarray, transform_matrix: np.ndarray
):
    """
    The conversion of data from MVS dataset scales the extrinsics matrix with scale_matrix.
    Now we revert this scaling effect on vertices.
    """
    # vertices = torch.tensor(vertices, dtype=torch.float32).to(scale_matrix.device)
    vertices = vertices * scale_matrix[0, 0] + scale_matrix[:3, 3][None]

    vertices_homo = np.concatenate([vertices, np.ones_like(vertices[:, :1])], axis=1)
    vertices = np.matmul(transform_matrix, vertices_homo[:, :, None])[:, :3, 0]
    return vertices