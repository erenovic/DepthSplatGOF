"""
Extract mesh using TSDF fusion

Code adapted from Gaussian Opacity Fields:
https://github.com/autonomousvision/gaussian-opacity-fields
"""

from pathlib import Path
import torch
import os
from os import makedirs
import random
from tqdm import tqdm
import numpy as np
import open3d as o3d
# import open3d.cpu.pybind.core as o3c
import math
        
from src.dataset.camera_datasets.camera import Camera
from src.logging import cyan
from jaxtyping import Float
from numpy import ndarray

from src.surfacing.tsdf_volume_utils import TSDFVolume, get_view_frustum, meshwrite


@torch.no_grad()
def tsdf_fusion(
    render_path: Path, 
    cam_poses: ndarray,
    cam_intrinsics: ndarray,
    depths: Float[ndarray, "views height width"],
    use_gpu: bool = True
) -> Path:
    makedirs(render_path, exist_ok=True)

    vol_bnds = np.zeros((3, 2))

    for id in range(len(depths)):
        # load the estimated depth of the reference view
        depth_im = depths[id]
        cam_intr = cam_intrinsics[id]
        cam_pose = cam_poses[id]

        # Compute camera view frustum and extend convex hull
        view_frust_pts = get_view_frustum(depth_im, cam_intr, cam_pose)
        vol_bnds[:, 0] = np.minimum(vol_bnds[:, 0], np.amin(view_frust_pts, axis=1))
        vol_bnds[:, 1] = np.maximum(vol_bnds[:, 1], np.amax(view_frust_pts, axis=1))

    tsdf_vol = TSDFVolume(vol_bnds, voxel_size=1.5, margin=3, use_gpu=use_gpu)

    for id in tqdm(range(len(depths)), desc="Rendering progress"):
        depth = depths[id]
        intrinsic = cam_intrinsics[id]
        extrinsic = cam_poses[id]

        color_image = None
         
        tsdf_vol.integrate(color_image, depth, intrinsic, extrinsic, obs_weight=1.0)

    verts, faces, norms, colors = tsdf_vol.get_mesh()
    meshwrite(str(render_path / "final_mesh.ply"), verts, faces, norms, colors)

    return render_path / "final_mesh.ply"