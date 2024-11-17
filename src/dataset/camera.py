
import torch
import torch.nn as nn
import numpy as np
from einops import rearrange
from jaxtyping import Float
from torch import Tensor
from colorama import Fore

from src.geometry.projection import get_fov, get_projection_matrix
from src.visualization.camera_trajectory.wobble import generate_wobble_transformation
from src.visualization.camera_trajectory.interpolation import interpolate_extrinsics, interpolate_intrinsics


class Camera(nn.Module):
    """
    A camera class that stores the camera parameters and the image for Re10k dataset.

    Attributes:
        image_name:
        extrinsics: C2W matrix (4x4 torch.Tensor)
        intrinsics: K matrix (3x3 torch.Tensor)
        near: Near clipping plane distance
        far: Far clipping plane distance
        image: RGB image (3xHxW torch.Tensor)
        fov_x: Field of view in x direction
        fov_y: Field of view in y direction
        image_heigth: Height of the image
        image_width: Width of the image
        view_matrix: View matrix (4x4 torch.Tensor)
        full_projection_matrix: Full projection matrix (4x4 torch.Tensor)
        camera_center: Camera center (3 torch.Tensor)
    """
    def __init__(
            self, 
            colmap_id: str, 
            extrinsics: Float[Tensor, "4 4"], 
            intrinsics: Float[Tensor, "3 3"], 
            image: Float[Tensor, "3 h w"],
            raw_image_shape: tuple[int, int],
            image_name: str, 
            uid: int, 
            near: Float[Tensor, "1"],
            far: Float[Tensor, "1"],
            data_device: torch.device,
            gt_alpha_mask: Float[Tensor, "1 h w"] | None = None,
            trans=np.array([0.0, 0.0, 0.0]), 
            scale=1.0
        ):
        super(Camera, self).__init__()

        self.idx = -1
        self.uid = uid
        self.colmap_id = colmap_id
        self.image_name = image_name

        self.extrinsics = extrinsics   # C2W matrix! (not really extrinsics)
        self.intrinsics = intrinsics

        try:
            self.data_device = data_device
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.raw_image_shape = raw_image_shape

        self.original_image = image.clamp(0.0, 1.0)
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]

        if gt_alpha_mask is not None:
            # self.original_image *= gt_alpha_mask.to(self.data_device)
            self.gt_alpha_mask = gt_alpha_mask.to(self.data_device)
        else:
            # self.original_image *= torch.ones((1, self.image_height, self.image_width), device=self.data_device)
            self.gt_alpha_mask = None

        self.zfar = far
        self.znear = near

        self.trans = trans
        self.scale = scale

        fov_x, fov_y = get_fov(intrinsics.unsqueeze(0)).unbind(dim=-1)

        self.FoVx = fov_x.item()
        self.FoVy = fov_y.item()

        projection_matrix = get_projection_matrix(self.znear, self.zfar, fov_x, fov_y)
        projection_matrix = rearrange(projection_matrix, "b i j -> b j i")
        view_matrix = rearrange(extrinsics.inverse(), "i j -> j i")
        full_projection = (view_matrix.unsqueeze(0) @ projection_matrix)[0]

        self.camera_center = self.extrinsics[:3, 3]
        self.projection_matrix = projection_matrix[0].transpose(0, 1)
        self.world_view_transform = view_matrix
        self.full_proj_transform = full_projection


def generate_cam_params_for_wobble(t: Tensor, cam_a: Camera, cam_b: Camera):
    origin_a = cam_a.extrinsics[:3, 3]
    origin_b = cam_b.extrinsics[:3, 3]
    cam_a_extrinsics = cam_a.extrinsics
    cam_b_extrinsics = cam_b.extrinsics
    cam_a_intrinsics = cam_a.intrinsics
    cam_b_intrinsics = cam_b.intrinsics

    delta = (origin_a - origin_b).norm(dim=-1)
    
    tf = generate_wobble_transformation(
        radius=delta * 0.5,
        t=t,
        num_rotations=1,
        scale_radius_with_t=False,
    )

    extrinsics = interpolate_extrinsics(
        initial=cam_a_extrinsics,
        final=cam_b_extrinsics,
        t=(t - 2),
    )
    intrinsics = interpolate_intrinsics(
        initial=cam_a_intrinsics,
        final=cam_b_intrinsics,
        t=(t - 2),
    )
    return extrinsics @ tf, intrinsics


def get_intermediate_cameras(cam_a: Camera, cam_b: Camera, num_frames: int = 150, smooth: bool = False):
    t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=cam_a.data_device)
    if smooth: t = (torch.cos(torch.pi * (t + 1)) + 1) / 2
    
    extrinsics, intrinsics = generate_cam_params_for_wobble(t, cam_a, cam_b)
    extrinsics = extrinsics.squeeze(0)
    intrinsics = intrinsics.squeeze(0)

    cameras = [
        Camera(
            colmap_id=cam_a.colmap_id,
            image_name=f"{cam_a.image_name}_{index:04d}",
            uid=index,
            near=cam_a.znear,
            far=cam_a.zfar,
            data_device=cam_a.data_device,
            image=cam_a.original_image,     # These views have no ground truth image but we should never require images for mesh views
            extrinsics=extrinsics[index],
            intrinsics=intrinsics[index],
            gt_alpha_mask=None
        )
        for index in range(num_frames)
    ]
    return cameras


def patch_shim(cams: list[Camera], patch_size: int) -> list[Camera]:
    new_cams = []

    for cam in cams:
        _, h, w = cam.original_image.shape

        assert h % 2 == 0 and w % 2 == 0

        h_new = (h // patch_size) * patch_size
        row = (h - h_new) // 2
        w_new = (w // patch_size) * patch_size
        col = (w - w_new) // 2

        # Center-crop the image.
        new_original_image = cam.original_image[:, row : row + h_new, col : col + w_new]

        # Adjust the intrinsics to account for the cropping.
        new_intrinsics = cam.intrinsics.clone()
        new_intrinsics[0, 0] *= w / w_new
        new_intrinsics[1, 1] *= h / h_new

        new_cams.append(
            Camera(
                colmap_id=cam.colmap_id,
                image_name=cam.image_name,
                uid=cam.uid,
                near=cam.znear,
                far=cam.zfar,
                data_device=cam.data_device,
                raw_image_shape=cam.raw_image_shape,
                image=new_original_image,
                extrinsics=cam.extrinsics,
                intrinsics=new_intrinsics,
                gt_alpha_mask=cam.gt_alpha_mask
            )
        )
    
    return new_cams


def calculate_cameras_extent(cam_centers: Tensor):
    avg_cam_center = cam_centers.mean(dim=0, keepdim=True)
    dist = torch.norm(cam_centers - avg_cam_center, dim=-1, keepdim=True)
    diagonal = dist.max()

    center = avg_cam_center.flatten()
    radius = diagonal * 1.1

    translate = -center
    return translate, radius.item()