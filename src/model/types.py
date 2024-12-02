from dataclasses import dataclass
from pathlib import Path
from plyfile import PlyData, PlyElement

from jaxtyping import Float, Bool, UInt16
import torch
from torch import Tensor
import numpy as np
from src.dataset.camera_datasets.camera import Camera
from src.logging import cyan
from src.gof_binding.utils.general_utils import inverse_sigmoid


def construct_list_of_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attributes.append(f"f_dc_{i}")
    for i in range(num_rest):
        attributes.append(f"f_rest_{i}")
    attributes.append("opacity")
    for i in range(3):
        attributes.append(f"scale_{i}")
    for i in range(4):
        attributes.append(f"rot_{i}")
    return attributes


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    covariances: Float[Tensor, "batch gaussian dim dim"] | None
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"]
    opacities: Float[Tensor, "batch gaussian"]
    scales: Float[Tensor, "batch gaussian 3"]
    rotations: Float[Tensor, "batch gaussian 4"]
    probabilities: Float[Tensor, "batch gaussian distr"] | None
    mask: Bool[Tensor, "batch gaussian"] | None
    filter_3D: Float[Tensor, "batch gaussian"] | None
    view_ids: UInt16[Tensor, "batch gaussian"] | None

    @torch.no_grad()
    def compute_filter_3D(self, cameras: list[Camera]) -> Float[Tensor, "batch gaussian"]:
        print(cyan("Computing 3D filter..."))

        #TODO consider focal length and image width
        xyz = self.means[0]
        distance = torch.ones((xyz.shape[0]), device=xyz.device) * 100000.0
        valid_points = torch.zeros((xyz.shape[0]), device=xyz.device, dtype=torch.bool)
        
        # we should use the focal length of the highest resolution camera
        focal_length = 0.
        for camera in cameras:
            # # transform points to camera space
            # R = torch.tensor(camera.R, device=xyz.device, dtype=torch.float32)
            # T = torch.tensor(camera.T, device=xyz.device, dtype=torch.float32)
            #  # R is stored transposed due to 'glm' in CUDA code so we don't neet transopse here
            # xyz_cam = xyz @ R + T[None, :]

            # NOTE: Modified this part to use cam.view_transform instead of R & T
            # Just matrix multiplication, no need to decompose R and T
            xyz_cam = (
                camera.world_view_transform.T @ torch.cat(
                    [xyz, torch.ones((xyz.shape[0], 1), device=xyz.device)], dim=1
                ).T
            ).T[:, :3]

            # NOTE: Was not used
            # xyz_to_cam = torch.norm(xyz_cam, dim=1)
            
            # project to screen space
            valid_depth = xyz_cam[:, 2] > 0.2 # TODO remove hard coded value
            
            x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
            z = torch.clamp(z, min=0.001)

            focal_x = camera.intrinsics[0, 0] * camera.image_width
            focal_y = camera.intrinsics[1, 1] * camera.image_height
            
            x = x / z * focal_x + camera.image_width / 2.0
            y = y / z * focal_y + camera.image_height / 2.0
            
            # in_screen = torch.logical_and(torch.logical_and(x >= 0, x < camera.image_width), torch.logical_and(y >= 0, y < camera.image_height))
            
            # use similar tangent space filtering as in the paper
            in_screen = torch.logical_and(torch.logical_and(x >= -0.15 * camera.image_width, x <= camera.image_width * 1.15), torch.logical_and(y >= -0.15 * camera.image_height, y <= 1.15 * camera.image_height))
            
            valid = torch.logical_and(valid_depth, in_screen)
            
            # distance[valid] = torch.min(distance[valid], xyz_to_cam[valid])
            distance[valid] = torch.min(distance[valid], z[valid])
            valid_points = torch.logical_or(valid_points, valid)
            if focal_length < focal_x:
                focal_length = focal_x

        distance[~valid_points] = distance[valid_points].max()
        
        #TODO remove hard coded value
        #TODO box to gaussian transform
        filter_3D = (distance / focal_length * (0.2 ** 0.5)).unsqueeze(0)
        self.filter_3D = filter_3D

        return filter_3D

    @property
    def get_scaling_with_3D_filter(self):
        scales = torch.square(self.scales) + torch.square(self.filter_3D[..., None])
        return torch.sqrt(scales)

    @property
    def get_opacity_with_3D_filter(self):
        scales_square = torch.square(self.scales)
        det1 = scales_square.prod(dim=-1)
        
        scales_after_square = scales_square + torch.square(self.filter_3D[..., None])
        det2 = scales_after_square.prod(dim=-1)

        coeff = torch.sqrt(det1 / det2)
        return self.opacities * coeff

    @classmethod
    def load_ply(cls, max_sh_degree: int, path: Path, device: torch.device) -> "Gaussians":
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        try:
            filter_3D = np.asarray(plydata.elements[0]["filter_3D"])[..., np.newaxis]
            filter_3D = torch.tensor(filter_3D[..., 0], dtype=torch.float, device=device).unsqueeze(0)
        except ValueError:
            print("No filter_3D attribute found in the ply file. Setting it to None.")
            filter_3D = None

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))

        assert len(extra_f_names)==3*(max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (max_sh_degree + 1) ** 2 - 1)
        )

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # Apply the transformations required for valid attributes
        harmonics = torch.cat(
            [
                torch.tensor(features_dc, dtype=torch.float, device=device),
                torch.tensor(features_extra, dtype=torch.float, device=device),
            ],
            dim=-1
        )
        opacities = torch.sigmoid(
            torch.tensor(opacities, dtype=torch.float, device=device)[..., 0]
        )
        scales = torch.exp(
            torch.tensor(scales, dtype=torch.float, device=device)
        )
        rots = torch.nn.functional.normalize(
            torch.tensor(rots, dtype=torch.float, device=device)
        )

        print(f"Loaded {xyz.shape[0]} gaussians from {path}")

        return cls(
            means=torch.tensor(xyz, dtype=torch.float, device=device).unsqueeze(0),
            covariances=None,
            harmonics=harmonics.unsqueeze(0),
            opacities=opacities.unsqueeze(0),
            scales=scales.unsqueeze(0),
            rotations=rots.unsqueeze(0),
            probabilities=None,
            filter_3D=filter_3D,
            mask=None,
            view_ids=None
        )

    def export_ply(self, path: Path):
        means = self.means[0]
        scales = self.scales[0]
        rotations = self.rotations[0]
        opacities = self.opacities[0]
        harmonics = self.harmonics[0]

        # Since our axes are swizzled for the spherical harmonics, we only export the DC
        # band.
        harmonics_view_invariant = harmonics[..., 0]
        harmonics_view_variant = harmonics[..., 1:].flatten(start_dim=1)
        num_rest = harmonics_view_variant.shape[1]

        dtype_full = [(attribute, "f4") for attribute in construct_list_of_attributes(num_rest)]
        elements = np.empty(means.shape[0], dtype=dtype_full)
        attributes = (
            means.detach().cpu().numpy(),
            torch.zeros_like(means).detach().cpu().numpy(),
            harmonics_view_invariant.detach().cpu().contiguous().numpy(),
            harmonics_view_variant.detach().cpu().contiguous().numpy(),
            inverse_sigmoid(opacities[..., None]).detach().cpu().numpy(),
            scales.log().detach().cpu().numpy(),
            rotations.detach().cpu().numpy(),
        )
        attributes = np.concatenate(attributes, axis=1)
        elements[:] = list(map(tuple, attributes))
        path.parent.mkdir(exist_ok=True, parents=True)
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)

        print(
            cyan(f"Exported {means.shape[0]} gaussians to {path}")
        )

    def merge(self, new_gaussians: "Gaussians") -> "Gaussians":
        self.means = torch.cat([self.means, new_gaussians.means], dim=1)
        self.harmonics = torch.cat([self.harmonics, new_gaussians.harmonics], dim=1)
        self.opacities = torch.cat([self.opacities, new_gaussians.opacities], dim=1)
        self.scales = torch.cat([self.scales, new_gaussians.scales], dim=1)
        self.rotations = torch.cat([self.rotations, new_gaussians.rotations], dim=1)

    def subsample(self, indices: torch.Tensor) -> "Gaussians":
        return Gaussians(
            means=self.means[:, indices],
            covariances=self.covariances[:, indices] if self.covariances is not None else None,
            harmonics=self.harmonics[:, indices],
            opacities=self.opacities[:, indices],
            scales=self.scales[:, indices],
            rotations=self.rotations[:, indices],
            probabilities=None,
            mask=None,
            filter_3D=None,
            view_ids=None
        )

    def __len__(self) -> int:
        return self.means.shape[1]