from dataclasses import dataclass
from pathlib import Path
from plyfile import PlyData

from jaxtyping import Float, Bool
import torch
from torch import Tensor
import numpy as np


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    covariances: Float[Tensor, "batch gaussian dim dim"] | None
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"]
    opacities: Float[Tensor, "batch gaussian"]
    scales: Float[Tensor, "batch gaussian 3"]
    rotations: Float[Tensor, "batch gaussian 4"]
    mask: Bool[Tensor, "batch gaussian"] | None
    filter_3D: Float[Tensor, "batch gaussian"] | None

    @classmethod
    def load_ply(cls, max_sh_degree: int, path: Path, device: torch.device) -> "Gaussians":
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        filter_3D = np.asarray(plydata.elements[0]["filter_3D"])[..., np.newaxis]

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
        filter_3D = torch.tensor(filter_3D[..., 0], dtype=torch.float, device=device)

        return cls(
            means=torch.tensor(xyz, dtype=torch.float, device=device).unsqueeze(0),
            covariances=None,
            harmonics=harmonics.unsqueeze(0),
            opacities=opacities.unsqueeze(0),
            scales=scales.unsqueeze(0),
            rotations=rots.unsqueeze(0),
            filter_3D=filter_3D.unsqueeze(0),
            mask=None,
        )