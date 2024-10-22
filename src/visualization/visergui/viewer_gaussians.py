from dataclasses import dataclass
from jaxtyping import Float
import torch
from torch import Tensor
from math import isqrt
import warnings

from src.model.types import Gaussians


@dataclass
class ViewerGaussians:
    means: Float[Tensor, "gaussian dim"]
    covariances: Float[Tensor, "gaussian dim dim"]
    harmonics: Float[Tensor, "gaussian 3 d_sh"]
    opacities: Float[Tensor, "gaussian"]
    rotations: Float[Tensor, "gaussian 4"]
    scales: Float[Tensor, "gaussian 3"]

    @property
    def sh_degree(self):
        return isqrt(self.harmonics.shape[-1]) - 1

    @property
    def max_sh_degree(self):
        return self.sh_degree

    def backup(self):
        # self._means = self.means.clone()
        # self._covariances = self.covariances.clone()
        # self._harmonics = self.harmonics.clone()
        # self._opacities = self.opacities.clone()
        # self._rotations = self.rotations.clone()
        # self._scales = self.scales.clone()
        warnings.warn("backup() method not implemented for memory reasons")

    def transfer_gaussians(self, new_gaussians: "Gaussians"):
        self.means = new_gaussians.means[0].clone().detach()
        self.covariances = new_gaussians.covariances[0].clone().detach()
        self.harmonics = new_gaussians.harmonics[0].clone().detach()
        self.opacities = new_gaussians.opacities[0].clone().detach()
        self.rotations = new_gaussians.rotations[0].clone().detach()
        self.scales = new_gaussians.scales[0].clone().detach()

    def transform_with_vectors(self, vectors: Float[Tensor, "batch gaussian 3"]) -> "ViewerGaussians":
        warnings.warn("transform_with_vectors() method not implemented for memory reasons")
    
    def select(self, mask: Tensor):
        # if self._opacity_origin is None:
        #     self._opacity_origin = torch.clone(self._opacity)  # make a backup
        # else:
        #     self._opacity = torch.clone(self._opacity_origin)

        # self._opacity[mask] = 0. inplace error!
        new_opacity = self.opacities.clone()
        new_opacity[mask] = 0. 
        self.opacities = new_opacity

    def delete_gaussians(self, mask: Tensor):
        gaussians_to_be_preserved = torch.bitwise_not(mask).to(self.means.device)
        self.means = self.means[gaussians_to_be_preserved]
        self.scales = self.scales[gaussians_to_be_preserved]
        self.rotations = self.rotations[gaussians_to_be_preserved]

        # if self._opacity_origin is not None:
        #     self._opacity = self._opacity_origin
        #     self._opacity_origin = None
        self.opacities = self.opacities[gaussians_to_be_preserved]

        self.harmonics = self.harmonics[gaussians_to_be_preserved]
        self.backup()