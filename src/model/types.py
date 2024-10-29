from dataclasses import dataclass

from jaxtyping import Float, Bool
from torch import Tensor


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    covariances: Float[Tensor, "batch gaussian dim dim"]
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"] | None
    opacities: Float[Tensor, "batch gaussian"]
    scales: Float[Tensor, "batch gaussian 3"]
    rotations: Float[Tensor, "batch gaussian 4"]
    mask: Bool[Tensor, "batch gaussian"] | None
    color_feats: Float[Tensor, "batch gaussian f"] | None
