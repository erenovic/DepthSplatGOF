
from . import _C

import torch
import warnings
from src.model.types import Gaussians


def create_hierarchy_and_merge(gaussians: Gaussians, depth: int) -> Gaussians:
    
    means = gaussians.means[0].contiguous()
    harmonics = gaussians.harmonics[0].contiguous()
    opacities = gaussians.opacities[0].contiguous()
    scales = gaussians.scales[0].contiguous()
    rotations = gaussians.rotations[0].contiguous()

    old_device = means.device

    if means.device.type == "cuda":
        # raise NotImplementedError("Hierarchy creation and merging is not implemented for CUDA")
        warnings.warn(
            "Hierarchy creation and merging is not implemented for CUDA. "
            "Transfering data to CPU."
        )
        means = means.cpu()
        harmonics = harmonics.cpu()
        opacities = opacities.cpu()
        scales = scales.cpu()
        rotations = rotations.cpu()

    outputs = _C.create_hierarchy_and_merge(
        means, harmonics, opacities, scales, rotations, depth
    )

    return Gaussians(
        means=outputs[0].unsqueeze(0).to(old_device),
        harmonics=outputs[1].unsqueeze(0).to(old_device),
        opacities=outputs[2].unsqueeze(0).to(old_device),
        covariances=None,
        scales=outputs[3].unsqueeze(0).to(old_device),
        rotations=outputs[4].unsqueeze(0).to(old_device),
        probabilities=None,
        mask=None,
        filter_3D=None,
        view_ids=None
    )