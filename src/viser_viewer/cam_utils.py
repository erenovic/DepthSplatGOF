import torch
import numpy as np
import viser.transforms as vtf


def get_extrinsics(wxyz: np.ndarray, position: np.ndarray):
    R = vtf.SO3(wxyz=wxyz)
    R = R @ vtf.SO3.from_x_radians(np.pi)
    R = torch.tensor(R.as_matrix())

    pos = torch.tensor(position, dtype=torch.float64)
    c2w = torch.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = pos
    c2w[:3, 1:3] *= -1

    return c2w