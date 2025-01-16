import torch
from torch import Tensor
import plotly.graph_objects as go
import numpy as np

from src.model.encoder.encoder_depthsplat import EncoderDepthSplat


@torch.no_grad()
def extract_fields(
    encoder: EncoderDepthSplat,
    bound_min: Tensor,
    bound_max: Tensor,
    resolution: int,
    device: torch.device
) -> np.ndarray:
    N = 64
    X = torch.linspace(bound_min[0], bound_max[0], resolution).split(N)
    Y = torch.linspace(bound_min[1], bound_max[1], resolution).split(N)
    Z = torch.linspace(bound_min[2], bound_max[2], resolution).split(N)

    U = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    
    with torch.no_grad():
        for xi, xs in enumerate(X):
            for yi, ys in enumerate(Y):
                for zi, zs in enumerate(Z):
                    xx, yy, zz = torch.meshgrid(xs, ys, zs)
                    pts = torch.cat(
                        [xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], 
                        dim=-1
                    ).to(device)

                    pts = pts.reshape(1, 1, 1, -1, 3)

                    # ! attention, the query function is different for extract geometry and fields
                    sdf, _, _ = encoder.feature_volume.get_sdf_from_feature_volume(pts)
                    sdf = sdf.reshape(len(xs), len(ys), len(zs)).detach().cpu().numpy()

                    U[
                        xi * N: xi * N + len(xs), 
                        yi * N: yi * N + len(ys), 
                        zi * N: zi * N + len(zs)
                    ] = -1 * sdf

                    # print(sdf.min(), sdf.max())
    
    return U