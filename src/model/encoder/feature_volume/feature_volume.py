import torch
from pathlib import Path
from jaxtyping import Float
from torch import Tensor
from torch import nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np
from dataclasses import dataclass
import plotly.graph_objects as go
from spconv.pytorch import SparseConvTensor, SparseSequential, SubMConv3d, ToDense

from .sdf_network import LatentSDFLayer
from .sparse_net import SparseCostRegNet, ConvBnReLU


@dataclass
class FeatureVolumeCfg:
    vol_dims: list[int]
    vol_origin: list[float]
    voxel_size: float
    num_minimum_visible_views: int
    pos_enc_num_freqs: int
    transformation_scale: float
    sdf_network_bias: float
    sparse_regnet_d_out: int
    sdf_network_d_hidden: int
    sdf_network_n_layers: int
    sdf_activation: str
    sdf_network_geometric_init: bool

def generate_grid(n_vox, interval):
    """
    generate grid
    if 3D volume, grid[:,:,x,y,z]  = (x,y,z)
    :param n_vox:
    :param interval:
    :return:
    """
    with torch.no_grad():
        # Create voxel grid
        grid_range = [torch.arange(0, n_vox[axis], interval) for axis in range(3)]
        grid = torch.stack(torch.meshgrid(grid_range[0], grid_range[1], grid_range[2]))  # 3 dx dy dz
        # ! don't create tensor on gpu; imbalanced gpu memory in ddp mode
        grid = grid.type(torch.float32)  # 1 3 dx dy dz

    return grid


class FeatureVolume(nn.Module):
    def __init__(self, d_compress_in: int, cfg: FeatureVolumeCfg):
        super().__init__()

        self.voxel_size = cfg.voxel_size

        self.register_buffer("vol_dims", torch.tensor(cfg.vol_dims, dtype=torch.int32))
        self.register_buffer("vol_origin", torch.tensor(cfg.vol_origin, dtype=torch.float32))

        self.minimum_visible_views = cfg.num_minimum_visible_views

        self.transformation_scale = nn.Parameter(
            torch.tensor(cfg.transformation_scale), requires_grad=False
        )

        self.compress_layer = ConvBnReLU(
            d_compress_in, 16, 3, 1, 1,
        )

        # Should have 16 input features, can use a compress layer
        self.sparse_costreg_net = SparseCostRegNet(
            d_in=16*2, d_out=cfg.sparse_regnet_d_out
        )

        self.sdf_network = LatentSDFLayer(
            d_in=3,
            d_out=cfg.sdf_network_d_hidden+1,
            d_hidden=cfg.sdf_network_d_hidden,
            n_layers=cfg.sdf_network_n_layers,
            multires=cfg.pos_enc_num_freqs,
            bias=cfg.sdf_network_bias,
            geometric_init=cfg.sdf_network_geometric_init,
            weight_norm=True,
            activation=cfg.sdf_activation,
            d_conditional_feature=cfg.sparse_regnet_d_out
        )

        self.feature_volume: None | Tensor = None
        # self.feature_volume = nn.Parameter(
        #     torch.randn(
        #         (1, cfg.sparse_regnet_d_out, *cfg.vol_dims), 
        #         requires_grad=True
        #     ) / np.sqrt(cfg.sparse_regnet_d_out)
        # )

    def construct_3d_volume(
        self,
        features2D: Float[Tensor, "bv c h w"],
        cost_volume: Float[Tensor, "bv d h_down w_down"],
        intrinsics: Float[Tensor, "b v 3 3"],
        extrinsics: Float[Tensor, "b v 4 4"],
        img_shape: tuple[int, int],
    ):
        
        bs, v, _, _ = intrinsics.shape

        coords = generate_grid(self.vol_dims, 1)
        coords = coords.view(3, -1).to(intrinsics.device)  # [3, num_pts]

        feats = self.compress_layer(features2D)

        # Prepend a batch index to the flattened coordinates and repeat for each batch
        up_coords = []
        for b in range(bs):
            up_coords.append(
                torch.cat([torch.ones(1, coords.shape[-1]).to(coords.device) * b, coords])
            )
        up_coords = torch.cat(up_coords, dim=1).permute(1, 0).contiguous()

        # TODO: Backprojection is probably wrong now!
        multiview_feature_volume, multiview_volume_mask = self.backproject_features(
            coords=up_coords, 
            features2D=feats, 
            intrinsics=intrinsics, 
            extrinsics=extrinsics,
            img_shape=img_shape,
            return_only_mask=False
        )
        frustum_mask = torch.sum(multiview_volume_mask, dim=-1) > self.minimum_visible_views  # ! here should be large
        _up_coords = up_coords[frustum_mask]  # [num_pts_valid, 4]

        # multiview_feature_volume, multiview_volume_mask = self.backproject_features(
        #     coords=up_coords,
        #     features2D=features2D,
        #     intrinsics=intrinsics,
        #     extrinsics=extrinsics,
        #     img_shape=img_shape,
        #     return_only_mask=False
        # )
        # multiview_volume_features = rearrange(
        #     multiview_volume_features, 
        #     "(b n_pts) v c -> b n_pts, v c", b=bs
        # )
        # multiview_volume_mask = rearrange(
        #     multiview_volume_mask, 
        #     "(b n_pts) v -> b n_pts, v", b=bs
        # )

        # frustum_mask = torch.sum(frustum_mask, dim=-1) > minimum_visible_views  # ! here should be large
        # up_coords = up_coords[frustum_mask]  # [num_pts_valid, 4]

        # Aggregate features
        costvar_mean = self.aggregate_features(
            multiview_feature_volume[frustum_mask], 
            multiview_volume_mask[frustum_mask]
        )

        # directly use sparse tensor to avoid point2voxel operations
        sparse_feat = SparseConvTensor(
            features=costvar_mean, 
            indices=_up_coords.int(), 
            spatial_shape=list(self.vol_dims), 
            batch_size=bs
        )

        dense_feature_volume = self.sparse_costreg_net(sparse_feat)
        self.feature_volume = dense_feature_volume
        
        return multiview_volume_mask, up_coords

    def backproject_features(
        self, 
        coords: Float[Tensor, "num_pts 4"],
        features2D: Float[Tensor, "bv c h w"],
        intrinsics: Float[Tensor, "b n_views 3 3"],
        extrinsics: Float[Tensor, "b n_views 4 4"],
        img_shape: tuple[int, int],
        return_only_mask: bool
    ):
        device = features2D.device
        bs, n_views, _, _ = intrinsics.shape

        features2D = rearrange(features2D, "(bs v) c h w -> bs v c h w", bs=bs)

        _, _, c, h, w = features2D.shape

        feature_volume_all = torch.zeros(coords.shape[0], n_views, c).to(device)
        mask_volume_all = torch.zeros([coords.shape[0], n_views], dtype=torch.int32).to(device)

        for batch in range(bs):
            batch_ind = torch.nonzero(coords[:, 0] == batch).squeeze(1)
            coords_batch = coords[batch_ind][:, 1:]

            coords_batch = coords_batch.view(-1, 3)
            origin_batch = self.vol_origin.unsqueeze(0)
            feats_batch = features2D[batch]
            # proj_batch = KRcam[:, batch]

            # Get coordinates of the grid
            grid_batch = coords_batch * self.voxel_size + origin_batch.float()
            rs_grid = grid_batch.unsqueeze(0).expand(n_views, -1, -1)
            rs_grid = rs_grid.permute(0, 2, 1).contiguous()
            n_voxels = rs_grid.shape[-1]
            rs_grid = torch.cat([rs_grid, torch.ones([n_views, 1, n_voxels]).to(device)], dim=1)

            # Project grid
            # extrinsics: c2w, we take its inverse for w2c
            proj_batch = intrinsics[batch] @ extrinsics[batch].inverse()[:, :3]
            im_p = proj_batch @ rs_grid  # - transform world pts to image UV space
            im_x, im_y, im_z = im_p[:, 0], im_p[:, 1], im_p[:, 2]
            im_x = im_x / im_z
            im_y = im_y / im_z
            im_grid = torch.stack([2 * im_x - 1, 2 * im_y - 1], dim=-1)

            mask = (im_grid.abs() <= 1)
            mask = (mask.sum(dim=-1) == 2) & (im_z > 0)
            mask = mask.permute(1, 0).contiguous()  # [num_pts, nviews]
            
            # frustum_mask = mask.sum(dim=-1) > self.minimum_visible_views
            # plot_visibility_volume(
            #     grid_batch,
            #     frustum_mask,
            #     Path("visibility_mask_batch_{}.html".format(batch))
            # )

            mask_volume_all[batch_ind] = mask.to(torch.int32)

            if return_only_mask:
                continue 

            # feats_batch = feats_batch.view(n_views, c, h, w)
            im_grid = im_grid.view(n_views, 1, -1, 2)

            features = F.grid_sample(feats_batch, im_grid, padding_mode='zeros', align_corners=True)

            features = features.view(n_views, c, -1)
            features = features.permute(2, 0, 1).contiguous()  # [num_pts, nviews, c]

            feature_volume_all[batch_ind] = features

        return feature_volume_all, mask_volume_all

    def aggregate_features(self, multiview_features, multiview_masks):
        num_pts, n_views, C = multiview_features.shape

        counts = torch.sum(multiview_masks, dim=1, keepdim=False)  # [num_pts]

        assert torch.all(counts > 0)  # the point is visible for at least 1 view

        volume_sum = torch.sum(multiview_features, dim=1, keepdim=False)  # [num_pts, C]
        volume_sq_sum = torch.sum(multiview_features ** 2, dim=1, keepdim=False)
        del multiview_features

        counts = 1. / (counts + 1e-5)
        costvar = volume_sq_sum * counts[:, None] - (volume_sum * counts[:, None]) ** 2
        costvar_mean = torch.cat([costvar, volume_sum * counts[:, None]], dim=1)
        del volume_sum, volume_sq_sum, counts

        return costvar_mean
    
    def get_sdf_from_feature_volume(
        self, 
        positions: Float[Tensor, "b 1 1 n_pts 3"]
    ) -> tuple[Float[Tensor, "b n_pts 1"], Float[Tensor, "b n_pts c"], Float[Tensor, "b n_pts cv"]]:
        
        assert self.feature_volume is not None, "Feature volume is not constructed yet!"

        B = self.feature_volume.shape[0]
        N_PTS = positions.shape[-2]

        clamped_positions = positions.clamp(-1, 1)
        clamped_positions_ = clamped_positions.clone()
        clamped_positions = torch.flip(clamped_positions, dims=[-1])

        volume_features = grid_sample_3d(self.feature_volume, clamped_positions)

        volume_features = rearrange(
            volume_features,
            "b c x y n_pts -> b (n_pts x y) c"
        )

        B, N_PTS, C = volume_features.shape
        
        sdf_result = self.sdf_network(
            clamped_positions_.reshape(-1, 3),
            volume_features.reshape(-1, C),                        
        )

        sdf_values = sdf_result[..., :1].view(B, N_PTS, 1)
        sdf_features = sdf_result[..., 1:].view(B, N_PTS, -1)
        return sdf_values, sdf_features, volume_features

    def get_opacities_from_feature_volume(
        self, 
        positions: Float[Tensor, "b 1 1 n_pts 3"]
    ) -> tuple[Float[Tensor, "b n_pts 1"], Float[Tensor, "b n_pts 1"], Float[Tensor, "b n_pts c"]]:
        sdf_values, features, _ = self.get_sdf_from_feature_volume(positions)
        opacities = torch.exp(
            - self.transformation_scale * (sdf_values ** 2)
        )
        return opacities, sdf_values, features

    def get_gradients(
        self,
        positions: Float[Tensor, "b 1 1 n_pts 3"],
    ) -> Float[Tensor, "b n_pts 3"]:
        B = self.feature_volume.shape[0]
        N_PTS = positions.shape[-2]

        positions.requires_grad_(True)

        # B, N_PTS, C = volume_features.shape

        sdf_values = self.get_sdf_from_feature_volume(positions)[0]
        d_output = torch.ones_like(sdf_values, requires_grad=False, device=sdf_values.device)

        gradients = torch.autograd.grad(
            outputs=sdf_values,
            inputs=positions,
            grad_outputs=d_output,
            create_graph=True,
            retain_graph=True,
            only_inputs=True)[0]
        return gradients.view(B, N_PTS, 3)


# - checked for correctness
def grid_sample_3d(volume, optical):
    """
    bilinear sampling cannot guarantee continuous first-order gradient
    mimic pytorch grid_sample function
    The 8 corner points of a volume noted as: 4 points (front view); 4 points (back view)
    fnw (front north west) point
    bse (back south east) point
    :param volume: [B, C, X, Y, Z]
    :param optical: [B, x, y, z, 3]
    :return:
    """
    N, C, ID, IH, IW = volume.shape
    _, D, H, W, _ = optical.shape

    ix = optical[..., 0]
    iy = optical[..., 1]
    iz = optical[..., 2]

    ix = ((ix + 1) / 2) * (IW - 1)
    iy = ((iy + 1) / 2) * (IH - 1)
    iz = ((iz + 1) / 2) * (ID - 1)

    mask_x = (ix > 0) & (ix < IW)
    mask_y = (iy > 0) & (iy < IH)
    mask_z = (iz > 0) & (iz < ID)

    mask = mask_x & mask_y & mask_z  # [B, x, y, z]
    mask = mask[:, None, :, :, :].repeat(1, C, 1, 1, 1)  # [B, C, x, y, z]

    with torch.no_grad():
        # back north west
        ix_bnw = torch.floor(ix)
        iy_bnw = torch.floor(iy)
        iz_bnw = torch.floor(iz)

        ix_bne = ix_bnw + 1
        iy_bne = iy_bnw
        iz_bne = iz_bnw

        ix_bsw = ix_bnw
        iy_bsw = iy_bnw + 1
        iz_bsw = iz_bnw

        ix_bse = ix_bnw + 1
        iy_bse = iy_bnw + 1
        iz_bse = iz_bnw

        # front view
        ix_fnw = ix_bnw
        iy_fnw = iy_bnw
        iz_fnw = iz_bnw + 1

        ix_fne = ix_bnw + 1
        iy_fne = iy_bnw
        iz_fne = iz_bnw + 1

        ix_fsw = ix_bnw
        iy_fsw = iy_bnw + 1
        iz_fsw = iz_bnw + 1

        ix_fse = ix_bnw + 1
        iy_fse = iy_bnw + 1
        iz_fse = iz_bnw + 1

    # back view
    bnw = (ix_fse - ix) * (iy_fse - iy) * (iz_fse - iz)  # smaller volume, larger weight
    bne = (ix - ix_fsw) * (iy_fsw - iy) * (iz_fsw - iz)
    bsw = (ix_fne - ix) * (iy - iy_fne) * (iz_fne - iz)
    bse = (ix - ix_fnw) * (iy - iy_fnw) * (iz_fnw - iz)

    # front view
    fnw = (ix_bse - ix) * (iy_bse - iy) * (iz - iz_bse)  # smaller volume, larger weight
    fne = (ix - ix_bsw) * (iy_bsw - iy) * (iz - iz_bsw)
    fsw = (ix_bne - ix) * (iy - iy_bne) * (iz - iz_bne)
    fse = (ix - ix_bnw) * (iy - iy_bnw) * (iz - iz_bnw)

    with torch.no_grad():
        # back view
        torch.clamp(ix_bnw, 0, IW - 1, out=ix_bnw)
        torch.clamp(iy_bnw, 0, IH - 1, out=iy_bnw)
        torch.clamp(iz_bnw, 0, ID - 1, out=iz_bnw)

        torch.clamp(ix_bne, 0, IW - 1, out=ix_bne)
        torch.clamp(iy_bne, 0, IH - 1, out=iy_bne)
        torch.clamp(iz_bne, 0, ID - 1, out=iz_bne)

        torch.clamp(ix_bsw, 0, IW - 1, out=ix_bsw)
        torch.clamp(iy_bsw, 0, IH - 1, out=iy_bsw)
        torch.clamp(iz_bsw, 0, ID - 1, out=iz_bsw)

        torch.clamp(ix_bse, 0, IW - 1, out=ix_bse)
        torch.clamp(iy_bse, 0, IH - 1, out=iy_bse)
        torch.clamp(iz_bse, 0, ID - 1, out=iz_bse)

        # front view
        torch.clamp(ix_fnw, 0, IW - 1, out=ix_fnw)
        torch.clamp(iy_fnw, 0, IH - 1, out=iy_fnw)
        torch.clamp(iz_fnw, 0, ID - 1, out=iz_fnw)

        torch.clamp(ix_fne, 0, IW - 1, out=ix_fne)
        torch.clamp(iy_fne, 0, IH - 1, out=iy_fne)
        torch.clamp(iz_fne, 0, ID - 1, out=iz_fne)

        torch.clamp(ix_fsw, 0, IW - 1, out=ix_fsw)
        torch.clamp(iy_fsw, 0, IH - 1, out=iy_fsw)
        torch.clamp(iz_fsw, 0, ID - 1, out=iz_fsw)

        torch.clamp(ix_fse, 0, IW - 1, out=ix_fse)
        torch.clamp(iy_fse, 0, IH - 1, out=iy_fse)
        torch.clamp(iz_fse, 0, ID - 1, out=iz_fse)

    # xxx = volume[:, :, iz_bnw.long(), iy_bnw.long(), ix_bnw.long()]
    volume = volume.view(N, C, ID * IH * IW)
    # yyy = volume[:, :, (iz_bnw * ID + iy_bnw * IW + ix_bnw).long()]

    # back view
    bnw_val = torch.gather(volume, 2,
                           (iz_bnw * ID ** 2 + iy_bnw * IW + ix_bnw).long().view(N, 1, D * H * W).repeat(1, C, 1))
    bne_val = torch.gather(volume, 2,
                           (iz_bne * ID ** 2 + iy_bne * IW + ix_bne).long().view(N, 1, D * H * W).repeat(1, C, 1))
    bsw_val = torch.gather(volume, 2,
                           (iz_bsw * ID ** 2 + iy_bsw * IW + ix_bsw).long().view(N, 1, D * H * W).repeat(1, C, 1))
    bse_val = torch.gather(volume, 2,
                           (iz_bse * ID ** 2 + iy_bse * IW + ix_bse).long().view(N, 1, D * H * W).repeat(1, C, 1))

    # front view
    fnw_val = torch.gather(volume, 2,
                           (iz_fnw * ID ** 2 + iy_fnw * IW + ix_fnw).long().view(N, 1, D * H * W).repeat(1, C, 1))
    fne_val = torch.gather(volume, 2,
                           (iz_fne * ID ** 2 + iy_fne * IW + ix_fne).long().view(N, 1, D * H * W).repeat(1, C, 1))
    fsw_val = torch.gather(volume, 2,
                           (iz_fsw * ID ** 2 + iy_fsw * IW + ix_fsw).long().view(N, 1, D * H * W).repeat(1, C, 1))
    fse_val = torch.gather(volume, 2,
                           (iz_fse * ID ** 2 + iy_fse * IW + ix_fse).long().view(N, 1, D * H * W).repeat(1, C, 1))

    out_val = (
        # back
            bnw_val.view(N, C, D, H, W) * bnw.view(N, 1, D, H, W) +
            bne_val.view(N, C, D, H, W) * bne.view(N, 1, D, H, W) +
            bsw_val.view(N, C, D, H, W) * bsw.view(N, 1, D, H, W) +
            bse_val.view(N, C, D, H, W) * bse.view(N, 1, D, H, W) +
            # front
            fnw_val.view(N, C, D, H, W) * fnw.view(N, 1, D, H, W) +
            fne_val.view(N, C, D, H, W) * fne.view(N, 1, D, H, W) +
            fsw_val.view(N, C, D, H, W) * fsw.view(N, 1, D, H, W) +
            fse_val.view(N, C, D, H, W) * fse.view(N, 1, D, H, W)

    )

    # * zero padding
    out_val = torch.where(mask, out_val, torch.zeros_like(out_val).float().to(out_val.device))

    return out_val


def plot_sdf_volume(U, path: Path):
    # Subsample by taking every 9th point
    subsample_factor = 18
    U_subsampled = U[::subsample_factor, ::subsample_factor, ::subsample_factor]

    resolution = U_subsampled.shape[0]

    # Create a grid of coordinates corresponding to U_subsampled
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    z = np.linspace(-1, 1, resolution)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Flatten the grid and SDF values
    points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
    values = U_subsampled.ravel()

    # Separate positive and negative values for coloring
    colors = np.where(values > 0, 'blue', 'red')

    # Create a scatter plot
    fig = go.Figure()

    # Add points to the scatter plot
    fig.add_trace(go.Scatter3d(
        x=points[:, 0],  # X coordinates
        y=points[:, 1],  # Y coordinates
        z=points[:, 2],  # Z coordinates
        mode='markers',
        marker=dict(
            size=10,
            color=colors,  # Use color array for signs
            opacity=0.2
        )
    ))

    # Customize the layout
    fig.update_layout(
        title="Signed Distance Function Visualization",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z"
        )
    )

    # Save or display
    fig.write_html(str(path))  # Save to an HTML file
    # print(f"Plot saved as {s}")


def plot_visibility_volume(coordinates: Tensor, frustum_mask: Tensor, path: Path):
    # Filter coordinates using the mask
    filtered_coordinates = coordinates[frustum_mask]

    # Convert to numpy for Plotly
    filtered_coordinates_np = filtered_coordinates.cpu().numpy()[::18]  # Subsample by taking every 18th point

    # Create a 3D scatter plot
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=filtered_coordinates_np[:, 0],  # X-coordinates
                y=filtered_coordinates_np[:, 1],  # Y-coordinates
                z=filtered_coordinates_np[:, 2],  # Z-coordinates
                mode='markers',
                marker=dict(
                    size=1,
                    color='blue',  # You can also map a scalar for color
                    opacity=0.2
                )
            )
        ]
    )

    # Customize layout
    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
        ),
        title="Filtered Points Visualization",
    )

    # Save or display
    fig.write_html(str(path))  # Save to an HTML file
    # print(f"Visibility mask plot saved as {title}")