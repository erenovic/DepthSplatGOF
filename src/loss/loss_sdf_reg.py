from dataclasses import dataclass

import torch
from jaxtyping import Float
from typing import Callable
from torch import Tensor
from einops import repeat, rearrange
from torch.nn import functional as F

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss
from src.geometry.projection import get_world_rays, sample_image_grid
from src.model.encoder.feature_volume.feature_volume import FeatureVolume


@dataclass
class LossSDFRegularizationCfg:
    near_surface_weight: float
    far_surface_weight: float
    sparse_weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool
    truncation_threshold: float
    tau: float
    
    
@dataclass
class LossSDFRegularizationCfgWrapper:
    sdf_regularization: LossSDFRegularizationCfg


class LossSDFRegularization(
    Loss[LossSDFRegularizationCfg, LossSDFRegularizationCfgWrapper]
):  
    def loss_weight(self, global_step: int) -> float:
        max_weight = self.cfg.weight

        if self.cfg.warmup_steps:
            warmup_steps = self.cfg.warmup_steps
            scale = min(1.0, float(global_step - self.cfg.apply_after_step) / warmup_steps)
        else:
            scale = 1.0
    
        return max_weight * scale
    
    def forward(
        self,
        prediction: DecoderOutput,
        depth_probs: Float[Tensor, "BV D H W"],
        feature_volume: FeatureVolume,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=depth_probs.device)
        
        # if self.cfg.has_weight_schedule:
        #     weight = self.loss_weight(global_step)
        # else:
        #     weight = self.cfg.weight

        # Sample pixels from the context views
        B, V, _, H, W = batch["context"]["image"].shape
        extr = batch["context"]["extrinsics"]
        intr = batch["context"]["intrinsics"]
        n_rays = 1000
        n_near_samples_per_ray = 11
        n_far_samples_per_ray = 64
        n_samples_per_ray = n_near_samples_per_ray + n_far_samples_per_ray

        with torch.no_grad():
            xy, _ = sample_image_grid((H, W), device=intr.device)
            flat_xy = xy.view(-1, 2)

            # Sample indices for each batch and view
            shuffled_indices = torch.randint(0, (H * W), (B, V, n_rays), device=intr.device)
            sampled_coords = flat_xy[shuffled_indices]
        
            origins, directions = get_world_rays(
                sampled_coords, 
                intrinsics=repeat(intr, "b v i j -> b v n_rays i j", n_rays=n_rays),
                extrinsics=repeat(extr, "b v i j -> b v n_rays i j", n_rays=n_rays)
            )   # (B, V, N, 3), (B, V, N, 3)

            # # Sample depth values along the rays according to depth_probs
            # min_depth = 1. / batch["context"]["far"]    # disparity, naming matches unimatch
            # max_depth = 1. / batch["context"]["near"]

            # D = depth_probs.shape[1]
            # disp_values = torch.linspace(0, 1, D, device=depth_probs.device)  # Shape: (D,)
            # disp_values = disp_values.view(1, 1, D)
            # disp_values = (
            #     min_depth.unsqueeze(-1) + 
            #     disp_values * (max_depth - min_depth).unsqueeze(2)
            # ).view(-1, D).unsqueeze(-1).repeat(1, 1, n_rays)   # Shape: (BV, D, R) !!! Disparity, not depth!

            # # Sample random depths along the rays
            # random_indices = torch.randint(
            #     low=0, high=disp_values.shape[1],  # Depth dimension
            #     size=(B * V, n_rays, n_far_samples_per_ray),  # Same shape as the number of samples
            #     device=disp_values.device
            # )
            # # Gather random depth values
            # random_disp_samples = torch.gather(
            #     disp_values,  # Expand to match dimensions
            #     dim=1,  # Depth dimension
            #     index=random_indices  # Indexing along depth
            # )

        # Sample depth values as a Gaussian distribution around the predicted depth
        pred_depth = prediction.depth   # Shape: (B, V, H, W)
        sampled_pred_depths = torch.gather(
            pred_depth.view(B, V, -1), dim=-1, index=shuffled_indices
        )
        depth_samples = torch.normal(
            mean=sampled_pred_depths.unsqueeze(-1).repeat(1, 1, 1, n_samples_per_ray),
            std=0.1
        )   # Shape: (B, V, N, S)
        sampled_points = origins.unsqueeze(-2) + directions.unsqueeze(-2) * depth_samples.unsqueeze(-1)
        
        # Surface inside is negative, outside is positive
        pseudo_gt_sdf = sampled_pred_depths.unsqueeze(-1) - depth_samples

        # interp_depth_probs = rearrange(
        #     F.interpolate(depth_probs, (H, W), mode="bilinear", align_corners=False), 
        #     "(b v) d h w -> b v d h w", b=B, v=V
        # )
        # flat_depth_probs = interp_depth_probs.view(B, V, D, -1)
        # sampled_depth_probs = torch.gather(
        #     flat_depth_probs, dim=-1, index=shuffled_indices.unsqueeze(2).expand(-1, -1, D, -1)
        # ).view(B*V, D, n_rays)

        # disp_samples, disp_probs = sample_pdf(
        #     in_bins=disp_values,
        #     in_weights=sampled_depth_probs,
        #     n_samples=n_near_samples_per_ray,
        # )
        # disp_samples = disp_samples.permute(0, 2, 1)  # Shape: (BV, R, S)

        # disp_samples = torch.cat([disp_samples, random_disp_samples], dim=-1)
        # depth_samples = 1. / disp_samples.view(B, V, n_rays, n_samples_per_ray)

        # depth_probs = disp_probs.permute(0, 2, 1).view(B, V, n_rays, n_samples_per_ray)

        # sampled_points = origins.unsqueeze(-2) + directions.unsqueeze(-2) * depth_samples.unsqueeze(-1)

        # pseudo_gt_depth_index = torch.argmax(sampled_depth_probs.view(B, V, D, n_rays), dim=2)

        # disp_values = disp_values[..., 0].view(B, V, D)
        # pseudo_gt_depth = 1. / disp_values.gather(2, pseudo_gt_depth_index)[..., None]

        # # Just along the ray, paper also does this but feels wrong!
        # pseudo_gt_sdf = pseudo_gt_depth - depth_samples

        # Compute the SDF values at the sampled points
        sampled_sdf_values, _, sampled_volume_features = feature_volume.get_sdf_from_feature_volume(
            rearrange(sampled_points, "b v r s xyz -> b () () (v r s) xyz")
        )
        sampled_sdf_values = rearrange(
            sampled_sdf_values,
            "b (v r s) c -> b v r s c", v=V, s=n_samples_per_ray, r=n_rays
        )[..., 0]

        # Compute the SDF loss
        # 1. Near surface points:
        near_surface_mask = torch.abs(pseudo_gt_sdf) < self.cfg.truncation_threshold
        near_surface_loss = self.near_surface_loss(
            sampled_sdf_values[near_surface_mask], pseudo_gt_sdf[near_surface_mask]
        )

        # 2. Far surface points:
        # far_surface_loss = self.far_surface_loss(sampled_sdf_values[~near_surface_mask])
        far_surface_loss = 0.0

        pts_random = torch.rand([B, 1024, 3]).float().to(depth_probs.device) * 2 - 1  # normalized to (-1, 1)
        sdf_random, _, volume_features_random = feature_volume.get_sdf_from_feature_volume(
            rearrange(pts_random, "b r xyz -> b () () r xyz")
        )
        
        # 3. Apply sparseness loss from SparseNeuS (all points are estimated as surface otherwise)
        sparse_loss = torch.mean(torch.exp(-self.cfg.tau * sdf_random.abs()))
        sparse_loss += torch.mean(
            torch.exp(-self.cfg.tau * (sampled_sdf_values[~near_surface_mask].abs()))
        )

        # 4. Apply eikonal loss
        sampled_gradients = feature_volume.get_gradients(
            positions=rearrange(sampled_points, "b v r s xyz -> b () () (v r s) xyz"), 
            volume_features=sampled_volume_features
        )
        # random_gradients = feature_volume.get_gradients(
        #     positions=rearrange(pts_random, "b r xyz -> b () () r xyz"),
        #     volume_features=volume_features_random
        # )
        eikonal_loss_sampled = torch.mean(
            (torch.linalg.norm(sampled_gradients, ord=2, dim=-1) - 1.0) ** 2
        )
        # eikonal_loss_random = torch.mean(
        #     (torch.linalg.norm(random_gradients, ord=2, dim=-1) - 1.0) ** 2
        # )
        eikonal_loss = eikonal_loss_sampled

        print(f"Losses: {(self.cfg.near_surface_weight * near_surface_loss):.3f}, "
              f"{(self.cfg.far_surface_weight * far_surface_loss):.3f}, "
              f"{(self.cfg.sparse_weight * sparse_loss):.3f}, "
              f"{(0.1 * eikonal_loss):.3f}"
              )

        return (
            self.cfg.near_surface_weight * near_surface_loss +
            self.cfg.far_surface_weight * far_surface_loss +
            self.cfg.sparse_weight * sparse_loss +
            0.1 * eikonal_loss
        )
    
    def near_surface_loss(self, sdf_values: Tensor, dist_to_surface: Tensor):
        return torch.mean(torch.abs(sdf_values - dist_to_surface))

    def far_surface_loss(self, sdf_values: Tensor):
        return torch.mean((torch.abs(sdf_values) - 2.0).abs())

    # def inverse_transform_sampling(
    #     self, 
    #     depth_probs: Float[Tensor, "B V D R"],
    #     depth_values: Float[Tensor, "B V D"],
    #     S_PER_RAY: int
    # ):
    #     B, V, D, R = depth_probs.shape
        
    #     # Compute the cumulative distribution function (CDF) along the depth dimension
    #     cdf = torch.cumsum(depth_probs, dim=2)  # Shape: (B, V, D, R)
    #     cdf = cdf / cdf[:, :, -1:, :]  # Normalize to [0, 1]

    #     # Generate random values in [0, 1] for sampling
    #     uniform_samples = torch.rand(B, V, S_PER_RAY, R, device=depth_probs.device)

    #     # Match random samples to the CDF using inverse transform sampling
    #     cdf_flat = cdf.permute(0, 1, 3, 2).reshape(-1, D)
    #     uniform_samples_flat = uniform_samples.permute(0, 1, 3, 2).reshape(-1, S_PER_RAY)
    #     indices = torch.searchsorted(cdf_flat, uniform_samples_flat, right=True)
    #     indices = indices.view(B, V, R, S_PER_RAY).permute(0, 1, 3, 2) # Shape: (B, V, S, R)

    #     # Ensure indices are within bounds
    #     indices = torch.clamp(indices, 1, D - 1)

    #     # Linearly interpolate the depth values
    #     LB_depth = torch.gather(depth_values.unsqueeze(-1).expand(-1, -1, -1, R), 2, indices - 1)
    #     UB_depth = torch.gather(depth_values.unsqueeze(-1).expand(-1, -1, -1, R), 2, indices)

    #     spacing = cdf.gather(2, indices) - cdf.gather(2, indices - 1)
    #     depth_samples = (
    #         LB_depth * (cdf.gather(2, indices) - uniform_samples) +
    #         UB_depth * (uniform_samples - cdf.gather(2, indices - 1))
    #     ) / spacing
        
    #     return depth_samples
    

def sample_pdf(
    in_bins: Float[Tensor, "b d r"], 
    in_weights: Float[Tensor, "b d r"], 
    n_samples: int, 
    det: bool = False
):
    """
    Differentiably sample from a probability distribution (defined by `in_weights`).
    Performs piece-wise linear approximation to discrete distribution, inverts
    the CDF, and samples from the resulting distribution.

    Args:
        in_bins: [b, d, r] tensor of bin edges
        in_weights: [b, d, r] tensor of weights (probabilities for sampling)
        n_samples: int, number of samples to draw
        det: bool, if True use deterministic sampling, otherwise random sampling

    Returns:
        samples: [b, n_samples, r] - Sampled points from the distribution
        pdf_samples: [b, n_samples, r] - PDF values at the sampled points
    """
    
    # Get input shape and device
    b, d, r = in_bins.shape
    device = in_bins.device

    # bins = 0.5 * (in_bins[:, 1:] + in_bins[:, :-1])  # [b, d-1, h, w]
    bins = in_bins  # [b, d, r]

    weights = in_weights    # [b, d, r]
    # # Apply 1D averaging kernel to the weights on dimension `d`
    # weights = rearrange(in_weights, "b d h w -> (b h w) 1 d")  # [b, h, w, d]
    # weights = F.conv1d(weights, avg_kernel, padding=5//2)  # [b, d, h, w]
    # weights = rearrange(weights, "(b h w) 1 d -> b d h w", h=h, w=w)  # [b, 1, h, w, d]

    # Normalize the weights to get a probability density function (PDF)
    pdf = weights / torch.sum(weights, dim=1, keepdim=True)  # [b, d, r]

    # Convert PDF to cumulative distribution function (CDF)
    cdf = torch.cumsum(pdf, dim=1)  # [b, d, r]
    # cdf = torch.cat([torch.zeros_like(cdf[:, :1, :, :]), cdf], dim=1)  # Add zero at the beginning [b, d-1, h, w]
    cdf_flat = rearrange(cdf, "b d r -> b r d")  # [b, h*w, d-1]
    bins_flat = rearrange(bins, "b d r -> b r d")  # [b, h*w, d-1]
    pdf_flat = rearrange(pdf, "b d r -> b r d")  # [b, h*w, d]

    # Generate samples from uniform distribution in the range [0, 1]
    if det:
        u = torch.linspace(0.0, 1.0, steps=n_samples, device=device).expand(b, r, n_samples)
    else:
        u = torch.rand(b, r, n_samples, device=device)

    # Invert CDF to sample from the distribution
    inds = torch.searchsorted(cdf_flat, u, right=True)  # Find indices where u would be inserted into CDF [b, h*w, n_samples]

    below = torch.clamp(inds - 1, min=0)  # Ensure indices are valid
    above = torch.clamp(inds, max=cdf_flat.shape[-1] - 1)  # Ensure indices are valid

    # Gather CDF and bin values for interpolation
    cdf_below = torch.gather(cdf_flat, -1, below)  # [b, h*w, n_samples]
    cdf_above = torch.gather(cdf_flat, -1, above)  # [b, h*w, n_samples]

    bins_below = torch.gather(bins_flat, -1, below)  # [b, h*w, n_samples]
    bins_above = torch.gather(bins_flat, -1, above)  # [b, h*w, n_samples]
    
    # Compute linear interpolation between the bin edges
    denom = (cdf_above - cdf_below)
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_below) / denom  # Fractional position within the bin
    samples = bins_below + t * (bins_above - bins_below)  # Interpolated sample positions

    # TODO: Get the PDF value for the `samples` using `bins_below` and `bins_above`
    # pdf_flat = torch.cat([pdf, torch.zeros_like(pdf[:, :1])], dim=1)  # Add zero at the end [b, d-1, h, w]
    pdf_below = torch.gather(pdf_flat, -1, below)  # [b, h*w, n_samples]
    pdf_above = torch.gather(pdf_flat, -1, above)  # [b, h*w, n_samples]
    pdf_samples = pdf_below + t * (pdf_above - pdf_below)  # Interpolated PDF values

    # Reshape the samples to the desired output shape
    samples = rearrange(samples, "b r n_samples -> b n_samples r")
    pdf_samples = rearrange(pdf_samples, "b r n_samples -> b n_samples r")  # [b, n_samples, h, w]

    return samples, pdf_samples