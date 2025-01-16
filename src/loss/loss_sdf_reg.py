from dataclasses import dataclass

import torch
from jaxtyping import Float
from typing import Callable
from torch import Tensor
from einops import repeat, rearrange
from torch.nn import functional as F
import math

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss
from src.geometry.projection import get_world_rays, sample_image_grid
from src.model.encoder.feature_volume.feature_volume import FeatureVolume

# from torchviz import make_dot


@dataclass
class LossSDFRegularizationCfg:
    near_surface_weight: float
    far_surface_weight_multiplier: float
    sparse_weight: float
    eikonal_weight: float
    apply_after_step: int
    warmup_steps: int
    has_weight_schedule: bool
    truncation_threshold: float
    tau: float
    n_rays: int
    n_samples_per_ray: int
    
    
@dataclass
class LossSDFRegularizationCfgWrapper:
    sdf_regularization: LossSDFRegularizationCfg


class LossSDFRegularization(
    Loss[LossSDFRegularizationCfg, LossSDFRegularizationCfgWrapper]
):  
    def __init__(self, cfg: LossSDFRegularizationCfgWrapper):
        super().__init__(cfg)
        self.far_surface_weight = math.exp(
            self.cfg.tau * self.cfg.truncation_threshold
        ) * self.cfg.far_surface_weight_multiplier 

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
        predicted_depths: Float[Tensor, "B V H W"],
        feature_volume: FeatureVolume,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        
        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=predicted_depths.device)
        
        # if self.cfg.has_weight_schedule:
        #     weight = self.loss_weight(global_step)
        # else:
        #     weight = self.cfg.weight

        # Sample pixels from the context views
        B, V, _, H, W = batch["context"]["image"].shape
        extr = batch["context"]["extrinsics"]
        intr = batch["context"]["intrinsics"]
        n_rays = self.cfg.n_rays
        n_samples_per_ray = self.cfg.n_samples_per_ray
        n_importance_samples_per_ray = 3 * n_samples_per_ray // 4
        n_uniform_samples_per_ray = n_samples_per_ray - n_importance_samples_per_ray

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

        # Sample depth values as a Gaussian distribution around the predicted depth
        # pred_depth = prediction.depth[:, :V]   # Shape: (B, V, H, W)
        # pred_depth = predicted_depths.detach()
        pred_depth = batch["context"]["depth"].detach()

        sampled_pred_depths = torch.gather(
            pred_depth.view(B, V, -1), dim=-1, index=shuffled_indices
        )

        depth_samples = torch.normal(
            mean=sampled_pred_depths.unsqueeze(-1).repeat(1, 1, 1, n_importance_samples_per_ray),
            std=0.15
        )   # Shape: (B, V, N, S)

        # Sample points in the range [0, 1] linearly and repeat to match the shape
        uniform_depth_samples = torch.linspace(
            0.0, 1.0, n_uniform_samples_per_ray, 
            device=predicted_depths.device
        )
        uniform_depth_samples = uniform_depth_samples.view(1, 1, 1, -1).repeat(B, V, n_rays, 1)
        # Scale it to near and far depth values
        # near = batch["context"]["near"][..., None, None]
        near = 0.0
        far = batch["context"]["far"][..., None, None]
        uniform_depth_samples = near + uniform_depth_samples * (far - near)
        perturb = torch.normal(
            mean=0.0, std=2.0, size=(B, V, n_rays, n_uniform_samples_per_ray), device=predicted_depths.device
        )
        uniform_depth_samples = uniform_depth_samples + perturb * (far - near) / (2 * n_uniform_samples_per_ray)

        depth_samples = torch.cat([depth_samples, uniform_depth_samples], dim=-1)

        sampled_points = origins.unsqueeze(-2) + directions.unsqueeze(-2) * depth_samples.unsqueeze(-1)

        mask_depth = (
            (sampled_pred_depths>=1.e-8) & 
            (sampled_pred_depths>=batch["context"]['near'][:,:, None]) & 
            (sampled_pred_depths<=batch["context"]['far'][:,:, None])
        )
        sampled_points = sampled_points[mask_depth]

        N_VALID_RAYS, N_PTS, _ = sampled_points.shape
        
        # Surface inside is negative, outside is positive
        pseudo_gt_sdf = sampled_pred_depths[mask_depth].unsqueeze(-1) - depth_samples[mask_depth]

        # if sampled_points.shape[0] != feature_volume.feature_volume.shape[0]:
        #     # We need to do this in case we are also supervising the intermediate depth
        #     feature_volume.feature_volume = feature_volume.feature_volume[:sampled_points.shape[0]]

        # Compute the SDF values at the sampled points
        sampled_sdf_values, _, _ = feature_volume.get_sdf_from_feature_volume(
            rearrange(sampled_points, "n_rays n_pts xyz -> () () () (n_rays n_pts) xyz")
        )

        sampled_sdf_values = rearrange(
            sampled_sdf_values[0],
            "(n_rays n_pts) c -> n_rays n_pts c", 
            n_rays=N_VALID_RAYS, n_pts=N_PTS
        )[..., 0]

        # Compute the SDF loss
        # 1. Near surface points:
        near_surface_mask = torch.abs(pseudo_gt_sdf) < self.cfg.truncation_threshold
        near_surface_loss = self.near_surface_loss(
            sampled_sdf_values[near_surface_mask], pseudo_gt_sdf[near_surface_mask]
        )

        # 2. Far surface points:
        far_surface_mask_front = pseudo_gt_sdf > self.cfg.truncation_threshold
        far_surface_mask_behind = pseudo_gt_sdf < -self.cfg.truncation_threshold
        # far_surface_loss = self.far_surface_loss(sampled_sdf_values[far_surface_mask_front])
        far_surface_loss = torch.mean(
            torch.exp(-self.cfg.tau * (sampled_sdf_values[far_surface_mask_front].abs()))
        )
        # far_surface_loss += torch.mean(
        #     torch.exp(-self.cfg.tau * (sampled_sdf_values[far_surface_mask_behind].abs()))
        # )

        pts_random = torch.rand([B, 1024, 3]).float().to(predicted_depths.device) * 2 - 1
        sdf_random, _, _ = feature_volume.get_sdf_from_feature_volume(
            rearrange(pts_random, "b r xyz -> b () () r xyz")
        )

        # print(
        #     f"Near surface samples: {near_surface_mask.sum().item()}, "
        #     f"Far surface samples: {far_surface_mask_front.sum().item()}"
        # )

        # 3. Apply sparseness loss from SparseNeuS (all points are estimated as surface otherwise)
        sparse_loss = torch.mean(torch.exp(-self.cfg.tau * sdf_random.abs()))

        print(
            f"Pseudo GT sdf: {pseudo_gt_sdf.mean():.3f}, "
            f"Near surface loss: {near_surface_loss:.3f}, "
            f"Far surface loss: {far_surface_loss:.3f}, "
            f"Random sdf loss: {sparse_loss:.3f}"
        )
        # print(f"--> Transformation scale: {feature_volume.transformation_scale.item():.3f}")

        # # 4. Apply eikonal loss
        # sampled_gradients = feature_volume.get_gradients(
        #     positions=rearrange(sampled_points, "n_rays n_pts xyz -> () () () (n_rays n_pts) xyz"), 
        #     # volume_features=sampled_volume_features
        # )
        # eikonal_loss_sampled = torch.mean(
        #     (torch.linalg.norm(sampled_gradients, ord=2, dim=-1) - 1.0) ** 2
        # )
        # eikonal_loss = eikonal_loss_sampled
        eikonal_loss = 0.0

        print(
            f"Losses: {(self.cfg.near_surface_weight * near_surface_loss):.3f}, "
            f"{(self.far_surface_weight * far_surface_loss):.3f}, "
            f"{(self.cfg.sparse_weight * sparse_loss):.3f}, "
            f"{(self.cfg.eikonal_weight * eikonal_loss):.3f}"
        )

        total_loss = (
            self.cfg.near_surface_weight * near_surface_loss +
            self.far_surface_weight * far_surface_loss +
            self.cfg.sparse_weight * sparse_loss +
            self.cfg.eikonal_weight * eikonal_loss
        )

        return total_loss
    
    def near_surface_loss(self, sdf_values: Tensor, dist_to_surface: Tensor):
        # return torch.mean(torch.exp(self.cfg.tau * torch.abs(sdf_values - dist_to_surface)))
        return torch.mean(torch.abs(sdf_values - dist_to_surface))

    def far_surface_loss(self, sdf_values: Tensor):
        return torch.mean(sdf_values - 2.0).abs()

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