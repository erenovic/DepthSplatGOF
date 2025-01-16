
import torch

from jaxtyping import Float
from torch import Tensor
from einops import repeat, einsum


@torch.no_grad()
def sample_views(extrinsics: Tensor, context_indices: list[int]) -> list[int]:
    # Apply adaptive choice for cameras
    combined_measure, _, t_measure = pose_distance(
        extrinsics[context_indices], extrinsics
    )

    # Sample context indices from combined_measure row-wise
    context_index_matrix = torch.tensor(context_indices).repeat(len(context_indices), 1)
    combined_measure_upper_threshold = torch.gather(
        combined_measure, dim=1, index=context_index_matrix
    ).max(dim=1, keepdim=True).values
    t_measure_upper_threshold = torch.gather(
        t_measure, dim=1, index=context_index_matrix
    ).max(dim=1, keepdim=True).values

    mask = (
        (combined_measure <= combined_measure_upper_threshold) &
        (t_measure <= t_measure_upper_threshold)
    )
    mask = torch.all(mask, dim=0)
    new_view_indices = torch.where(mask)[0].tolist()
    return new_view_indices


@torch.no_grad()
def pose_distance(
    reference_pose: Float[Tensor, "ref_view 4 4"], 
    measurement_pose: Float[Tensor, "view 4 4"]
) -> tuple[
    Float[Tensor, "ref_view view"], 
    Float[Tensor, "ref_view view"], 
    Float[Tensor, "ref_view view"]
]:
    """
    :param reference_pose: 4x4 numpy array, reference frame camera-to-world pose (not extrinsic matrix!)
    :param measurement_pose: 4x4 numpy array, measurement frame camera-to-world pose (not extrinsic matrix!)
    :return combined_measure: float, combined pose distance measure
    :return R_measure: float, rotation distance measure
    :return t_measure: float, translation distance measure

    Taken from https://github.com/ardaduz/deep-video-mvs/blob/master/dvmvs/dataset_loader.py#L19
    Modified for batchwise operation
    """
    rel_pose = einsum(
        repeat(reference_pose.inverse(), "ref_view i j -> ref_view view i j", view=measurement_pose.shape[0]),
        repeat(measurement_pose, "view i j -> ref_view view i j", ref_view=reference_pose.shape[0]),
        "ref_view view i j, ref_view view j k -> ref_view view i k"
    )
    R = rel_pose[:, :, :3, :3]
    t = rel_pose[:, :, :3, 3]
    
    # Compute the trace of relative rotation matrix
    R_trace = einsum(R, "ref_view view i i -> ref_view view")
    # Set the trace to be at most 3 to avoid numerical errors
    min_R_trace = torch.minimum(R_trace, torch.tensor(3.0))
    # Compute the rotation distance measure
    R_measure = torch.sqrt(2 * (1 - min_R_trace / 3))
    # Compute the translation distance measure
    t_measure = torch.linalg.norm(t, dim=-1)
    # Compute the combined pose distance measure
    combined_measure = torch.sqrt(t_measure ** 2 + R_measure ** 2)

    return combined_measure, R_measure, t_measure