
import torch
from pathlib import Path
from gaussian_hierarchy import create_hierarchy_and_merge
import warnings

from src.model.types import Gaussians


if __name__ == '__main__':

    exp_folder = Path("outputs/2024-11-25/01-17-58")
    gauss_dir = Path("dtu_results/mesh/nctxt2/iter_130000/scan24_train/00/gaussians.ply")

    gaussians = Gaussians.load_ply(
        max_sh_degree=4, 
        path=exp_folder / gauss_dir,
        device=torch.device("cuda")
    )

    print(f"Number of Gaussians: {len(gaussians)}")

    chosen_depth = 1
    merged_gaussians = create_hierarchy_and_merge(gaussians, chosen_depth)

    print(f"Depth: {chosen_depth}, Number of Gaussians: {len(merged_gaussians)} on {merged_gaussians.means.device}")

    merged_gaussians.export_ply(
        Path(f"src/merging/merged_gaussians_d{chosen_depth}.ply")
    )