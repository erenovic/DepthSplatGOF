import numpy as np
from pathlib import Path
import glob
import json
from PIL import Image
from jaxtyping import install_import_hook
import json
import torch
import hydra
import warnings
from omegaconf import DictConfig


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.logging import cyan
    from src.evaluation.mesh_evaluation_utils import (
        get_estimated_mesh_points,
        downsample_point_cloud,
        get_frustum_mask,
        get_observed_points,
        calculate_chamfer_distance,
        write_vis_pcd
    )


# def evaluate_mesh(
#     estimated_pcd: np.ndarray, 
#     stl_pcd: np.ndarray,
#     intrinsics: np.ndarray,
#     extrinsics: np.ndarray,
#     pcd_transforms: tuple[np.ndarray, np.ndarray],
#     image_shape: tuple[int, int],
#     thresh: float,
#     patch_size: float,
#     vis_dist: float,
#     max_dist: float
# ):
#     """
#     Compute the chamfer distance between two point clouds.
#     Args:
#         estimation_path: Path to the estimated point cloud.
#         gt_path: Path to the ground truth point cloud
#         thresh (float): Threshold for downsampling the point cloud.
#         patch_size (float): Patch size for the bounding box.
#         Res (float): Resolution for the grid.
#     """
    
#     # Downsample the estimated point cloud
#     down_estimated_pcd = downsample_point_cloud(estimated_pcd, thresh)

#     print(f"Down sampled points shape: {down_estimated_pcd.shape}")
#     print(f"STL points shape: {stl_pcd.shape}")

#     # Calculate the ground truth bounding box
#     bounding_box_stl = np.array(
#         [stl_pcd.min(axis=0).tolist(), stl_pcd.max(axis=0).tolist()]
#     )
#     # print(BB_stl)

#     # We shifted the points to the origin, so we need to shift the camera centers as well
#     new_camera_centers = extrinsics[:, :3, 3] - bounding_box_stl[:1]
#     extrinsics[:, :3, 3] = new_camera_centers
    
#     (
#         data_in_observation_mask, 
#         data_inbound, 
#         data_inbound_mask, 
#         data_observation_mask, 
#         data_grid_inbound
#     ) = get_observed_points(
#         down_estimated_pcd, 
#         bounding_box_stl, 
#         intrinsics, 
#         extrinsics, 
#         image_shape, 
#         patch_size, 
#         Res=1.0
#     )
#     print(f"Data points in observation shape: {data_in_observation_mask.shape}")

#     # Shift and mask the STL point cloud for camera frustum
#     stl_shifted = stl_pcd - bounding_box_stl[:1]
#     stl_observation_mask = get_frustum_mask(
#         stl_shifted,
#         intrinsics,
#         extrinsics,
#         image_shape
#     )
#     stl_in_observation_mask = stl_shifted[stl_observation_mask]

#     print(f"STL points in observation shape: {stl_in_observation_mask.shape}")

#     # Calculate the chamfer distance
#     mean_d2s, mean_s2d, dist_d2s, dist_s2d, above_mask = calculate_chamfer_distance(
#         data_in_observation_mask, 
#         data_inbound, 
#         stl_in_observation_mask, 
#         thresh,
#         max_dist
#     )

#     parent_dir = estimation_path.parent

#     R = np.array([[1,0,0]], dtype=np.float64)
#     G = np.array([[0,1,0]], dtype=np.float64)
#     B = np.array([[0,0,1]], dtype=np.float64)
#     W = np.array([[1,1,1]], dtype=np.float64)

#     data_color = np.tile(B, (down_estimated_pcd.shape[0], 1))
    
#     vis_dist = max(dist_d2s.max(), dist_s2d.max())
#     print(cyan(f"Maximum distance for visualization: {vis_dist}"))

#     data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist

#     data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask] ] = R * data_alpha + W * (1-data_alpha)
#     data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask][dist_d2s[:,0] >= max_dist] ] = G
    
#     write_vis_pcd(parent_dir / 'vis_d2s.ply', down_estimated_pcd, data_color)
    
#     stl_color = np.tile(B, (stl_in_observation_mask.shape[0], 1))
#     stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
#     stl_color[ np.where(above_mask)[0] ] = R * stl_alpha + W * (1-stl_alpha)
#     stl_color[ np.where(above_mask)[0][dist_s2d[:,0] >= max_dist] ] = G

#     write_vis_pcd(parent_dir / 'vis_s2d.ply', stl_in_observation_mask, stl_color)

#     over_all = (mean_d2s + mean_s2d) / 2
#     print(f"Mean distance from data to scene: {over_all}")

#     # Save mean_d2s, mean_s2d, and over_all Chamfer score to a json file
#     results = {
#         "mean_d2s": mean_d2s,
#         "mean_s2d": mean_s2d,
#         "over_all": over_all
#     }
#     with open(parent_dir / 'chamfer.json', 'w') as f:
#         json.dump(results, f, indent=4)

#     return parent_dir

    
@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def evaluate_mesh(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    scene_parent_dir = cfg.meshing.mesh_evaluation_cfg.scene_parent_dir
    dataset_dir = cfg.dataset.roots[0]
    index_path = cfg.dataset.view_sampler.index_path

    # Assumes the dataset name is in the format `camera_{dataset}`
    dataset = cfg.dataset.name.split("_")[-1]

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(scene_parent_dir.glob("*"))]
    gt_scene_dirs = [Path(p) for p in sorted(dataset_dir.glob("*"))]

    # Load index json file
    with open(index_path, 'r') as f:
        index = json.load(f)

    
    for scene_dir in scene_dirs:
        for test_dir in scene_dir.iterdir():

            scene_id = scene_dir.name
            test_num = test_dir.name
            current_test_id = "_".join([scene_id, test_num])

            # Find the context and target view ids, there might be a slight mismatch in ids
            # e.g., scene0707 and scene0707_00
            for index_scene_id_with_test_num in index.keys():

                if current_test_id == index_scene_id_with_test_num:
                    # TODO: Handle multiple context and target views
                    _index = index[current_test_id]

                    if isinstance(_index, list):
                        context_view_ids = _index[0]["context"]
                        target_view_ids = _index[0]["target"]
                    else:
                        context_view_ids = _index["context"]
                        target_view_ids = _index["target"]
                    
                    break
            
            print(cyan(f"Context view ids: {context_view_ids}"))
        
            # Find the estimated mesh path
            estimated_mesh_path = test_dir / "mesh_binary_search_7.ply"

            if dataset == "scannet":
                from src.evaluation.scannet_mesh_evaluator import ScannetMeshEvaluator as MeshEvaluator
            elif dataset == "scannetpp":
                from src.evaluation.evaluation_scannetpp_mesh import get_scannetpp_gt as get_gt
            else:
                raise ValueError(f"Invalid dataset: {dataset}")

            mesh_evaluator = MeshEvaluator(cfg.meshing.mesh_evaluation_cfg, estimated_mesh_path)
            gt_pcd_path, intrinsics, extrinsics, image_shape = mesh_evaluator.get_gt(
                gt_scene_dirs, scene_id, scene_dir, context_view_ids
            )
            mesh_evaluator.set_stl_pcd(gt_pcd_path)

            if dataset == "dtu":
                from src.evaluation.evaluation_dtu_mesh import load_dtu_calibration_camera as load_calibration
                from src.evaluation.evaluation_dtu_mesh import best_fit_transform
                
                c2w_list = load_calibration(args.dataset_dir)
                gt_points = np.array([cam[:, 3] for cam in c2w_list])

                # Get used camera positions
                points = extrinsics[:, :3, 3].cpu().numpy()
                gt_points = gt_points[:points.shape[0]]

                # align the scale of two point clouds
                scale_points = np.linalg.norm(points - points.mean(axis=0), axis=1).mean()
                scale_gt_points = np.linalg.norm(gt_points - gt_points.mean(axis=0), axis=1).mean()
                points = points * scale_gt_points / scale_points

                # Get the transformation between calibration points to align the two point clouds
                _, r, t = best_fit_transform()
            else:
                r = np.eye(3)
                t = np.zeros(3)

            print(cyan(f"Calculating chamfer distance for {scene_dir}"))

            parent_dir = mesh_evaluator.evaluate_mesh(
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                context_view_ids=context_view_ids,
                image_shape=image_shape,
                pcd_transforms=(r, t),
            )

            print(cyan(f"Completed chamfer distance calculation for Scene `{scene_id}`"))
            print(cyan(f"Results saved in {parent_dir}"))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    evaluate_mesh()