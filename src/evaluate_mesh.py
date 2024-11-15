import open3d as o3d
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
import glob
import json
from PIL import Image
from jaxtyping import install_import_hook
import json


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.logging import cyan
    from src.evaluation.evaluation_mesh_utils import (
        get_estimated_mesh_points,
        downsample_point_cloud,
        get_frustum_mask,
        get_observed_points,
        calculate_chamfer_distance,
        write_vis_pcd
    )


def main(
    estimation_path: Path, 
    gt_path: Path,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    image_shape: tuple[int, int],
    thresh: float,
    patch_size: float,
    vis_dist: float,
    max_dist: float
):
    """
    Compute the chamfer distance between two point clouds.
    Args:
        estimation_path: Path to the estimated point cloud.
        gt_path: Path to the ground truth point cloud
        thresh (float): Threshold for downsampling the point cloud.
        patch_size (float): Patch size for the bounding box.
        Res (float): Resolution for the grid.
    """
    
    # Load the estimated point cloud
    estimated_pcd = get_estimated_mesh_points(estimation_path, thresh)
    down_estimated_pcd = downsample_point_cloud(estimated_pcd, thresh)

    print(f"Down sampled points shape: {down_estimated_pcd.shape}")

    # Load the ground truth point cloud
    stl_pcd = o3d.io.read_point_cloud(str(gt_path))
    stl = np.asarray(stl_pcd.points)
    print(f"STL points shape: {stl.shape}")

    # Calculate the ground truth bounding box
    bounding_box_stl = np.array(
        [stl.min(axis=0).tolist(), stl.max(axis=0).tolist()]
    )
    # print(BB_stl)

    # We shifted the points to the origin, so we need to shift the camera centers as well
    new_camera_centers = extrinsics[:, :3, 3] - bounding_box_stl[:1]
    extrinsics[:, :3, 3] = new_camera_centers
    
    (
        data_in_observation_mask, 
        data_inbound, 
        data_inbound_mask, 
        data_observation_mask, 
        data_grid_inbound
    ) = get_observed_points(
        down_estimated_pcd, 
        bounding_box_stl, 
        intrinsics, 
        extrinsics, 
        image_shape, 
        patch_size, 
        Res=1.0
    )
    print(f"Data points in observation shape: {data_in_observation_mask.shape}")

    # Shift and mask the STL point cloud for camera frustum
    stl_shifted = stl - bounding_box_stl[:1]
    stl_observation_mask = get_frustum_mask(
        stl_shifted,
        intrinsics,
        extrinsics,
        image_shape
    )
    stl_in_observation_mask = stl_shifted[stl_observation_mask]

    print(f"STL points in observation shape: {stl_in_observation_mask.shape}")

    # Calculate the chamfer distance
    mean_d2s, mean_s2d, dist_d2s, dist_s2d, above_mask = calculate_chamfer_distance(
        data_in_observation_mask, 
        data_inbound, 
        stl_in_observation_mask, 
        thresh,
        max_dist
    )

    parent_dir = estimation_path.parent

    R = np.array([[1,0,0]], dtype=np.float64)
    G = np.array([[0,1,0]], dtype=np.float64)
    B = np.array([[0,0,1]], dtype=np.float64)
    W = np.array([[1,1,1]], dtype=np.float64)

    data_color = np.tile(B, (down_estimated_pcd.shape[0], 1))
    
    vis_dist = max(dist_d2s.max(), dist_s2d.max())
    print(cyan(f"Maximum distance for visualization: {vis_dist}"))

    data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist

    data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask] ] = R * data_alpha + W * (1-data_alpha)
    data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask][dist_d2s[:,0] >= max_dist] ] = G
    
    write_vis_pcd(parent_dir / 'vis_d2s.ply', down_estimated_pcd, data_color)
    
    stl_color = np.tile(B, (stl_in_observation_mask.shape[0], 1))
    stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
    stl_color[ np.where(above_mask)[0] ] = R * stl_alpha + W * (1-stl_alpha)
    stl_color[ np.where(above_mask)[0][dist_s2d[:,0] >= max_dist] ] = G

    write_vis_pcd(parent_dir / 'vis_s2d.ply', stl_in_observation_mask, stl_color)

    over_all = (mean_d2s + mean_s2d) / 2
    print(f"Mean distance from data to scene: {over_all}")

    # Save mean_d2s, mean_s2d, and over_all Chamfer score to a json file
    results = {
        "mean_d2s": mean_d2s,
        "mean_s2d": mean_s2d,
        "over_all": over_all
    }
    with open(parent_dir / 'chamfer.json', 'w') as f:
        json.dump(results, f, indent=4)

    return parent_dir

    
if __name__ == "__main__":
    # Parse the arguments with helpers
    parser = ArgumentParser()
    parser.add_argument(
        "--scene_parent_dir", type=str, help="Path to the scenes directory."
    )
    parser.add_argument(
        "--dataset_dir", type=str, help="Path to the dataset directory."
    )
    parser.add_argument(
        "--dataset", type=str, help="Dataset name."
    )
    parser.add_argument(
        "--index_path", type=str, help="Path to the index file for camera view choices."
    )
    parser.add_argument(
        "--thresh", type=float, default=0.005, help="Threshold for downsampling the point cloud."
    )
    parser.add_argument(
        "--patch_size", type=float, default=0.0, help="Patch size for the bounding box."
    )
    parser.add_argument(
        "--vis_dist", type=float, default=10.0, help="Maximum distance for visualization alpha."
    )
    parser.add_argument(
        "--max_dist", type=float, default=10.0, help="Maximum distance for outlier filtering."
    )
    args = parser.parse_args()

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(glob.glob(f"{args.scene_parent_dir}/*"))]
    gt_scene_dirs = [Path(p) for p in sorted(glob.glob(f"{args.dataset_dir}/*"))]

    # Load index json file
    with open(args.index_path, 'r') as f:
        index = json.load(f)

    
    for scene_dir in scene_dirs:
        scene_id = scene_dir.name

        # Find the context and target view ids, there might be a slight mismatch in ids
        # e.g., scene0707 and scene0707_00
        for index_scene_id in index.keys():
            if scene_id in index_scene_id:
                # TODO: Handle multiple context and target views
                _index = index[index_scene_id]

                if isinstance(_index, list):
                    context_view_ids = _index[0]["context"]
                    target_view_ids = _index[0]["target"]
                else:
                    context_view_ids = _index["context"]
                    target_view_ids = _index["target"]
                
                break
        
        print(cyan(f"Context view ids: {context_view_ids}"))
    
        # Find the estimated mesh path
        estimated_mesh_path = scene_dir / "mesh_binary_search_7.ply"

        if args.dataset == "scannet":
            from src.evaluation.evaluation_scannet_mesh import get_scannet_gt as get_gt
        elif args.dataset == "scannetpp":
            from src.evaluation.evaluation_scannetpp_mesh import get_scannetpp_gt as get_gt
        else:
            raise ValueError(f"Invalid dataset: {args.dataset}")

        gt_mesh_path, intrinsics, extrinsics, image_shape = get_gt(
            gt_scene_dirs, scene_id, scene_dir, context_view_ids
        )

        print(cyan(f"Calculating chamfer distance for {scene_dir}"))

        parent_dir = main(
            estimated_mesh_path, 
            gt_mesh_path, 
            intrinsics,
            extrinsics,
            image_shape,
            args.thresh, 
            args.patch_size,
            args.vis_dist,
            args.max_dist
        )

        print(cyan(f"Completed chamfer distance calculation for Scene `{scene_id}`"))
        print(cyan(f"Results saved in {parent_dir}"))