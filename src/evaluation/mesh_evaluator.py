import numpy as np
from abc import abstractmethod, ABC
from dataclasses import dataclass
from pathlib import Path
import json

from src.evaluation.mesh_evaluation_utils import (
    best_fit_transform,
    downsample_point_cloud,
    get_estimated_mesh_points,
    get_observed_points,
    get_frustum_mask,
    calculate_chamfer_distance,
    write_vis_pcd
)
from src.logging import cyan


@dataclass
class MeshEvaluationCfg:
    scene_parent_dir: Path
    thresh: float
    patch_size: float
    max_dist: float


class MeshEvaluator(ABC):
    estimated_pcd: np.ndarray
    stl_pcd: np.ndarray
    pcd_transforms: tuple[np.ndarray, np.ndarray]
    save_dir: Path

    def __init__(self, cfg: MeshEvaluationCfg, estimation_path: Path):
        self.cfg = cfg
        self.save_dir = estimation_path.parent

        self.estimated_pcd = get_estimated_mesh_points(estimation_path, cfg.thresh)

    @abstractmethod
    def get_gt(
        gt_scene_dirs: list[Path], 
        scene_id: str, 
        scene_dir: Path, 
        context_view_ids: list[int | str]
    ) -> tuple[Path, np.ndarray, np.ndarray, tuple[int, int]]:
        pass

    @abstractmethod
    def scale_points(self, estimated_points: np.ndarray, gt_points: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def get_best_fit_transform(
        self, estimated_points: np.ndarray, gt_points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pass

    def evaluate_mesh(
        self,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        context_view_ids: list[int | str],
        image_shape: tuple[int, int],
        pcd_transforms: tuple[np.ndarray, np.ndarray],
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
        # points = extrinsics[:, :3, 3]
        # gt_points = points.copy()
        
        # # align the scale of two point clouds
        # scale_points = np.linalg.norm(points - points.mean(axis=0), axis=1).mean()
        # scale_gt_points = np.linalg.norm(gt_points - gt_points.mean(axis=0), axis=1).mean()
        
        # points = points * scale_gt_points / scale_points
        # _, r, t = best_fit_transform(points, gt_points)

        extrinsics = extrinsics[context_view_ids]
        intrinsics = intrinsics[context_view_ids]

        # Downsample the estimated point cloud
        down_estimated_pcd = downsample_point_cloud(self.estimated_pcd, self.cfg.thresh)

        print(f"Down sampled points shape: {down_estimated_pcd.shape}")
        print(f"STL points shape: {self.stl_pcd.shape}")

        # Calculate the ground truth bounding box
        bounding_box_stl = np.array(
            [self.stl_pcd.min(axis=0).tolist(), self.stl_pcd.max(axis=0).tolist()]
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
            self.cfg.patch_size, 
            Res=1.0
        )
        print(f"Data points in observation shape: {data_in_observation_mask.shape}")

        # Shift and mask the STL point cloud for camera frustum
        stl_shifted = self.stl_pcd - bounding_box_stl[:1]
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
            self.cfg.thresh,
            self.cfg.max_dist
        )

        R = np.array([[1,0,0]], dtype=np.float64)
        G = np.array([[0,1,0]], dtype=np.float64)
        B = np.array([[0,0,1]], dtype=np.float64)
        W = np.array([[1,1,1]], dtype=np.float64)

        data_color = np.tile(B, (down_estimated_pcd.shape[0], 1))
        
        vis_dist = max(dist_d2s.max(), dist_s2d.max())
        print(cyan(f"Maximum distance for visualization: {vis_dist}"))

        data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist

        data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask] ] = R * data_alpha + W * (1-data_alpha)
        data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask][dist_d2s[:,0] >= self.cfg.max_dist] ] = G
        
        write_vis_pcd(self.save_dir / 'vis_d2s.ply', down_estimated_pcd, data_color)
        
        stl_color = np.tile(B, (stl_in_observation_mask.shape[0], 1))
        stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
        stl_color[ np.where(above_mask)[0] ] = R * stl_alpha + W * (1-stl_alpha)
        stl_color[ np.where(above_mask)[0][dist_s2d[:,0] >= self.cfg.max_dist] ] = G

        write_vis_pcd(self.save_dir / 'vis_s2d.ply', stl_in_observation_mask, stl_color)

        over_all = (mean_d2s + mean_s2d) / 2
        print(f"Mean distance from data to scene: {over_all}")

        # Save mean_d2s, mean_s2d, and over_all Chamfer score to a json file
        results = {
            "mean_d2s": mean_d2s,
            "mean_s2d": mean_s2d,
            "over_all": over_all
        }
        with open(self.save_dir / 'chamfer.json', 'w') as f:
            json.dump(results, f, indent=4)

        return self.save_dir