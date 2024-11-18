import numpy as np
from abc import abstractmethod, ABC
from dataclasses import dataclass
from pathlib import Path
import json
import trimesh
import open3d as o3d
from typing import Optional
from scipy.io import loadmat
import sklearn.neighbors as skln

from src.evaluation.mesh_evaluation_utils import (
    best_fit_transform,
    transform_cameras,
    get_downsample_mask,
    get_estimated_mesh_points,
    get_observed_points,
    get_frustum_mask,
    calculate_chamfer_distance,
    write_vis_pcd
)
from src.logging import cyan


@dataclass
class MeshEvaluationCfg:
    scene_parent_dir: Optional[Path]
    thresh: float
    patch_size: float
    max_dist: float
    visualize_threshold: float

class MeshEvaluator(ABC):
    estimated_mesh: trimesh.Geometry
    stl_pcd: np.ndarray
    pcd_transforms: tuple[np.ndarray, np.ndarray]
    save_dir: Path

    ObsMask: np.ndarray | None = None
    BB: np.ndarray | None = None
    Res: np.ndarray | None = None
    above_mask: np.ndarray | None = None

    @property
    def aligned_path(self): return self.save_dir / 'aligned.ply'

    def __init__(self, cfg: MeshEvaluationCfg, estimation_path: Path):
        self.cfg = cfg
        self.save_dir = estimation_path.parent

        self.estimated_mesh = trimesh.load(str(estimation_path))

    def set_estimated_mesh(self, mesh_path: Path):
        self.estimated_mesh = trimesh.load(str(mesh_path))

    @abstractmethod
    def clean_mesh(self):
        pass

    @abstractmethod
    def get_gt(
        gt_scene_dirs: list[Path], 
        scene_id: str, 
        scene_dir: Path, 
        context_view_ids: list[int | str]
    ) -> tuple[Path, np.ndarray, np.ndarray, tuple[int, int]]:
        pass

    @abstractmethod
    def load_calibration_points(self, scene_dir: Path):
        pass

    @abstractmethod
    def set_observation_mask(self, scan_idx: int):
        pass

    def align_points(
        self, 
        mesh_pts_a: np.ndarray, 
        cam_pts_a: np.ndarray,
        cam_pts_b: np.ndarray,
        return_transforms: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Aligns pts_a to pts_b using the best fit transform."""        
        # align the scale of two point clouds
        scale_points = np.linalg.norm(cam_pts_a - cam_pts_a.mean(axis=0), axis=1).mean()
        scale_gt_points = np.linalg.norm(cam_pts_b - cam_pts_b.mean(axis=0), axis=1).mean()
        
        cam_pts_a = cam_pts_a * scale_gt_points / scale_points
        _, r, t = best_fit_transform(cam_pts_a, cam_pts_b)

        # align the mesh
        new_mesh_pts_a = mesh_pts_a * scale_gt_points / scale_points
        new_mesh_pts_a = new_mesh_pts_a @ r.T + t
        
        return new_mesh_pts_a, r, t, (scale_gt_points / scale_points).item()
        
    def evaluate_mesh(
        self,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        context_view_ids: list[int | str],
        image_shape: tuple[int, int],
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
        # extrinsics = extrinsics[context_view_ids]
        # intrinsics = intrinsics[context_view_ids]

        # Get calibration points
        calibration_points = self.load_calibration_points(
            self.cfg.scene_parent_dir,
            extrinsics[:, :3, 3]
        )

        # Move the estimated point cloud to the estimated point cloud
        estimated_pcd, r, t, scale = self.align_points(
            self.estimated_mesh.vertices,
            extrinsics[:, :3, 3],
            calibration_points[:extrinsics.shape[0]],
            return_transforms=True
        )
        estimated_mesh = self.estimated_mesh.copy()
        estimated_mesh.vertices = estimated_pcd
        estimated_mesh.export(self.aligned_path)
        print(cyan(f"Saved to {self.aligned_path}"))

        # Read as an open3d triangle mesh
        estimated_mesh = o3d.io.read_triangle_mesh(str(self.aligned_path))
        estimated_pcd = get_estimated_mesh_points(estimated_mesh, self.cfg.thresh)

        shuffle_rng = np.random.default_rng()
        shuffle_rng.shuffle(estimated_pcd, axis=0)

        # Downsample the estimated point cloud
        downsample_mask = get_downsample_mask(estimated_pcd, self.cfg.thresh)
        down_estimated_pcd = estimated_pcd[downsample_mask]

        print(f"Down sampled points shape: {down_estimated_pcd.shape}")
        print(f"STL points shape: {self.stl_pcd.shape}")
        # print(f"STL points shape after masking: {stl_pcd.shape}")

        ###############################################################################
        # Apply masking to the estimated (downsampled) point cloud
        inbound_mask = (
            (down_estimated_pcd >= self.BB[:1]-self.cfg.patch_size) & 
            (down_estimated_pcd < self.BB[1:]+self.cfg.patch_size*2)
        ).sum(axis=-1) == 3
        data_in = down_estimated_pcd[inbound_mask]

        data_grid = np.around(
            (data_in - self.BB[:1]) / self.Res
        ).astype(np.int32)
        grid_inbound = (
            (data_grid >= 0) & 
            (data_grid < np.expand_dims(self.ObsMask.shape, 0))
        ).sum(axis=-1) ==3
        data_grid_in = data_grid[grid_inbound]
        in_obs = self.ObsMask[data_grid_in[:,0], data_grid_in[:,1], data_grid_in[:,2]].astype(np.bool_)
        data_in_obs = data_in[grid_inbound][in_obs]
        ###############################################################################

        transformed_extrinsics, transformed_intrinsics = transform_cameras(
            extrinsics[context_view_ids],
            intrinsics[context_view_ids],
            scale,
            r,
            t
        )

        ##############################################################################
        # Apply frustum masking to the estimated point cloud
        data_observation_mask = get_frustum_mask(
            data_in_obs, 
            transformed_intrinsics, 
            transformed_extrinsics, 
            image_shape
        )
        pcd_in_observation_mask = data_in_obs[data_observation_mask]
        ##############################################################################

        ##############################################################################
        # Compute the distance from data to scene
        nn_engine = skln.NearestNeighbors(
            n_neighbors=1, radius=self.cfg.thresh, algorithm='kd_tree', n_jobs=-1
        )
        nn_engine.fit(self.stl_pcd)
        dist_d2s, idx_d2s = nn_engine.kneighbors(
            pcd_in_observation_mask, n_neighbors=1, return_distance=True
        )
        mean_d2s = dist_d2s[dist_d2s < self.cfg.max_dist].mean()
        ##############################################################################

        ##############################################################################
        # Compute the distance from scene to data
        stl_above = self.stl_pcd[self.above_mask]

        stl_observation_mask = get_frustum_mask(
            stl_above,
            transformed_intrinsics,
            transformed_extrinsics,
            image_shape
        )
        stl_in_observation_mask = stl_above[stl_observation_mask]
        
        nn_engine.fit(data_in)
        dist_s2d, idx_s2d = nn_engine.kneighbors(
            stl_in_observation_mask, n_neighbors=1, return_distance=True
        )
        mean_s2d = dist_s2d[dist_s2d < self.cfg.max_dist].mean()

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
        ##############################################################################

        ###############################################################################
        # Visualize the chamfer distance
        R = np.array([[1,0,0]], dtype=np.float64)
        G = np.array([[0,1,0]], dtype=np.float64)
        B = np.array([[0,0,1]], dtype=np.float64)
        W = np.array([[1,1,1]], dtype=np.float64)

        data_color = np.tile(B, (down_estimated_pcd.shape[0], 1))
        
        vis_dist = self.cfg.visualize_threshold
        print(cyan(f"Maximum distance for visualization: {vis_dist}"))

        data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist

        data_color[ np.where(inbound_mask)[0][grid_inbound][in_obs][data_observation_mask] ] = R * data_alpha + W * (1-data_alpha)
        data_color[ np.where(inbound_mask)[0][grid_inbound][in_obs][data_observation_mask][dist_d2s[:,0] >= self.cfg.max_dist] ] = G
        
        write_vis_pcd(self.save_dir / 'vis_d2s.ply', down_estimated_pcd, data_color)
        
        stl_color = np.tile(B, (self.stl_pcd.shape[0], 1))
        stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
        stl_color[ np.where(self.above_mask)[0][stl_observation_mask] ] = R * stl_alpha + W * (1-stl_alpha)
        stl_color[ np.where(self.above_mask)[0][stl_observation_mask][dist_s2d[:,0] >= self.cfg.max_dist] ] = G

        write_vis_pcd(self.save_dir / 'vis_s2d.ply', stl_in_observation_mask, stl_color)
        ###############################################################################

        return self.save_dir