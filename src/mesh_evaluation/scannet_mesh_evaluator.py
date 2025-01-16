from PIL import Image
from pathlib import Path
import numpy as np
import open3d as o3d

from src.mesh_evaluation.mesh_evaluator import MeshEvaluator
from src.dataset.camera_datasets.camera_dataset_scannet import CameraDatasetScannet


class ScannetMeshEvaluator(MeshEvaluator):

    def set_stl_pcd(self, stl_path: Path):

        # Load the ground truth point cloud
        stl_pcd = o3d.io.read_point_cloud(str(stl_path))
        stl = np.asarray(stl_pcd.points)
        print(f"STL points shape: {stl.shape}")

        self.stl_pcd = stl

    def set_observation_mask(self, scan_idx: int):
        print("No observation mask for Scannet")
        # Calculate the ground truth bounding box
        bounding_box_stl = np.array(
            [self.stl_pcd.min(axis=0).tolist(), self.stl_pcd.max(axis=0).tolist()]
        )
        self.BB = bounding_box_stl
        self.Res = 1.0
        
    def set_above_plane_mask(self, scan_idx: int):
        print("No above plane mask for Scannet")
        self.above_mask = np.ones_like(self.stl_pcd[:, :1], dtype=bool)

    def load_calibration_points(self, scene_dir: Path, camera_positions: np.ndarray):
        return camera_positions.copy()

    def get_gt_pcd_and_cameras(
        self,
        dataset_dir: Path, 
        scene_id: str, 
        scene_dir: Path, 
        context_view_ids: list[int | str]
    ):
        gt_scene_dirs = [Path(p) for p in sorted(dataset_dir.glob("*"))]

        # Find the GT scene directory and mesh path
        gt_scene_candidate_dirs = [
            gt_scene_dir 
            for gt_scene_dir in gt_scene_dirs 
            if scene_id in gt_scene_dir.name
        ]

        assert len(gt_scene_candidate_dirs) == 1, \
            f"Multiple or no GT scene directories found for {scene_dir}"
        
        gt_scene_dir = gt_scene_candidate_dirs[0]
        gt_mesh_path = list(gt_scene_dir.glob("*_clean_2.ply"))
        
        assert len(gt_mesh_path) == 1, \
            f"Multiple or no clean mesh paths found for {gt_scene_dir}"
        
        gt_mesh_path = gt_mesh_path[0]

        # Find the camera view parameters
        intrinsics, _, extrinsics = CameraDatasetScannet.convert_poses(gt_scene_dir, img_shape=(1, 1))
        intrinsics = intrinsics.numpy()
        extrinsics = extrinsics.numpy()

        # Load sample image
        image_path = gt_scene_dir / "data" / "color" / "0.jpg"
        image = Image.open(image_path)
        image_shape = image.size[::-1]  # (w, h) -> (h, w)

        return gt_mesh_path, intrinsics, extrinsics, image_shape