from pathlib import Path
import numpy as np
import cv2
import open3d as o3d
import torchvision.transforms as tf
import torch
from scipy.io import loadmat
import os
import json
import trimesh

from src.dataset.camera_dataset_dtu import CameraDatasetDTU
from src.mesh_evaluation.mesh_evaluator import MeshEvaluator
from src.mesh_evaluation.dtu_eval.dtu_mesh_cleaning_utils import (
    clean_mesh_faces_by_mask, 
    clean_mesh_faces_outside_frustum
)
from src.logging import cyan


class DTUMeshEvaluator(MeshEvaluator):
    def __init__(self, cfg, estimation_path: Path, set_idx: int = 0):
        super().__init__(cfg, estimation_path)
        
        # # NOTE: Temporary solution: Subsample meshes to have fewer faces, required for
        # # mesh cleaning with frustum
        # estimated_mesh: o3d.geometry.TriangleMesh = o3d.io.read_triangle_mesh(
        #     str(estimation_path)
        # )
        # num_faces = np.asarray(estimated_mesh.triangles).shape[0]
        # # Subsample number of faces to have a similar number of faces to training config
        # SUBSAMPLE_RATIO = (256 * 256) / (576 * 800)
        # tgt_number_of_triangles = int(num_faces * SUBSAMPLE_RATIO)
        # print(cyan(f"Reducing number of faces from {num_faces} to {tgt_number_of_triangles}"))

        # reduced_mesh = estimated_mesh.simplify_quadric_decimation(
        #     target_number_of_triangles=tgt_number_of_triangles
        # )
        # # Save reduced_mesh to temp and load back as trimesh
        # tmp_save_path = "/tmp/reduced_mesh.ply"
        # o3d.io.write_triangle_mesh(tmp_save_path, reduced_mesh)
        # self.estimated_mesh: trimesh.Trimesh = trimesh.load(tmp_save_path)
        # print(f"New number of faces: {self.estimated_mesh.faces.shape[0]}")

        self.estimated_mesh: trimesh.Trimesh = trimesh.load(estimation_path)

        # Scale the estimated mesh using CameraDatasetDTU.rescale_vertices
        self.estimated_mesh.vertices = CameraDatasetDTU.rescale_vertices(
            self.estimated_mesh.vertices
        )

        self.to_tensor = tf.ToTensor()
        self.calibration_dir = Path("datasets/dtu_gof/Calibration/cal18")
        self.stl_dir = Path("datasets/dtu_gof/Points/stl")
        self.DTU_DIR = Path(f"datasets/DTU_TEST/set{set_idx}")

    def set_stl_pcd(self, stl_path: Path):

        # Load the ground truth point cloud
        stl_pcd = o3d.io.read_point_cloud(str(stl_path))
        stl = np.asarray(stl_pcd.points)
        print(f"STL points shape: {stl.shape}")

        self.stl_pcd = stl
    
    def set_observation_mask(self, scan_idx: int):
        obs_mask_file = loadmat(
            str(self.stl_dir.parent.parent / f'ObsMask/ObsMask{scan_idx}_10.mat')
        )
        ObsMask, BB, Res = [obs_mask_file[attr] for attr in ['ObsMask', 'BB', 'Res']]

        self.ObsMask = ObsMask
        self.BB = BB.astype(np.float32)
        self.Res = Res

    def set_above_plane_mask(self, scan_idx: int):
        ground_plane = loadmat(self.stl_dir.parent.parent / f'ObsMask/Plane{scan_idx}.mat')['P']

        stl_hom = np.concatenate([self.stl_pcd, np.ones_like(self.stl_pcd[:,:1])], -1)
        above = (ground_plane.reshape((1,4)) * stl_hom).sum(-1) > 0
        self.above_mask = above
        
    def load_calibration_points(self, scene_dir: Path, camera_positions: np.ndarray):
        """
        Load camera calibration camera centers from the DTU dataset.
        Args:
            scene_dir (Path): Path to the DTU dataset (just before Calibration folder).

        Returns:
            calibration_points (np.ndarray): Camera calibration points.
        """

        # Load projection matrix from file.
        calib_points = []
        for i in range(1, 64+1):
            fname = self.calibration_dir / f'pos_{i:03d}.txt'
            projection = np.loadtxt(fname, dtype=np.float32)

            # Decompose projection matrix into pose and camera matrix.
            camera_mat, rot_mat, t = cv2.decomposeProjectionMatrix(projection)[:3]
            camera_mat = camera_mat / camera_mat[2, 2]
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = rot_mat.transpose()
            pose[:3, 3] = (t[:3] / t[3])[:, 0]
            pose = pose[:3]
            calib_points.append(pose[:3, 3])

        return np.array(calib_points)
    
    def get_gt_pcd_and_cameras(
        self,
        dataset_dir: Path, 
        scene_id: str, 
        test_num: str,
        context_view_ids: list[int | str],
        image_shape: tuple[int, int],
        near: float,
        far: float
    ):
        index_path = dataset_dir / "test" / "index.json"
        with index_path.open("r") as f:
            index = json.load(f)
            chunk_id = index[scene_id]

        chunk = torch.load(dataset_dir / "test" / chunk_id)

        for sample in chunk:
            if sample["key"] != scene_id:
                continue

            extrinsics, intrinsics = CameraDatasetDTU.convert_poses(sample["cameras"])
            extrinsics, intrinsics = CameraDatasetDTU.rescale_extrinsics(extrinsics, intrinsics)

            ctxt_cameras, _, _, _ = CameraDatasetDTU.cam_iterator(
                intrinsics,
                extrinsics,
                context_view_ids,
                context_view_ids,
                context_view_ids,
                sample["images"],
                near,
                far,
                image_shape,
                scene_id,
                test_num,
            )

            break

        scan_idx = scene_id.split("_")[0][4:]   # e.g. scan40 -> 40

        # Get 3 zero padded scan_idx
        gt_mesh_path = self.stl_dir / f"stl{scan_idx.zfill(3)}_total.ply"

        # self.set_stl_pcd(gt_mesh_path)
        # self.set_observation_mask(int(scene_id.split("_")[0][4:]))
        # self.set_above_plane_mask(int(scene_id.split("_")[0][4:]))

        return gt_mesh_path, intrinsics, extrinsics

    def clean_mesh(
        self, 
        scan_id: int, 
        imgs_idx: list[int],
        extrinsics: torch.Tensor | None,
        intrinsics: torch.Tensor | None,
        img_shape: tuple[int, int]
    ) -> Path:
        clean_mesh_path = self.save_dir / "cleaned.ply"
        final_mesh_path = self.save_dir / "final.ply"

        mask_dilated_size = 11

        clean_mesh_faces_by_mask(
            DTU_DIR=self.DTU_DIR,
            old_mesh=self.estimated_mesh, 
            new_mesh_file=clean_mesh_path,
            scan=scan_id,
            imgs_idx=imgs_idx,
            minimal_vis=1,
            mask_dilated_size=mask_dilated_size
        )

        clean_mesh_faces_outside_frustum(
            DTU_DIR=self.DTU_DIR,
            old_mesh_file=clean_mesh_path,
            new_mesh_file=final_mesh_path,
            scan=scan_id,
            imgs_idx=imgs_idx,
            mask_dilated_size=mask_dilated_size
        )

        print(cyan(f"Final mesh saved at: {final_mesh_path}"))

        return final_mesh_path

    def evaluate_mesh(self, mesh_path: Path, scan: str, dataset_dir: Path, vis_out_dir: Path):
        cmd = (
            f"python -m src.mesh_evaluation.dtu_eval.eval "
            f"--data {mesh_path} --scan {scan} "
            f"--mode mesh --dataset_dir {dataset_dir} "
            f"--vis_out_dir {vis_out_dir}"
        )
        print(cmd)
        os.system(cmd)