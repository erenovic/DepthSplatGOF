from pathlib import Path
import numpy as np
import cv2
import open3d as o3d
import torchvision.transforms as tf
import torch
from scipy.io import loadmat

from src.dataset.camera_dataset_dtu_gof import CameraDatasetDTU
from src.evaluation.mesh_evaluator import MeshEvaluator
from src.dataset.shims.crop_shim import rescale_and_crop
from src.evaluation.dtu_mesh_cleaning_utils import (
    clean_mesh_faces_by_mask, 
    clean_mesh_faces_outside_frustum
)
from src.logging import cyan


class DTUMeshEvaluator(MeshEvaluator):
    def __init__(self, cfg, estimation_path: Path):
        super().__init__(cfg, estimation_path)

        self.to_tensor = tf.ToTensor()
        self.calibration_dir = Path("datasets/dtu_gof/Calibration/cal18")
        self.stl_dir = Path("datasets/dtu_gof/Points/stl")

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
    
    def get_gt(
        self,
        dataset_dir: Path, 
        scene_id: str, 
        scene_dir: Path, 
        context_view_ids: list[int | str],
        image_shape: tuple[int, int]
    ):
        scan_idx = scene_id.split("_")[0][4:]   # e.g. scan40 -> 40

        dataset_scan_path = dataset_dir / "DTU" / f"scan{scan_idx}"
        cam_dir = CameraDatasetDTU.cam_dir(dataset_scan_path)
        img_dir = CameraDatasetDTU.img_dir(dataset_scan_path)

        extrinsics, intrinsics, image_paths = CameraDatasetDTU.convert_poses(
            cam_dir / "cameras.bin",
            cam_dir / "images.bin",
            img_dir
        )
        images, masks = CameraDatasetDTU.convert_images_and_masks(image_paths)
        images = images.cuda().contiguous()

        images, intrinsics, depths, masks = rescale_and_crop(
            images,
            intrinsics, 
            image_shape,
            depths=None,
            masks=masks
        )

        # Get 3 zero padded scan_idx
        gt_mesh_path = self.stl_dir / f"stl{scan_idx.zfill(3)}_total.ply"

        return gt_mesh_path, intrinsics, extrinsics

    def clean_mesh(
        self, 
        scan_id: int, 
        imgs_idx: list[int], 
        dataset_dir: Path,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        img_shape: tuple[int, int]
    ) -> Path:
        # clean_mesh_path = self.save_dir / "cleaned.ply"
        final_mesh_path = self.save_dir / "final.ply"
        DTU_DIR = dataset_dir / "DTU"

        mask_dilated_size = 11

        clean_mesh_faces_by_mask(
            DTU_DIR=DTU_DIR,
            old_mesh=self.estimated_mesh, 
            new_mesh_file=final_mesh_path,
            scan=scan_id,
            imgs_idx=imgs_idx,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            img_shape=img_shape,
            minimal_vis=1,
            mask_dilated_size=mask_dilated_size
        )

        # clean_mesh_faces_outside_frustum(
        #     DTU_DIR=DTU_DIR,
        #     old_mesh_file=clean_mesh_path,
        #     new_mesh_file=final_mesh_path,
        #     scan=scan_id,
        #     imgs_idx=imgs_idx,
        #     extrinsics=extrinsics,
        #     intrinsics=intrinsics,
        #     img_shape=img_shape,
        #     mask_dilated_size=mask_dilated_size
        # )

        print(cyan(f"Final mesh saved at: {final_mesh_path}"))

        return final_mesh_path


def best_fit_transform(A, B):
    '''
    Calculates the least-squares best-fit transform that maps corresponding points A to B in m spatial dimensions
    Input:
      A: Nxm numpy array of corresponding points
      B: Nxm numpy array of corresponding points
    Returns:
      T: (m+1)x(m+1) homogeneous transformation matrix that maps A on to B
      R: mxm rotation matrix
      t: mx1 translation vector
    '''

    assert A.shape == B.shape

    # get number of dimensions
    m = A.shape[1]

    # translate points to their centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B

    # rotation matrix
    H = np.dot(AA.T, BB)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)

    # special reflection case
    if np.linalg.det(R) < 0:
       Vt[m-1,:] *= -1
       R = np.dot(Vt.T, U.T)

    # translation
    t = centroid_B.T - np.dot(R,centroid_A.T)

    # homogeneous transformation
    T = np.identity(m+1)
    T[:m, :m] = R
    T[:m, m] = t

    return T, R, t