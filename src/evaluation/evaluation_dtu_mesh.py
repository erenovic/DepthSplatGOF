from PIL import Image
import glob
from pathlib import Path
import numpy as np
import cv2

from src.dataset.dataset_re10k import DatasetRE10k


def get_dtu_gt(
    gt_scene_dirs: list[Path], 
    scene_id: str, 
    scene_dir: Path, 
    context_view_ids: list[int | str]
):
    raise NotImplementedError("DTU dataset is not supported yet.")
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
    extrinsics, intrinsics = DatasetRE10k.convert_poses(gt_scene_dir, img_shape=(1, 1))
    intrinsics = intrinsics[context_view_ids].numpy()
    extrinsics = extrinsics[context_view_ids].numpy()

    # Load sample image
    image_path = gt_scene_dir / "data" / "color" / "0.jpg"
    image = Image.open(image_path)
    image_shape = image.size[::-1]  # (w, h) -> (h, w)

    return gt_mesh_path, intrinsics, extrinsics, image_shape


def load_dtu_calibration_camera(DTU: Path):
    """
    Load camera calibration matrices from the DTU dataset.
    Args:
        DTU (Path): Path to the DTU dataset (just before Calibration folder).

    Returns:
        camtoworlds (List[np.ndarray]): List of c2w matrices.
    """

    # Load projection matrix from file.
    camtoworlds = []
    for i in range(1, 64+1):
        fname = DTU / f'Calibration/cal18/pos_{i:03d}.txt'

        projection = np.loadtxt(fname, dtype=np.float32)

        # Decompose projection matrix into pose and camera matrix.
        camera_mat, rot_mat, t = cv2.decomposeProjectionMatrix(projection)[:3]
        camera_mat = camera_mat / camera_mat[2, 2]
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rot_mat.transpose()
        pose[:3, 3] = (t[:3] / t[3])[:, 0]
        pose = pose[:3]
        camtoworlds.append(pose)
    return camtoworlds


def best_fit_transform(A, B):
    '''
    Taken from:
    https://github.com/autonomousvision/gaussian-opacity-fields/blob/main/evaluate_dtu_mesh.py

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