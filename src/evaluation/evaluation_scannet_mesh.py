from PIL import Image
import glob
from pathlib import Path

from src.dataset.camera_dataset_scannet import CameraDatasetScannet


def get_scannet_gt(
    gt_scene_dirs: list[Path], 
    scene_id: str, 
    scene_dir: Path, 
    context_view_ids: list[int | str]
):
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
    intrinsics = intrinsics[context_view_ids].numpy()
    extrinsics = extrinsics[context_view_ids].numpy()

    # Load sample image
    image_path = gt_scene_dir / "data" / "color" / "0.jpg"
    image = Image.open(image_path)
    image_shape = image.size[::-1]  # (w, h) -> (h, w)

    return gt_mesh_path, intrinsics, extrinsics, image_shape