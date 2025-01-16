from PIL import Image
from pathlib import Path

from src.dataset.camera_datasets.camera_dataset_scannetpp import CameraDatasetScannetPP


def get_scannetpp_gt(
    gt_scene_dirs: list[Path], 
    scene_id: str, 
    scene_dir: Path, 
    context_view_names: list[int | str]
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
    gt_mesh_path = list(
        (gt_scene_dir.parent.parent / "data" / gt_scene_dir.name / "scans").glob("*_0.05.ply")
    )

    assert len(gt_mesh_path) == 1, \
        f"Multiple or no clean mesh paths found for {gt_scene_dir}"
    
    gt_mesh_path = gt_mesh_path[0]

    gt_image_paths = list(CameraDatasetScannetPP.color_dir(gt_scene_dir).glob("*.JPG"))
    gt_image_paths = CameraDatasetScannetPP.sort_paths(gt_image_paths)

    # Find the camera view parameters
    intrinsics, _, extrinsics = CameraDatasetScannetPP.convert_poses(
        gt_scene_dir, gt_image_paths, img_shape=(1, 1), depth_shape=None
    )

    context_view_ids = [
        gt_image_paths.index(CameraDatasetScannetPP.color_dir(gt_scene_dir) / ctxt_file) 
        for ctxt_file in context_view_names
    ]

    intrinsics = intrinsics[context_view_ids].numpy()
    extrinsics = extrinsics[context_view_ids].numpy()

    # Load sample image
    image = Image.open(gt_image_paths[0])
    image_shape = image.size[::-1]  # (w, h) -> (h, w)

    return gt_mesh_path, intrinsics, extrinsics, image_shape