from pathlib import Path
import json
from jaxtyping import install_import_hook
import json
import torch
import hydra
import warnings
from omegaconf import DictConfig
import os
import numpy as np
import trimesh
import re

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.logging import cyan
    from src.mesh_evaluation.mesh_evaluation_utils import best_fit_transform


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def evaluate_mesh(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    set_id = cfg_dict.get("set_id", None)

    is_gof = False

    # scene_parent_dir is the parent directory of the scenes estimated
    scene_parent_dir = cfg.meshing.mesh_evaluation_cfg.scene_parent_dir
    dataset_dir = cfg.dataset.roots[0]  # Assumes only one dataset root path is used

    # Assumes the dataset name is in the format `camera_{dataset}`
    dataset = cfg.dataset.name.split("_")[-1]

    # Iterate over scenes in the args.scene_parent_dir
    set_dirs: list[Path] = [Path(p) for p in sorted(scene_parent_dir.glob("*")) if p.is_dir()]
    set_dirs = sorted(set_dirs, key=lambda x: int(re.search(r'\d+', str(x.name)).group()))

    for set_dir in [s for s in set_dirs if (set_id is None) or (s.name == set_id)]:
        
        scene_dirs: list[Path] = [Path(p) for p in sorted(set_dir.glob("*")) if p.is_dir()]
        scene_dirs = sorted(scene_dirs, key=lambda x: int(re.search(r'\d+', str(x.name)).group()))
        
        for scene_dir in scene_dirs:
            for test_dir in scene_dir.iterdir():
                for mesh_dir in test_dir.iterdir():
                    
                    if not mesh_dir.is_dir(): continue
                    if "mesh" not in mesh_dir.name: continue

                    mesh_info_path = mesh_dir / "mesh_results.json"
                    estimated_mesh_path = mesh_dir / "final_mesh.ply"
                    
                    scene_id = scene_dir.name
                    test_num = test_dir.name
                    current_test_id = "_".join([scene_id, test_num])

                    print(cyan(f"Processing `{set_id}` Scene `{scene_id}`"))

                    with open(mesh_info_path, "r") as f:
                        extraction_details = json.load(f)

                    context_view_ids = extraction_details["img_ids"]
                    # near = extraction_details["near"]
                    # far = extraction_details["far"]
                    image_shape = tuple(extraction_details["img_shape"])
                    
                    print(cyan(f"Context view ids: {context_view_ids}"))
                    # print(cyan(f"Near: {near}, Far: {far}"))
                    print(cyan(f"Image shape: {image_shape}"))
                
                    if dataset == "scannet":
                        from src.mesh_evaluation.scannet_mesh_evaluator import (
                            ScannetMeshEvaluator as MeshEvaluator
                        )
                    elif dataset == "dtu":
                        from src.mesh_evaluation.dtu_mesh_evaluator import (
                            DTUMeshEvaluator as MeshEvaluator
                        )
                    else:
                        raise ValueError(f"Invalid dataset: {dataset}")

                    mesh_evaluator = MeshEvaluator(
                        cfg=cfg.meshing.mesh_evaluation_cfg, 
                        estimation_path=estimated_mesh_path,
                        set_idx=set_id
                    )
                    
                    print(cyan(f"Cleaning mesh for {test_dir}"))
                    print(f"Clean meshes with views {context_view_ids}")

                    clean_mesh_path = mesh_evaluator.clean_mesh(
                        scan_id=int(scene_id.split("_")[0][4:]),
                        imgs_idx=context_view_ids,
                        extrinsics=None,
                        intrinsics=None,
                        img_shape=image_shape,
                        is_gof=is_gof
                    )
                    print(cyan(f"Saved cleaned mesh to {clean_mesh_path}"))

                    print(cyan(f"Calculating chamfer distance for {test_dir}"))

                    # points = extrinsics[:, :3, 3].numpy()

                    # gt_points = mesh_evaluator.load_calibration_points(scene_dir, points)
                    # gt_points = gt_points[:points.shape[0]]

                    # # align the scale of two point clouds
                    # scale_points = np.linalg.norm(points - points.mean(axis=0), axis=1).mean()
                    # scale_gt_points = np.linalg.norm(gt_points - gt_points.mean(axis=0), axis=1).mean()
                    
                    # points = points * scale_gt_points / scale_points

                    # _, r, t = best_fit_transform(points, gt_points)

                    # mesh = trimesh.load(str(clean_mesh_path))

                    # # align the mesh
                    # mesh.vertices = mesh.vertices * scale_gt_points / scale_points
                    # mesh.vertices = mesh.vertices @ r.T + t

                    # aligned_mesh_file = test_dir / "aligned.ply"
                    # mesh.export(str(aligned_mesh_file))

                    # evaluate
                    out_dir = mesh_dir / "test"
                    scan = scene_id.split("_")[0][4:]

                    os.makedirs(out_dir, exist_ok=True)

                    mesh_evaluator.evaluate_mesh(
                        clean_mesh_path,
                        scan=scan,
                        dataset_dir=dataset_dir,
                        vis_out_dir=out_dir,
                        is_gof=is_gof
                    )
                    
                    print(cyan(f"Completed chamfer distance calculation for Scene `{scene_id}`"))
                    print(cyan(f"Results saved in {str(out_dir)}"))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    evaluate_mesh()