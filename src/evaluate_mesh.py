import numpy as np
from pathlib import Path
import glob
import json
from PIL import Image
from jaxtyping import install_import_hook
import json
import torch
import hydra
import warnings
from omegaconf import DictConfig
import trimesh
import os


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.logging import cyan
    from src.evaluation.mesh_evaluation_utils import (
        get_estimated_mesh_points,
        get_downsample_mask,
        get_frustum_mask,
        get_observed_points,
        calculate_chamfer_distance,
        write_vis_pcd
    )


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def evaluate_mesh(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # scene_parent_dir is the parent directory of the scenes estimated
    scene_parent_dir = cfg.meshing.mesh_evaluation_cfg.scene_parent_dir
    dataset_dir = cfg.dataset.roots[0]  # Assumes only one dataset root path is used
    index_path = cfg.dataset.view_sampler.index_path

    # Assumes the dataset name is in the format `camera_{dataset}`
    dataset = cfg.dataset.name.split("_")[-1]

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(scene_parent_dir.glob("*"))]
    
    # Load index json file
    with open(index_path, 'r') as f:
        index = json.load(f)

    for scene_dir in scene_dirs:
        for test_dir in scene_dir.iterdir():

            scene_id = scene_dir.name
            test_num = test_dir.name
            current_test_id = "_".join([scene_id, test_num])

            # Find the context and target view ids, there might be a slight mismatch in ids
            # e.g., scene0707 and scene0707_00
            for index_scene_id_with_test_num in index.keys():

                if current_test_id == index_scene_id_with_test_num:
                    # TODO: Handle multiple context and target views
                    _index = index[current_test_id]

                    if isinstance(_index, list):
                        context_view_ids = _index[0]["context"]
                    else:
                        context_view_ids = _index["context"]
                    
                    break
            
            print(cyan(f"Context view ids: {context_view_ids}"))
        
            # Find the estimated mesh path
            estimated_mesh_path = test_dir / "mesh_binary_search_7.ply"

            if dataset == "scannet":
                from src.evaluation.scannet_mesh_evaluator import ScannetMeshEvaluator as MeshEvaluator
            elif dataset == "gof":
                from src.evaluation.dtu_mesh_evaluator import (
                    DTUMeshEvaluator as MeshEvaluator,
                    best_fit_transform
                )
            else:
                raise ValueError(f"Invalid dataset: {dataset}")

            image_shape = tuple(cfg.dataset.image_shape)
            mesh_evaluator = MeshEvaluator(cfg.meshing.mesh_evaluation_cfg, estimated_mesh_path)
            gt_pcd_path, intrinsics, extrinsics = mesh_evaluator.get_gt(
                dataset_dir, scene_id, scene_dir, context_view_ids, image_shape
            )
            mesh_evaluator.set_stl_pcd(gt_pcd_path)
            mesh_evaluator.set_observation_mask(int(scene_id.split("_")[0][4:]))
            mesh_evaluator.set_above_plane_mask(int(scene_id.split("_")[0][4:]))

            print(cyan(f"Cleaning mesh for {scene_dir}"))

            clean_mesh_path = mesh_evaluator.clean_mesh(
                dataset_dir=dataset_dir,
                scan_id=int(scene_id.split("_")[0][4:]),
                imgs_idx=context_view_ids,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                img_shape=image_shape
            )
            mesh_evaluator.set_estimated_mesh(clean_mesh_path)

            print(cyan(f"Calculating chamfer distance for {scene_dir}"))

            # parent_dir = mesh_evaluator.evaluate_mesh(
            #     intrinsics=intrinsics.numpy(),
            #     extrinsics=extrinsics.numpy(),
            #     context_view_ids=context_view_ids,
            #     image_shape=image_shape,
            # )

            points = extrinsics[:, :3, 3].numpy()

            gt_points = mesh_evaluator.load_calibration_points(scene_dir, points)
            gt_points = gt_points[:points.shape[0]]

            # align the scale of two point clouds
            scale_points = np.linalg.norm(points - points.mean(axis=0), axis=1).mean()
            scale_gt_points = np.linalg.norm(gt_points - gt_points.mean(axis=0), axis=1).mean()
            
            points = points * scale_gt_points / scale_points

            _, r, t = best_fit_transform(points, gt_points)

            mesh = trimesh.load(str(clean_mesh_path))

            # align the mesh
            mesh.vertices = mesh.vertices * scale_gt_points / scale_points
            mesh.vertices = mesh.vertices @ r.T + t
            
            aligned_mesh_file = test_dir / "aligned.ply"
            mesh.export(str(aligned_mesh_file))

            # evaluate
            out_dir = test_dir / "test"
            scan = scene_id.split("_")[0][4:]

            os.makedirs(out_dir, exist_ok=True)
            
            cmd = (
                f"python -m src.dtu_eval.eval --data {aligned_mesh_file} --scan {scan} "
                f"--mode mesh --dataset_dir {str(dataset_dir)} --vis_out_dir {out_dir}"
            )
            print(cmd)
            os.system(cmd)

            print(cyan(f"Completed chamfer distance calculation for Scene `{scene_id}`"))
            print(cyan(f"Results saved in {str(out_dir)}"))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    evaluate_mesh()