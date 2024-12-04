from pathlib import Path
import json
from jaxtyping import install_import_hook
import json
import torch
import hydra
import warnings
from omegaconf import DictConfig
import os
import time


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.logging import cyan
    from src.model.types import Gaussians
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search, get_frustum_mask
    from src.dataset.camera_datasets.camera_dataset import CameraDataset
    from src.dataset import get_dataset
    from gaussian_hierarchy import create_hierarchy_and_merge


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def merge_gaussians(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # scene_parent_dir is the parent directory of the scenes estimated
    scene_parent_dir = cfg.meshing.mesh_evaluation_cfg.scene_parent_dir

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(scene_parent_dir.glob("*"))]

    dataset: CameraDataset = get_dataset(cfg.dataset, "test", step_tracker=None)

    for scene_dir in scene_dirs:

        if scene_dir.is_file(): continue

        print(cyan(f"Processing scene: {scene_dir}"))

        device = torch.device("cuda")

        scene_gaussians = Gaussians(
            means=torch.empty(1, 0, 3).to(device),
            covariances=None,
            harmonics=torch.empty(1, 0, 3, 25).to(device),
            opacities=torch.empty(1, 0).to(device),
            scales=torch.empty(1, 0, 3).to(device),
            rotations=torch.empty(1, 0, 4).to(device),
            probabilities=None,
            mask=None,
            filter_3D=None,
            view_ids=None
        )

        full_scene_dir = scene_dir / "full_scene"
        os.makedirs(full_scene_dir, exist_ok=True)
        
        ctxt_cameras = []
        tgt_cameras = []
        mesh_cameras = []
        test_nums = []

        for test_dir in scene_dir.iterdir():

            if test_dir.name == "full_scene": continue
            if test_dir.is_file(): continue

            mesh_extraction_details_path = test_dir / "mesh_extraction_details.json"
            with open(mesh_extraction_details_path, "r") as f:
                extraction_details = json.load(f)

            context_view_ids = extraction_details["context_indices"]
            target_view_ids = extraction_details["target_indices"]
            mesh_view_ids = extraction_details["mesh_indices"]
            scene_id_full = extraction_details["scene_id"]
            scene_id = "_".join(scene_id_full.split("_")[:-1])
            test_num = scene_id_full.split("_")[-1]
            test_nums.append(test_num)
            
            test_ctxt_cameras, test_tgt_cameras, test_mesh_cameras, _ = (
                dataset.get_cameras_from_indices(
                    scene_id, 
                    test_num, 
                    context_view_ids, 
                    target_view_ids, 
                    mesh_view_ids
                )
            )

            ctxt_cameras.extend(test_ctxt_cameras)
            tgt_cameras.extend(test_tgt_cameras)
            mesh_cameras.extend(test_mesh_cameras)

            estimated_gaussians_path = test_dir / "gaussians.ply"

            gaussians = Gaussians.load_ply(
                max_sh_degree=4,
                path=estimated_gaussians_path,
                device=torch.device("cuda")
            )

            means = gaussians.means[0]
            mask = get_frustum_mask(
                means, 
                view_ids=None, 
                cameras=test_ctxt_cameras, 
                near=test_ctxt_cameras[0].znear.item(),
                far=test_ctxt_cameras[0].zfar.item()
            )
            mask_indices = torch.where(mask)[0]
            gaussians = gaussians.subsample(mask_indices)

            print(cyan(f"Adding {len(gaussians)} Gaussians from {scene_id_full}"))
            scene_gaussians.merge(gaussians)

        print(cyan(f"Merged {len(scene_gaussians)} Gaussians"))
        scene_gaussians = create_hierarchy_and_merge(scene_gaussians, depth=1)

        scene_gaussians.export_ply(full_scene_dir / "merged_gaussians.ply")

        ctxt_cameras = list({camera.uid: camera for camera in ctxt_cameras}.values())
        tgt_cameras = list({camera.uid: camera for camera in tgt_cameras}.values())
        mesh_cameras = list({camera.uid: camera for camera in mesh_cameras}.values())

        torch.cuda.synchronize()
        mesh_time = time.time()

        marching_tetrahedra_with_binary_search(
            render_path=full_scene_dir,
            context_views=ctxt_cameras,
            views=mesh_cameras,
            gaussians=scene_gaussians,
            background=torch.tensor([0.0, 0.0, 0.0]).to(gaussians.means.device),
            kernel_size=0.0,
            scale_invariant=cfg.model.decoder.scale_invariant,
            filter_mesh=cfg.meshing.filter_mesh,
            texture_mesh=cfg.meshing.texture_mesh,
            n_binary_steps=cfg.meshing.n_binary_steps,
        )

        torch.cuda.synchronize()
        mesh_time = time.time() - mesh_time

        # Get GPU model for logging
        gpu_model = torch.cuda.get_device_name(0)

        num_gaussians = (
            gaussians.mask.sum().item() if gaussians.mask is not None else len(gaussians)
        )

        # Save camera indices as a json file for context, target and mesh cameras
        results = {
            "scene_id": scene_id + "_fullscene",
            "test_nums": test_nums,
            "image_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
            "num_context_views": len(ctxt_cameras),
            "num_gaussians": num_gaussians,
            "visual_metrics": {
                "psnr": None,
                "ssim": None,
                "lpips": None
            },
            "encoder_time": None,
            "mesh_time": mesh_time,
            "gpu_model": gpu_model,
            "context_indices": [camera.uid for camera in ctxt_cameras],
            "target_indices": [camera.uid for camera in tgt_cameras],
            "mesh_indices": [camera.uid for camera in mesh_cameras],
            "near": ctxt_cameras[0].znear.item(),
            "far": ctxt_cameras[0].zfar.item(),
        }
        with open(full_scene_dir / "mesh_extraction_details.json", "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    merge_gaussians()