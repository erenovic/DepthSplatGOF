import torch
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook
from pathlib import Path
from os import makedirs
import warnings
import numpy as np
import json
import time
import trimesh
from einops import rearrange, einsum

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.logging import cyan
    from src.global_cfg import set_cfg
    
    from src.dataset.camera_datasets.camera import patch_shim
    from src.dataset import get_dataset
    from src.surfacing.extract_mesh_tsdf import tsdf_fusion
    from src.geometry.projection import sample_image_grid, homogenize_points


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def extract_and_save_meshes(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    
    iteration = int(Path(cfg.meshing.model_path).stem.split("_")[-1])    
    root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}"
    
    ####### Get the dataset #####################
    dataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    for iteration, (ctxt_cameras, tgt_cameras, mesh_cameras, test_num) in enumerate(dataset, 1):
        ctxt_cameras = patch_shim(
            ctxt_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )
        tgt_cameras = patch_shim(
            tgt_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )
        mesh_cameras = patch_shim(
            mesh_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )

        print(f" -- Near: {ctxt_cameras[0].znear.item()}, Far: {ctxt_cameras[0].zfar.item()}")
        print(f" -- Image shape: {ctxt_cameras[0].image_height} x {ctxt_cameras[0].image_width}")
        print(f" -- Scale min/max: {cfg.model.encoder.gaussian_adapter.gaussian_scale_min} / {cfg.model.encoder.gaussian_adapter.gaussian_scale_max}")
        
        scene = "_".join(ctxt_cameras[0].image_name.split("_")[:-1])
        scene_id_w_test_num = f"{scene}_{test_num}"
        print(cyan(f"{iteration}. Reconstructing scene {scene_id_w_test_num}..."))

        save_dir = root_save_dir / scene / test_num / "tsdf_mesh"
        makedirs(save_dir, exist_ok=True)

        ####### Extract the mesh ####################
        torch.cuda.synchronize()
        mesh_time = time.time()

        depths: np.ndarray = np.load(save_dir.parent / "depths.npy")
        print(cyan(f"Depths have shape: {depths.shape}"))

        # # Depths were normalized with z dimension, now normalize them with norm instead of z
        # # Get camera-space ray directions.
        # H, W = ctxt_cameras[0].image_height, ctxt_cameras[0].image_width
        # intrinsics = torch.stack([camera.intrinsics for camera in ctxt_cameras], dim=0)
        # xy_ray, _ = sample_image_grid((H, W), device=intrinsics.device)
        # coordinates = rearrange(homogenize_points(xy_ray), "h w d -> (h w) d")
        # directions = einsum(intrinsics.inverse(), coordinates, "v i j, r j -> v r i")
        # directions = rearrange(directions, "v (h w) d -> v h w d", h=H, w=W)
        # depths = depths * (directions[..., -1] / directions.norm(dim=-1)).cpu().numpy()

        mesh_path = tsdf_fusion(
            render_path=save_dir,
            views=ctxt_cameras,
            depths=depths,
            use_gpu=True
        )

        torch.cuda.synchronize()
        mesh_time = time.time() - mesh_time

        print(cyan(f"Extracted mesh for {scene_id_w_test_num} to {mesh_path}. Quitting successfully..."))

        mesh = trimesh.load(mesh_path)
        num_vertices = np.asarray(mesh.vertices).shape[0]
        num_faces = np.asarray(mesh.faces).shape[0]
        
        # Get GPU model for logging
        gpu_model = torch.cuda.get_device_name(0)

        # Save camera indices as a json file for context, target and mesh cameras
        results = {
            "scene_id": scene_id_w_test_num,
            "image_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
            "num_context_views": len(ctxt_cameras),
            "num_gaussians": None,
            "mesh_time": mesh_time,
            "mesh_info": {
                "num_vertices": num_vertices,
                "num_faces": num_faces
            },
            "gpu_model": gpu_model,
            "context_indices": [camera.uid for camera in ctxt_cameras],
            "target_indices": [camera.uid for camera in tgt_cameras],
            "mesh_indices": [camera.uid for camera in mesh_cameras],
            "near": ctxt_cameras[0].znear.item(),
            "far": ctxt_cameras[0].zfar.item(),
        }
        with open(save_dir / "mesh_results.json", "w") as f:
            json.dump(results, f, indent=4)

        # Empty cache at the end of each scene reconstruction
        torch.cuda.empty_cache()
        
        # breakpoint()
    

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    extract_and_save_meshes()
