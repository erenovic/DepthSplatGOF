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
import re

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

    set_id = cfg_dict.get("set_id", None)
    
    iteration = int(Path(cfg.meshing.model_path).stem.split("_")[-1])    

    if set_id is None:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}" / "all"
    else:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}" / set_id

    scene_dirs: list[Path] = [Path(p) for p in sorted(root_save_dir.glob("*")) if p.is_dir()]
    scene_dirs = sorted(scene_dirs, key=lambda x: int(re.search(r'\d+', str(x.name)).group()))

    for scene_dir in scene_dirs:
        if not scene_dir.is_dir(): continue

        for test_dir in scene_dir.iterdir():
            if not test_dir.is_dir(): continue

            print(cyan(f"TSDF Fusion at {test_dir}..."))

            depths_dict = np.load(test_dir / "depths.npy", allow_pickle=True).item()

            depths = depths_dict["depths"]
            extrinsics = depths_dict["extrinsics"]
            intrinsics = depths_dict["intrinsics"]
            img_ids = depths_dict["img_ids"]
            img_shape = depths_dict["img_shape"]
    
            print(f"Depths have shape: {depths.shape}")
    
            save_dir = test_dir / "tsdf_mesh"
            makedirs(save_dir, exist_ok=True)

            ####### Extract the mesh ####################
            torch.cuda.synchronize()
            mesh_time = time.time()

            mesh_path = tsdf_fusion(
                render_path=save_dir,
                cam_poses=extrinsics,
                cam_intrinsics=intrinsics,
                depths=depths,
                use_gpu=True
            )

            torch.cuda.synchronize()
            mesh_time = time.time() - mesh_time

            print(cyan(f"Extracted mesh successfully..."))

            mesh = trimesh.load(mesh_path)
            num_vertices = np.asarray(mesh.vertices).shape[0]
            num_faces = np.asarray(mesh.faces).shape[0]
            
            # Get GPU model for logging
            gpu_model = torch.cuda.get_device_name(0)

            # Save camera indices as a json file for context, target and mesh cameras
            results = {
                "method": "tsdf",
                "scene_id": scene_dir.name,
                "num_context_views": len(depths),
                "mesh_time": mesh_time,
                "mesh_info": {
                    "num_vertices": num_vertices,
                    "num_faces": num_faces
                },
                "gpu_model": gpu_model,
                "img_ids": img_ids,
                "img_shape": img_shape,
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
