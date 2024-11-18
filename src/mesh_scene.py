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
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.dataset import get_dataset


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
    dataset_dir = cfg.dataset.roots[0]  # Assumes only one dataset root path is used
    index_path = cfg.dataset.view_sampler.index_path

    dataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(scene_parent_dir.glob("*"))]
    
    # Load index json file
    with open(index_path, 'r') as f:
        index = json.load(f)

    for scene_dir in scene_dirs:

        if scene_dir.is_file(): continue

        device = torch.device("cuda")

        scene_gaussians = Gaussians(
            means=torch.empty(1, 0, 3).to(device),
            covariances=None,
            harmonics=torch.empty(1, 0, 3, 25).to(device),
            opacities=torch.empty(1, 0).to(device),
            scales=torch.empty(1, 0, 3).to(device),
            rotations=torch.empty(1, 0, 4).to(device),
            mask=None,
            filter_3D=None,
            view_ids=None
        )

        all_view_ids = []

        for test_dir in scene_dir.iterdir():

            if test_dir.name == "full_scene": continue
            if test_dir.is_file(): continue

            print(cyan(f"Adding {test_dir} Gaussians to full set of Gaussians"))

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

            all_view_ids.extend(context_view_ids)

            estimated_mesh_path = test_dir / "mesh_binary_search_7.ply"
            estimated_gaussians_path = test_dir / "gaussians.ply"

            gaussians = Gaussians.load_ply(
                max_sh_degree=4,
                path=estimated_gaussians_path,
                device=torch.device("cuda")
            )
            scene_gaussians.merge(gaussians)

        full_scene_dir = scene_dir / "full_scene"
        os.makedirs(full_scene_dir, exist_ok=True)

        scene_gaussians.export_ply(full_scene_dir / "merged_gaussians.ply")

        torch.cuda.synchronize()
        mesh_time = time.time()

        all_cameras = dataset.get_scene_cameras(scene_id, all_view_ids)

        ctxt_cameras = [all_cameras[idx] for idx in all_view_ids]

        marching_tetrahedra_with_binary_search(
            render_path=full_scene_dir,
            context_views=ctxt_cameras,
            views=all_cameras,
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


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    merge_gaussians()