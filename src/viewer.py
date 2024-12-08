import torch
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook

import warnings
import json
import trimesh
import numpy as np

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_viewer_config
    from src.global_cfg import set_cfg
    from src.viser_viewer.gui import ViewerGui
    from src.logging import cyan
    from src.dataset import get_dataset
    from src.dataset.camera_datasets.camera_dataset import CameraDataset
    from src.model.types import Gaussians

@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="viewer",
)
def view_scene(cfg_dict: DictConfig):
    cfg = load_typed_viewer_config(cfg_dict)
    set_cfg(cfg_dict)
    
    assert cfg.scene_dir is not None, "Please provide a scene_dir to view the scene."

    set_id = cfg.scene_dir.parent.parent.name

    print(cyan(f"Checking folder {cfg.scene_dir} for ply files."))

    gaussian_path = cfg.scene_dir / "gaussians.ply"
    assert gaussian_path.exists(), "Please provide a gaussians.ply file."

    mesh_path = cfg.scene_dir / "gof_mesh" / "final_mesh.ply"
    assert mesh_path.exists(), "Please provide a final_mesh.ply file."

    mesh_extraction_details_path = cfg.scene_dir / "visual" / "rendering_results.json"

    with open(mesh_extraction_details_path, "r") as f:
        extraction_details = json.load(f)

    context_view_ids = extraction_details["context_indices"]
    scene_id_full = extraction_details["scene_id"]
    scene_id = "_".join(scene_id_full.split("_")[:-1])
    test_num = scene_id_full.split("_")[-1]

    print(cyan(f"Context view ids: {context_view_ids}"))

    dataset: CameraDataset = get_dataset(cfg.dataset, "test", step_tracker=None, set_id=set_id)

    ctxt_cameras, _, _, _ = dataset.get_cameras_from_indices(
        scene_id, 
        test_num, 
        context_view_ids,   # Repeated because other cams not required
        context_view_ids,
        context_view_ids
    )

    gaussians = Gaussians.load_ply(
        max_sh_degree=cfg.sh_degree, 
        path=gaussian_path, 
        device=torch.device("cuda")
    )
    mesh = trimesh.load(mesh_path)
    mesh.vertices = dataset.scale_vertices(mesh.vertices, ctxt_cameras[0].scale_matrix)

    viser_viewer = ViewerGui(
        gaussians=gaussians, 
        mesh=mesh, 
        cameras=ctxt_cameras,
        device=torch.device("cuda"),
    )
    viser_viewer.set_gui()
    viser_viewer.run_visualizer()

    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    view_scene()
