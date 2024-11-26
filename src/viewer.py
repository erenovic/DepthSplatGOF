import torch
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook

import warnings
import json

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
    from src.dataset.camera_dataset import CameraDataset


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="viewer",
)
def view_scene(cfg_dict: DictConfig):
    cfg = load_typed_viewer_config(cfg_dict)
    set_cfg(cfg_dict)

    assert cfg.ply_dir is not None, "Please provide a ply_dir to view the scene."
    
    plys_list = list(cfg.ply_dir.glob("*.ply"))

    print(cyan(f"Checking folder {cfg.ply_dir} for ply files."))
    print(cyan(f"Found {len(plys_list)} ply files."))
    
    gaussians_cand = [ply for ply in plys_list if "gaussians" in ply.name]
    assert len(gaussians_cand) == 1, "Please provide a single gaussians ply file."
    gaussians_ply = gaussians_cand[0]

    meshes_cand = [ply for ply in plys_list if "mesh" in ply.name]
    assert len(meshes_cand) == 1, "Please provide a single mesh ply file."
    mesh_ply = meshes_cand[0]

    mesh_extraction_details_path = cfg.ply_dir / "mesh_extraction_details.json"

    with open(mesh_extraction_details_path, "r") as f:
        extraction_details = json.load(f)

    context_view_ids = extraction_details["context_indices"]
    scene_id_full = extraction_details["scene_id"]
    scene_id = "_".join(scene_id_full.split("_")[:-1])
    test_num = scene_id_full.split("_")[-1]

    print(cyan(f"Context view ids: {context_view_ids}"))

    dataset: CameraDataset = get_dataset(cfg.dataset, "test", step_tracker=None)

    ctxt_cameras, _, _, _ = dataset.get_cameras_from_indices(
        scene_id, 
        test_num, 
        context_view_ids,   # Repeated because other cams not required
        context_view_ids,
        context_view_ids
    )

    viser_viewer = ViewerGui(
        gaussians_ply, 
        mesh_ply, 
        cameras=ctxt_cameras,
        max_sh_degree=cfg.sh_degree,
        device=torch.device("cuda"),
    )
    viser_viewer.set_gui()
    viser_viewer.run_visualizer()

    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    view_scene()
