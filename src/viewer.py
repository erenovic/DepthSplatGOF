import torch
from colorama import Fore
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook

from pathlib import Path
from os import makedirs
import warnings
import threading

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_viewer_config
    from src.global_cfg import set_cfg
    from src.viser_viewer.gui import ViewerGui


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

    gaussians_cand = [ply for ply in plys_list if "gaussians" in ply.name]
    assert len(gaussians_cand) == 1, "Please provide a single gaussians ply file."
    gaussians_ply = gaussians_cand[0]

    meshes_cand = [ply for ply in plys_list if "mesh" in ply.name]
    assert len(meshes_cand) == 1, "Please provide a single mesh ply file."
    mesh_ply = meshes_cand[0]

    cameras_dir = cfg.ply_dir / "context_views"

    viser_viewer = ViewerGui(
        gaussians_ply, 
        mesh_ply, 
        cameras_dir,
        max_sh_degree=cfg.sh_degree,
        device=torch.device("cuda"),
    )
    viser_viewer.set_gui()
    viser_viewer.run_visualizer()

    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    view_scene()
