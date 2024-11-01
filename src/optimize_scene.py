import torch
from colorama import Fore
import hydra
from omegaconf import DictConfig

from typing import Dict
from pathlib import Path
from PIL import Image
from torchvision import transforms as tf
from jaxtyping import Float, install_import_hook
from io import BytesIO
from einops import rearrange
from os import makedirs
import warnings
import numpy as np
from einops import rearrange

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config, RootCfg
    from src.global_cfg import set_cfg
    from src.logging import cyan
    
    from src.dataset.camera import Camera, patch_shim
    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
    from src.gof_binding.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.model.encoder import get_encoder
    from src.model.decoder import get_decoder
    from src.dataset import get_dataset
    from src.visualization.layout import hcat, vcat, add_border
    from src.visualization.annotation import add_label
    from src.misc.image_io import prep_image
    from src.visualization.vis_entropy import entropy_map
    from src.visualization.vis_depth import depth_map, viz_depth_tensor
    from src.gof_binding.load_save_utils import load_model


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def optimize_scene(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    ####### Get the encoder #####################
    encoder = load_model(cfg_dict, cfg, load_decoder=False)["encoder"]

    ####### Get the dataset #####################
    dataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    root_save_dir =  (
        Path(cfg_dict.output_dir) /
        cfg.dataset.view_sampler.index_path.name.split(".")[0] /
        f"iter_{cfg_dict['iteration']}"
    )

    for (ctxt_cameras, optimization_cameras) in dataset:
        ctxt_cameras = patch_shim(
            ctxt_cameras, encoder.cfg.shim_patch_size * encoder.cfg.downscale_factor
        )
        scene = ctxt_cameras[0].image_name.split("_")[0]
        save_dir = root_save_dir / scene / f"iter_{cfg_dict['iteration']}"
        makedirs(save_dir, exist_ok=True)
        
        ####### Initialize the gaussians ######################
        gaussians, _ = encoder.get_gaussians_from_camera(ctxt_cameras)

        num_gaussians = (
            gaussians.mask.sum().item()
            if gaussians.mask is not None
            else gaussians.means.shape[1]
        )
        print("Active number of Gaussians at initialization:", num_gaussians)

        ####### Optimize the scene ######################
        # TODO
        optimized_gaussians = run_gof_optimization(gaussians, cameras)

        ####### Save gaussians as .ply file #############
        # TODO

        ####### Extract and save the mesh ###############

    
if __name__ == "__main__":
    # # Set up command line argument parser
    # parser = ArgumentParser(description="Testing script parameters")
    # parser.add_argument("--iteration", default=30000, type=int)
    # parser.add_argument("--scene_id", type=str, default="93b36a54151e085e")
    # parser.add_argument("--data_dir", type=str, default="datasets/re10k/test")
    # parser.add_argument("--model_dir", type=str)
    # parser.add_argument("--quiet", action="store_true")
    # parser.add_argument("--filter_mesh", action="store_true")
    # parser.add_argument("--texture_mesh", action="store_true")

    # args = parser.parse_args()

    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    optimize_scene()
