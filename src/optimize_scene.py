import torch
import hydra
from omegaconf import DictConfig

import glob
from pathlib import Path
from jaxtyping import install_import_hook
from os import makedirs
import warnings
import numpy as np
from einops import rearrange
from pytorch_lightning.loggers.wandb import WandbLogger
from omegaconf import DictConfig, OmegaConf
import wandb
import shutil

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.logging import cyan, set_logger
    
    from src.dataset.camera import patch_shim
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.dataset import get_dataset
    from src.misc.LocalLogger import LocalLogger
    from src.gof_binding.load_save_utils import load_model
    from src.gof_binding.scene.gaussian_model import GaussianModel, fetchPly
    from src.gof_binding.training import training
    from src.dataset.camera import calculate_cameras_extent
    from src.model.types import Gaussians
    from src.extract_mesh import save_model_depth_and_normal
    from src.dataset.camera_dataset import CameraDataset


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def optimize_scene(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    finetuning_cfg = cfg.finetuning

    torch.manual_seed(cfg.data_loader.test.seed)
    np.random.seed(cfg.data_loader.test.seed)

    checkpoint_provided = finetuning_cfg.checkpoint_path is not None
    ply_path_provided = finetuning_cfg.ply_path is not None
    model_path_provided = finetuning_cfg.model_path is not None

    assert (
        checkpoint_provided + ply_path_provided + model_path_provided
    ) <= 1, (
        "At most one of the following should be provided: "
        "checkpoint, ply_path, model_path"
    )

    ####### Get the encoder #####################
    # Folder format: data/time/dtu_results/mesh/nctxt3/iter_190000/scene_id/test_num/model_path
    if model_path_provided:
        print(cyan(f"Loading model from {finetuning_cfg.model_path}..."))
        loaded_model = load_model(
            finetuning_cfg.model_path, 
            cfg, load_decoder=True
        )
        encoder = loaded_model["encoder"]
        decoder = loaded_model["decoder"]

        base_dir = finetuning_cfg.model_path.parent.parent
        test_num = finetuning_cfg.model_path.parent.stem
        method_prefix = test_num + "_" + "finetune_model"

    elif ply_path_provided:
        print(cyan(f"Loading initial Gaussians from {finetuning_cfg.ply_path}..."))
        base_dir = finetuning_cfg.ply_path.parent.parent
        test_num = finetuning_cfg.ply_path.parent.stem
        method_prefix = test_num + "_" + "finetune_checkpoint"
        
    else:
        # TODO: Need to add ply support here!
        print(cyan("Optimizing Gaussians from base point cloud"))
        base_dir = Path("output")
        method_prefix = "finetune_base"

    if cfg_dict.output_dir:
        root_save_dir = Path(cfg_dict.output_dir)
    else:
        root_save_dir = base_dir / method_prefix

    ####### Get the dataset #####################
    # Set scene_id from folder system
    scene_id = finetuning_cfg.ply_path.parent.parent.stem
    cfg.dataset.scene_ids=[scene_id + "_" + test_num]
    dataset: CameraDataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    for (ctxt_cameras, tgt_cameras, optimization_cameras, test_num) in dataset:
        ctxt_cameras = patch_shim(
            ctxt_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )
        tgt_cameras = patch_shim(
            tgt_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )
        optimization_cameras = patch_shim(
            optimization_cameras, cfg.model.encoder.shim_patch_size * cfg.model.encoder.downscale_factor
        )

        scene = ctxt_cameras[0].image_name.split("_")[0]
        print(cyan(f"Optimizing scene {scene}..."))

        save_dir = root_save_dir
        makedirs(save_dir, exist_ok=True)

        logger = set_logger(cfg_dict, save_dir)
        
        _, cameras_extent = calculate_cameras_extent(
            torch.stack([cam.camera_center for cam in optimization_cameras])
        )

        gaussian_model = GaussianModel(finetuning_cfg.dataset.sh_degree)
        device = torch.device("cuda")

        background = torch.tensor([1.0, 1.0, 1.0], device=device) 
        background = (0 * background) if not finetuning_cfg.dataset.white_background else background

        ####### Initialize the gaussians ######################
        if finetuning_cfg.model_path:
            print(cyan("Using generalizable initialization..."))
            gaussians, visualization_dump = encoder.get_gaussians_from_camera(ctxt_cameras)
            sh_degree = int(np.sqrt(gaussians.harmonics.shape[-1]) - 1)
            gaussian_model.load_from_gaussians(gaussians, spatial_lr_scale=cameras_extent)
            gaussian_model.active_sh_degree = sh_degree

            model_output_dir = save_dir / "depth_and_normal"
            makedirs(model_output_dir, exist_ok=True)

            save_model_depth_and_normal(
                decoder=decoder,
                gaussians=gaussians,
                visualization_dump=visualization_dump,
                ctxt_cameras=ctxt_cameras,
                tgt_cameras=tgt_cameras,
                save_dir=model_output_dir
            )

            del encoder
            del decoder
            torch.cuda.empty_cache()

            marching_tetrahedra_with_binary_search(
                save_dir / "mesh_before_optim",
                optimization_cameras,
                gaussians,
                background,
                scale_invariant=cfg.model.decoder.scale_invariant,
                kernel_size=0.0,
                filter_mesh=cfg.meshing.filter_mesh,
                texture_mesh=cfg.meshing.texture_mesh,
            )
        else:
            if finetuning_cfg.ply_path is not None:
                print(cyan(f"Loading PLY file from {finetuning_cfg.ply_path}..."))
                gaussian_model.load_from_gaussians(
                    Gaussians.load_ply(
                        max_sh_degree=finetuning_cfg.dataset.sh_degree,
                        path=finetuning_cfg.ply_path,
                        device=device
                    ), 
                    spatial_lr_scale=cameras_extent
                )
            else:
                print(cyan("Initializing from COLMAP..."))
                colmap_scenes = glob.glob(f"{finetuning_cfg.colmap_dir}/*")
                current_scene_cands = [
                    scene_cand for scene_cand in colmap_scenes if (scene in scene_cand)
                ]
                
                if len(current_scene_cands) == 0:
                    print(f"No scene found for {scene}!")
                    shutil.rmtree(save_dir, ignore_errors=True)
                    continue

                pcd = fetchPly(Path(current_scene_cands[0]) / "points3D.ply")
                gaussian_model.create_from_pcd(
                    pcd, cameras_extent, 
                    ctxt_cameras[0].raw_image_shape, 
                    (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width)
                )
                
        ####### Set up the training ######################
        gaussian_model.training_setup(finetuning_cfg.optimization)

        first_iter = 0
        if finetuning_cfg.checkpoint_path:
            print(cyan(f"Loading checkpoint from {finetuning_cfg.checkpoint_path}..."))
            (model_params, first_iter) = torch.load(finetuning_cfg.checkpoint_path)
            gaussian_model.restore(model_params, finetuning_cfg.optimization)

        # num_gaussians = (
        #     gaussians.mask.sum().item()
        #     if gaussians.mask is not None
        #     else gaussians.means.shape[1]
        # )
        # print("Active number of Gaussians at initialization:", num_gaussians)

        ####### Optimize the scene ######################
        optimized_gaussians = training(
            finetuning_cfg,
            gaussian_model, 
            optimization_cameras,
            background,
            cameras_extent=cameras_extent,
            save_dir=save_dir,
            logger=logger,
            is_save_images=True,
            first_iter=first_iter,
        )

        optimized_gaussians = Gaussians(
            optimized_gaussians.get_xyz.unsqueeze(0),
            None,
            optimized_gaussians.get_features.transpose(1, 2).unsqueeze(0),
            optimized_gaussians.get_opacity_with_3D_filter[..., 0].unsqueeze(0),
            optimized_gaussians.get_scaling_with_3D_filter.unsqueeze(0),
            optimized_gaussians.get_rotation.unsqueeze(0),
            probabilities=None,
            mask=None,
            filter_3D=optimized_gaussians.filter_3D[..., 0].unsqueeze(0),
            view_ids=None
        )

        ####### Extract and save the mesh ###############
        marching_tetrahedra_with_binary_search(
            save_dir / "mesh",
            optimization_cameras,
            optimization_cameras,
            optimized_gaussians,
            background,
            scale_invariant=cfg.model.decoder.scale_invariant,
            kernel_size=0.0,
            filter_mesh=cfg.meshing.filter_mesh,
            texture_mesh=cfg.meshing.texture_mesh,
        )
    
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
