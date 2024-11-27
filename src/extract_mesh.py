import torch
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook
from typing import Dict
from pathlib import Path
from PIL import Image
from einops import rearrange
from os import makedirs
import warnings
import numpy as np
from einops import rearrange
import json
import time
import matplotlib.pyplot as plt

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.logging import cyan
    from src.global_cfg import set_cfg
    
    from src.dataset.camera import Camera, patch_shim
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.model.types import Gaussians
    from src.gof_binding.load_save_utils import load_model
    from src.dataset import get_dataset
    from src.visualization.layout import hcat, vcat, add_border
    from src.visualization.annotation import add_label
    from src.misc.image_io import prep_image
    from src.visualization.vis_depth import depth_map, viz_depth_tensor
    from src.evaluation.metrics import compute_psnr, compute_ssim, compute_lpips
    from gaussian_hierarchy import create_hierarchy_and_merge


def plot_opacity_histogram(opacities: np.ndarray, save_dir: Path):
    plt.hist(opacities, bins=100)
    plt.xlabel("Opacity")
    plt.ylabel("Frequency")
    plt.title("Histogram of Opacities")
    plt.savefig(save_dir / "opacity_histogram.png")
    plt.close()


def plot_scales_norm_histogram(scale_norms: np.ndarray, save_dir: Path):
    plt.hist(scale_norms, bins=100)
    plt.xlabel("Scale Norm")
    plt.ylabel("Frequency")
    plt.title("Histogram of Scale Norms")
    plt.savefig(save_dir / "scale_norm_histogram.png")
    plt.close()


def save_model_depth_and_normal(
    decoder: DecoderSplattingCUDA,
    visualization_dump: Dict, 
    gaussians: Gaussians, 
    ctxt_cameras: list[Camera], 
    tgt_cameras: list[Camera], 
    save_dir: Path
) -> tuple[float, float, float]:
    depth = (
        visualization_dump["depth"][0, :, :, :, 0, 0].cpu().detach()
    )  # [V, H, W]

    depth_concat = []
    for depth_i in depth:
        depth_viz = viz_depth_tensor(
            1.0 / depth_i, return_numpy=True
        )  # [H, W, 3]
        depth_concat.append(depth_viz)

    depth_concat = np.concatenate(depth_concat, axis=1)  # [H, VW, 3]
    images = torch.stack([camera.original_image for camera in ctxt_cameras])
    images = rearrange(images, "v c h w -> h (v w) c")
    image_concat = (images.detach().cpu().numpy() * 255).astype(np.uint8)  # [H, VW, 3]
    depth_predictor_img = np.concatenate((image_concat, depth_concat), axis=0)  # [2H, VW, 3]
    Image.fromarray(depth_predictor_img).save(save_dir / "depth_predictor.png")

    ####### Render depth and NVS ################
    decoder_output = decoder.render_from_cameras(gaussians, tgt_cameras)

    color_pred = decoder_output.color[0]
    color_gt = torch.stack([camera.original_image for camera in tgt_cameras])
    color_ctxt = torch.stack([camera.original_image for camera in ctxt_cameras])

    psnr = compute_psnr(color_gt, color_pred)
    ssim = compute_ssim(color_gt, color_pred)
    lpips = compute_lpips(color_gt, color_pred)

    ctxt_cam_ids = [camera.uid for camera in ctxt_cameras]
    tgt_cam_ids = [camera.uid for camera in tgt_cameras]

    # Construct comparison image.
    comparison = hcat(
        add_label(vcat(*color_ctxt), f"Context ({ctxt_cam_ids})"),
        add_label(vcat(*color_gt), f"Target (Ground Truth {tgt_cam_ids})"),
        add_label(vcat(*color_pred), "Target (Softmax)"),
    )
    prepared_image = prep_image(add_border(comparison))

    Image.fromarray(prepared_image).save(save_dir / "color.png")

    # Construct depth image.
    ctxt_depths = depth_map(visualization_dump["depth"][0, :, :, :, 0, 0])
    ctxt_depth_images = [vcat(rgb, depth) for rgb, depth in zip(color_ctxt, ctxt_depths)]
    ctxt_depth_images = hcat(*ctxt_depth_images)
    depth_pred = depth_map(decoder_output.depth[0])
    pred_images = [vcat(rgb, depth) for rgb, depth in zip(color_pred, depth_pred)]
    pred_images = hcat(*pred_images)
    
    depth_images = hcat(
        add_label(ctxt_depth_images, f"Context depth predictions ({ctxt_cam_ids})"),
        add_label(pred_images, f"Target depth predictions ({tgt_cam_ids})"),
    )
    Image.fromarray(prep_image(depth_images)).save(save_dir / "depth.png")

    # Construct normal image.
    h, w = decoder_output.normal[0].shape[-2:]
    normal = rearrange(decoder_output.normal[0], "v c h w -> v c (h w)")

    # # Construct depth entropy image.
    # depth_entropy = visualization_dump["depth_entropy_per_pixel"][0]
    # depth_entropy = entropy_map(depth_entropy)
    # depth_entropy = hcat(
    #     add_label(vcat(*color_ctxt), f"Context ({ctxt_cam_ids})"),
    #     add_label(vcat(*depth_entropy), "Depth Entropy"),
    # )
    # Image.fromarray(prep_image(depth_entropy)).save(save_dir / "depth_entropy.png")

    # transform to world space
    c2w = torch.stack([camera.extrinsics for camera in tgt_cameras])

    normal2 = torch.bmm(c2w[:, :3, :3], normal)
    normal = rearrange(normal2, "v c (h w) -> v c h w", h=h, w=w)
    normal = (normal + 1.) / 2.
    normal_images = [vcat(rgb, normal) for rgb, normal in zip(color_pred, normal)]
    normal_images = hcat(*normal_images)
    Image.fromarray(prep_image(normal_images)).save(save_dir / "normal.png")

    print(cyan(f"Saved depth, color, and normal images to {save_dir}"))

    return psnr.tolist(), ssim.tolist(), lpips.tolist()


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def extract_and_save_meshes(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    ply_path_provided = cfg.meshing.ply_path is not None
    model_path_provided = cfg.meshing.model_path is not None

    assert (
        ply_path_provided + model_path_provided
    ) == 1, "Exactly one of ply_path or model_path must be provided."

    ####### Load the model ######################
    if cfg.meshing.model_path:
        model_path = Path(cfg.meshing.model_path)
        print(cyan(f"Loading model for generalizable initialization from {model_path}"))
        loaded_model = load_model(model_path, cfg, load_decoder=True)
        encoder = loaded_model["encoder"]
        decoder = loaded_model["decoder"]

        base_dir = Path(cfg.meshing.model_path).parent.parent
        method_prefix = "mesh_model"
        iteration = int(Path(cfg.meshing.model_path).stem.split("_")[-1])
    
    elif cfg.meshing.ply_path:
        print(cyan(f"Loading PLY file from {cfg.meshing.ply_path}"))
        base_dir = Path(cfg.meshing.ply_path).parent.parent
        method_prefix = "mesh_ply"
        iteration = int(Path(cfg.meshing.ply_path).stem.split("_")[-1])

    if cfg_dict.output_dir:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}"
    else:
        root_save_dir = base_dir / method_prefix / f"iter_{iteration}"

    ####### Get the dataset #####################
    dataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    result_dict = {
        "psnr": 0.,
        "ssim": 0.,
        "lpips": 0.,
        "n_frames": 0
    }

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

        save_dir = root_save_dir / scene / test_num
        makedirs(save_dir, exist_ok=True)

        ####### Get the gaussians ###################
        if cfg.meshing.model_path:
            torch.cuda.synchronize()
            encoder_time = time.time()
            gaussians, visualization_dump = encoder.get_gaussians_from_camera(
                cameras=ctxt_cameras
            )
            torch.cuda.synchronize()
            encoder_time = time.time() - encoder_time

            if cfg.meshing.export_gaussians:
                gaussians.export_ply(save_dir / "gaussians.ply")

        elif cfg.meshing.ply_path:
            gaussians = Gaussians.load_ply(
                max_sh_degree=cfg.meshing.sh_degree,
                path=Path(cfg.meshing.ply_path),
                device=torch.device("cuda")
            )

        # ####### Computer filter 3D and apply it on scales and opacities ########
        # gaussians.compute_filter_3D(mesh_cameras)
        # filtered_opacities = gaussians.get_opacity_with_3D_filter
        # filtered_scales = gaussians.get_scaling_with_3D_filter
        # gaussians.opacities = filtered_opacities
        # gaussians.scales = filtered_scales

        ######## Subsample the gaussians ############
        print(f"Number of Gaussians before subsampling: {len(gaussians)}")
        # indices = (gaussians.opacities > -1.0).flatten()
        # Get indices of Gaussians which are in the largest 0.8 percentile of opacities
        # indices = torch.argsort(gaussians.opacities, descending=True, dim=1).flatten()
        # indices = indices[:int(1.0 * len(gaussians))]
        # gaussians = gaussians.subsample(indices)
        
        gaussians = create_hierarchy_and_merge(gaussians, depth=2)
        gaussians.opacities = gaussians.opacities.clamp(0.0, 1.0)

        print(f"Number of Gaussians after subsampling: {len(gaussians)}")

        opacities = gaussians.opacities.cpu().numpy().flatten()
        plot_opacity_histogram(opacities, save_dir)
        min_opacity = opacities.min().item()
        max_opacity = opacities.max().item()
        mean_opacity = opacities.mean().item()

        scale_norms = np.linalg.norm(gaussians.scales.cpu().numpy()[0], axis=1)
        plot_scales_norm_histogram(scale_norms, save_dir)
        min_scale = scale_norms.min().item()
        max_scale = scale_norms.max().item()
        mean_scale = scale_norms.mean().item()

        num_gaussians = (
            gaussians.mask.sum().item() if gaussians.mask is not None else len(gaussians)
        )
        print("Active number of Gaussians:", num_gaussians)

        ####### Render depth predictor depth ########
        if cfg.meshing.model_path:
            psnr, ssim, lpips = save_model_depth_and_normal(
                decoder=decoder,
                visualization_dump=visualization_dump,
                gaussians=gaussians,
                ctxt_cameras=ctxt_cameras,
                tgt_cameras=tgt_cameras,
                save_dir=save_dir
            )
            
            assert len(psnr) == len(ssim) == len(lpips), \
                "Different number of PSNR, SSIM, and LPIPS values"

            result_dict["psnr"] += sum(psnr)
            result_dict["ssim"] += sum(ssim)
            result_dict["lpips"] += sum(lpips)
            result_dict["n_frames"] += len(psnr)

        ####### Extract the mesh ####################

        if cfg.meshing.extract_all_meshes:
            torch.cuda.synchronize()
            mesh_time = time.time()

            marching_tetrahedra_with_binary_search(
                render_path=save_dir,
                context_views=ctxt_cameras,
                views=mesh_cameras,
                gaussians=gaussians,
                background=torch.tensor([0.0, 0.0, 0.0]).to(gaussians.means.device),
                kernel_size=0.0,
                scale_invariant=cfg.model.decoder.scale_invariant,
                filter_mesh=cfg.meshing.filter_mesh,
                texture_mesh=cfg.meshing.texture_mesh,
                n_binary_steps=cfg.meshing.n_binary_steps,
            )

            torch.cuda.synchronize()
            mesh_time = time.time() - mesh_time

            print(cyan(f"Extracted mesh for {scene_id_w_test_num} to {save_dir}. Quitting successfully..."))
        
        else:
            mesh_time = None

        # Get GPU model for logging
        gpu_model = torch.cuda.get_device_name(0)

        # Save camera indices as a json file for context, target and mesh cameras
        results = {
            "scene_id": scene_id_w_test_num,
            "image_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
            "num_context_views": len(ctxt_cameras),
            "num_gaussians": num_gaussians,
            "visual_metrics": {
                "psnr": psnr if cfg.meshing.model_path else None,
                "ssim": ssim if cfg.meshing.model_path else None,
                "lpips": lpips if cfg.meshing.model_path else None
            },
            "opacity_stats": {
                "min": min_opacity,
                "max": max_opacity,
                "mean": mean_opacity
            },
            "scale_stats": {
                "min": min_scale,
                "max": max_scale,
                "mean": mean_scale
            },
            "encoder_time": encoder_time,
            "mesh_time": mesh_time,
            "gpu_model": gpu_model,
            "context_indices": [camera.uid for camera in ctxt_cameras],
            "target_indices": [camera.uid for camera in tgt_cameras],
            "mesh_indices": [camera.uid for camera in mesh_cameras],
            "near": ctxt_cameras[0].znear.item(),
            "far": ctxt_cameras[0].zfar.item(),
        }
        with open(save_dir / "mesh_extraction_details.json", "w") as f:
            json.dump(results, f, indent=4)

        # Empty cache at the end of each scene reconstruction
        torch.cuda.empty_cache()
        
        # breakpoint()
    
    with open(root_save_dir / "visual_results.json", "w") as f:
        result_dict["psnr"] /= result_dict["n_frames"]
        result_dict["ssim"] /= result_dict["n_frames"]
        result_dict["lpips"] /= result_dict["n_frames"]
        json.dump(result_dict, f, indent=4)


    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    extract_and_save_meshes()
