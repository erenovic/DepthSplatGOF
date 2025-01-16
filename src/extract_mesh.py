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
import open3d as o3d
import trimesh
import re

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.logging import cyan
    from src.global_cfg import set_cfg
    
    from src.dataset.camera_datasets.camera import Camera, patch_shim
    from src.dataset.camera_datasets.camera_dataset import CameraDataset
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.model.types import Gaussians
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

    set_id = cfg_dict.get("set_id", None)

    iteration = int(Path(cfg.meshing.model_path).stem.split("_")[-1])    

    if set_id is None:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}" / "all"
    else:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}" / set_id

    scene_dirs: list[Path] = [Path(p) for p in sorted(root_save_dir.glob("*")) if p.is_dir()]
    scene_dirs = sorted(scene_dirs, key=lambda x: int(re.search(r'\d+', str(x.name)).group()))
    
    ####### Get the dataset #####################
    dataset: CameraDataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None, set_id=set_id)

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

        scene = "_".join(ctxt_cameras[0].image_name.split("_")[:-1])
        scene_id_w_test_num = f"{scene}_{test_num}"
        print(cyan(f"{iteration}. GOF at {scene_id_w_test_num}..."))

        print(f" -- Near: {ctxt_cameras[0].znear.item()}, Far: {ctxt_cameras[0].zfar.item()}")
        print(f" -- Image shape: {ctxt_cameras[0].image_height} x {ctxt_cameras[0].image_width}")
        print(f" -- Scale min/max: {cfg.model.encoder.gaussian_adapter.gaussian_scale_min} / {cfg.model.encoder.gaussian_adapter.gaussian_scale_max}")

        save_dir = root_save_dir / scene / test_num / "gof_mesh"
        makedirs(save_dir, exist_ok=True)

        gaussians_path = save_dir.parent / "gaussians.ply"
        assert gaussians_path.exists(), f"Could not find gaussians at {gaussians_path}"

        gaussians = Gaussians.load_ply(
            max_sh_degree=cfg.meshing.sh_degree,
            path=gaussians_path,
            device=torch.device("cuda")
        )

        # gaussians = create_hierarchy_and_merge(gaussians, depth=3)
        # print(f" -- Number of gaussians: {len(gaussians)}")

        torch.cuda.synchronize()
        mesh_time = time.time()

        num_gaussians = len(gaussians)

        mesh_path = marching_tetrahedra_with_binary_search(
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

        # NOTE: Temporary solution: Subsample meshes to have fewer faces, required for
        # mesh cleaning with frustum
        estimated_mesh: o3d.geometry.TriangleMesh = o3d.io.read_triangle_mesh(str(mesh_path))
        num_faces = np.asarray(estimated_mesh.triangles).shape[0]
        # Subsample number of faces to have a similar number of faces to training config
        SUBSAMPLE_RATIO = (256 * 256) / (576 * 800)
        tgt_number_of_triangles = int(num_faces * SUBSAMPLE_RATIO)
        print(cyan(f"Reducing number of faces from {num_faces} to {tgt_number_of_triangles}"))

        reduced_mesh = estimated_mesh.simplify_quadric_decimation(
            target_number_of_triangles=tgt_number_of_triangles
        )
        # Save reduced_mesh to temp and load back as trimesh
        temp_path = "/tmp/reduced_mesh.ply"
        o3d.io.write_triangle_mesh(temp_path, reduced_mesh)

        reduced_mesh = trimesh.load(temp_path)

        # reduced_mesh = trimesh.load(mesh_path)

        # # Scale the estimated mesh using CameraDatasetDTU.rescale_vertices
        # reduced_mesh.vertices = dataset.rescale_vertices(
        #     reduced_mesh.vertices, 
        #     ctxt_cameras[0].scale_matrix
        # )
        vertices = reduced_mesh.vertices
        scale_matrix = ctxt_cameras[0].scale_matrix.detach().cpu().numpy()
        vertices = vertices * scale_matrix[0, 0] + scale_matrix[:3, 3][None]

        # Revert the reference frame view
        transform_matrix = ctxt_cameras[0].trans_matrix.detach().cpu().numpy()
        vertices_homo = np.concatenate([vertices, np.ones_like(vertices[:, :1])], axis=1)
        vertices = np.matmul(transform_matrix, vertices_homo[:, :, None])[:, :3, 0]

        reduced_mesh.vertices = vertices

        num_faces = np.asarray(reduced_mesh.faces).shape[0]
        num_vertices = np.asarray(reduced_mesh.vertices).shape[0]

        final_path = save_dir / "final_mesh.ply"
        reduced_mesh.export(str(final_path))

        print(cyan(f"Extracted mesh for {scene_id_w_test_num} to {final_path}. Quitting successfully..."))
    
        # Get GPU model for logging
        gpu_model = torch.cuda.get_device_name(0)

        # Save camera indices as a json file for context, target and mesh cameras
        results = {
            "scene_id": scene_id_w_test_num,
            "image_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
            "num_context_views": len(ctxt_cameras),
            "num_gaussians": num_gaussians,
            "mesh_time": mesh_time,
            "mesh_info": {
                "num_faces": num_faces,
                "num_vertices": num_vertices
            },
            "gpu_model": gpu_model,
            "img_ids": [camera.uid for camera in ctxt_cameras],
            "img_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
            # "target_indices": [camera.uid for camera in tgt_cameras],
            # "mesh_indices": [camera.uid for camera in mesh_cameras],
            # "near": ctxt_cameras[0].znear.item(),
            # "far": ctxt_cameras[0].zfar.item(),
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
