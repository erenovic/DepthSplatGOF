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
import mcubes

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.logging import cyan
    from src.global_cfg import set_cfg
    from src.dataset.camera_datasets.camera_dataset import CameraDataset
    from src.gof_binding.load_save_utils import load_model

    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
    from src.dataset.camera_datasets.camera import patch_shim
    from src.dataset import get_dataset
    from src.geometry.projection import sample_image_grid, homogenize_points


@torch.no_grad()
def extract_fields(
    encoder: EncoderDepthSplat,
    bound_min: list[float],
    bound_max: list[float],
    resolution: int,
    device: torch.device
) -> np.ndarray:
    N = 64
    X = torch.linspace(bound_min[0], bound_max[0], resolution).split(N)
    Y = torch.linspace(bound_min[1], bound_max[1], resolution).split(N)
    Z = torch.linspace(bound_min[2], bound_max[2], resolution).split(N)

    U = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    
    with torch.no_grad():
        for xi, xs in enumerate(X):
            for yi, ys in enumerate(Y):
                for zi, zs in enumerate(Z):
                    xx, yy, zz = torch.meshgrid(xs, ys, zs)
                    pts = torch.cat(
                        [xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], 
                        dim=-1
                    ).to(device)

                    pts = pts.reshape(1, 1, 1, -1, 3)

                    # ! attention, the query function is different for extract geometry and fields
                    sdf, _ = encoder.feature_volume.get_sdf_from_feature_volume(pts)
                    sdf = sdf.reshape(len(xs), len(ys), len(zs)).detach().cpu().numpy()

                    U[
                        xi * N: xi * N + len(xs), 
                        yi * N: yi * N + len(ys), 
                        zi * N: zi * N + len(zs)
                    ] = -1 * sdf

                    print(sdf.min(), sdf.max())
    
    import plotly.graph_objects as go

    # Subsample by taking every 9th point
    subsample_factor = 36
    U_subsampled = U[::subsample_factor, ::subsample_factor, ::subsample_factor]

    resolution = U_subsampled.shape[0]

    # Create a grid of coordinates corresponding to U_subsampled
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    z = np.linspace(-1, 1, resolution)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Flatten the grid and SDF values
    points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
    values = U_subsampled.ravel()

    # Separate positive and negative values for coloring
    colors = np.where(values > 0, 'blue', 'red')

    # Create a scatter plot
    fig = go.Figure()

    # Add points to the scatter plot
    fig.add_trace(go.Scatter3d(
        x=points[:, 0],  # X coordinates
        y=points[:, 1],  # Y coordinates
        z=points[:, 2],  # Z coordinates
        mode='markers',
        marker=dict(
            size=3 * 10,
            color=colors,  # Use color array for signs
            opacity=0.7
        )
    ))

    # Customize the layout
    fig.update_layout(
        title="Signed Distance Function Visualization",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z"
        )
    )

    # Save or display
    fig.write_html("signed_distance_function.html")  # Save to an HTML file
    print("Plot saved as signed_distance_function.html")
    return U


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
    set_folder_name = set_id if set_id is not None else "all"

    ####### Load the model ######################
    model_path = Path(cfg.meshing.model_path)
    print(cyan(f"Loading model for generalizable initialization from {model_path}"))
    loaded_model = load_model(model_path, cfg, load_decoder=True)
    encoder = loaded_model["encoder"]
    # decoder = loaded_model["decoder"]
    
    base_dir = Path(cfg.meshing.model_path).parent.parent
    method_prefix = "mesh_model"
    iteration = int(Path(cfg.meshing.model_path).stem.split("_")[-1])
    
    if cfg_dict.output_dir:
        root_save_dir = Path(cfg_dict.output_dir) / f"iter_{iteration}" / set_folder_name
    else:
        root_save_dir = base_dir / method_prefix / f"iter_{iteration}" / set_folder_name
        
    ####### Get the dataset #####################
    dataset: CameraDataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None, set_id=set_id)

    bound_min = torch.tensor([-1, -1, -1], dtype=torch.float32)
    bound_max = torch.tensor([1, 1, 1], dtype=torch.float32)
    resolution = 360
    threshold = 0.0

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

        save_dir = root_save_dir / scene / test_num / "sdf_mesh"
        makedirs(save_dir, exist_ok=True)

        ####### Extract the mesh ####################
        torch.cuda.synchronize()
        mesh_time = time.time()

        # Initializes the feature_volume
        _, _ = encoder.get_gaussians_from_camera(cameras=ctxt_cameras)

        # Extracts the SDF field
        u = extract_fields(
            encoder, 
            bound_min, bound_max, 
            resolution,
            device=ctxt_cameras[0].data_device
        )
        vertices, triangles = mcubes.marching_cubes(u, threshold)
    
        torch.cuda.synchronize()
        mesh_time = time.time() - mesh_time

        b_max_np = bound_max.detach().cpu().numpy()
        b_min_np = bound_min.detach().cpu().numpy()

        vertices = vertices / (resolution - 1.0) * (b_max_np - b_min_np)[None, :] + b_min_np[None, :]
        scale_matrix = ctxt_cameras[0].scale_matrix.detach().cpu().numpy()
        vertices = vertices * scale_matrix[0, 0] + scale_matrix[:3, 3][None]

        mesh = trimesh.Trimesh(vertices, triangles)
        mesh.export(f"{save_dir}/final_mesh.ply")
        
        print(cyan(f"Extracted mesh successfully..."))

        breakpoint()

        num_vertices = np.asarray(mesh.vertices).shape[0]
        num_faces = np.asarray(mesh.faces).shape[0]
        
        # Get GPU model for logging
        gpu_model = torch.cuda.get_device_name(0)

        # Save camera indices as a json file for context, target and mesh cameras
        results = {
            "method": "sdf",
            "scene_id": scene_id_w_test_num,
            "num_context_views": len(ctxt_cameras),
            "mesh_time": mesh_time,
            "mesh_info": {
                "num_vertices": num_vertices,
                "num_faces": num_faces
            },
            "gpu_model": gpu_model,
            "img_ids": [cam.image_name for cam in ctxt_cameras],
            "img_shape": (ctxt_cameras[0].image_height, ctxt_cameras[0].image_width),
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
