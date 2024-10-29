import torch
from colorama import Fore
import hydra
from omegaconf import DictConfig
from jaxtyping import install_import_hook

from pathlib import Path
from PIL import Image
from torchvision import transforms as tf
from jaxtyping import Float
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
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    
    from src.dataset.camera import Camera, patch_shim
    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
    from src.model.decoder.decoder import DecoderOutput
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
    from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
    from src.model.types import Gaussians
    from src.model.encoder import get_encoder
    from src.model.decoder import get_decoder
    from src.dataset import get_dataset
    from src.visualization.layout import hcat, vcat, add_border
    from src.visualization.annotation import add_label
    from src.misc.image_io import prep_image
    from src.visualization.vis_entropy import entropy_map
    from src.visualization.vis_depth import depth_map, viz_depth_tensor


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


def get_gaussians(encoder: EncoderDepthSplat, cameras: list[Camera], step: int = 0) -> Gaussians:

    scene_names = [camera.image_name for camera in cameras]
    extrinsics = torch.stack([camera.extrinsics for camera in cameras]).unsqueeze(0)
    intrinsics = torch.stack([camera.intrinsics for camera in cameras]).unsqueeze(0)
    nears = torch.stack([camera.znear for camera in cameras]).transpose(0, 1)
    fars = torch.stack([camera.zfar for camera in cameras]).transpose(0, 1)
    images = torch.stack([camera.original_image for camera in cameras]).unsqueeze(0)
    
    context_dict = {
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "near": nears,
        "far": fars,
        "image": images,
    }
   
    visualization_dump = {}
    gaussians = encoder.forward(
        context_dict, step, deterministic=False, scene_names=scene_names,
        visualization_dump=visualization_dump
    )
    return gaussians, visualization_dump

def render_depth_and_normal(decoder: DecoderSplattingCUDA, gaussians: Gaussians, cameras: list[Camera]) -> DecoderOutput:
    extrinsics = torch.stack([camera.extrinsics for camera in cameras]).unsqueeze(0)
    intrinsics = torch.stack([camera.intrinsics for camera in cameras]).unsqueeze(0)
    nears = torch.stack([camera.znear for camera in cameras]).transpose(0, 1)
    fars = torch.stack([camera.zfar for camera in cameras]).transpose(0, 1)

    h, w = cameras[0].image_height, cameras[0].image_width

    decoder_output = decoder.forward(
        gaussians=gaussians,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        near=nears, far=fars,
        image_shape=(h, w),
        depth_mode=None
    )
    return decoder_output

@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def extract_and_save_meshes(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # if cfg_dict['dataset'].name == "re10k":
    #     cameras = get_re10k_cameras(cfg_dict)
    # elif cfg_dict['dataset'].name == "scannet":
    #     cameras = get_scannet_cameras(cfg_dict)

    ####### Load the model ######################
    model_dir = Path(cfg_dict['model_dir'])

    encoder, _ = get_encoder(cfg.model.encoder)
    encoder = encoder.cuda().eval()
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    decoder = decoder.cuda().eval()

    # Get the checkpoint which has value *_{args.iteration}.ckpt
    if cfg_dict['iteration'] == 0:
        checkpoint_path = "pretrained/depthsplat-gs-small-re10k-256x256-49b2d15c.pth"
    else:
        checkpoint_path = model_dir / "checkpoints"
        checkpoint_path = next(checkpoint_path.glob(f"*_{cfg_dict['iteration']}.ckpt"))

    # Load the encoder weights and remove the prefix "encoder." from the keys.
    checkpoint = torch.load(checkpoint_path, map_location="cuda")
    encoder_weights = {k.replace("encoder.", ""): v for k, v in checkpoint["state_dict"].items() if k.startswith("encoder.")}
    decoder_weights = {k.replace("decoder.", ""): v for k, v in checkpoint["state_dict"].items() if k.startswith("decoder.")}

    enc_load_result = encoder.load_state_dict(encoder_weights, strict=False)
    dec_load_result = decoder.load_state_dict(decoder_weights, strict=False)

    print(cyan(f"Loaded weigths from {checkpoint_path}. Result: {enc_load_result}, {dec_load_result}"))

    ####### Get the dataset #####################
    dataset = get_dataset(cfg=cfg.dataset, stage="test", step_tracker=None)

    root_save_dir =  (
        Path(cfg_dict.output_dir) /
        cfg.dataset.view_sampler.index_path.name.split(".")[0] /
        f"iter_{cfg_dict['iteration']}"
    )

    for (ctxt_cameras, tgt_cameras, mesh_cameras) in dataset:
        ctxt_cameras = patch_shim(ctxt_cameras, encoder.cfg.shim_patch_size * encoder.cfg.downscale_factor)
        tgt_cameras = patch_shim(tgt_cameras, encoder.cfg.shim_patch_size * encoder.cfg.downscale_factor)
        mesh_cameras = patch_shim(mesh_cameras, encoder.cfg.shim_patch_size * encoder.cfg.downscale_factor)

        scene = ctxt_cameras[0].image_name.split("_")[0]

        save_dir = root_save_dir / scene / f"iter_{cfg_dict['iteration']}"
        makedirs(save_dir, exist_ok=True)

        ####### Get the gaussians ###################
        gaussians, visualization_dump = get_gaussians(encoder=encoder, cameras=ctxt_cameras)

        num_gaussians = (
            gaussians.mask.sum().item()
            if gaussians.mask is not None
            else gaussians.means.shape[1]
        )
        print("Active number of Gaussians:", num_gaussians)

        ####### Render depth predictor depth ########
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
        decoder_output = render_depth_and_normal(decoder, gaussians, tgt_cameras)

        color_pred = decoder_output.color[0]
        color_gt = torch.stack([camera.original_image for camera in tgt_cameras])
        color_ctxt = torch.stack([camera.original_image for camera in ctxt_cameras])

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

        # #######################################################################################
        # makedirs(save_dir / "debug", exist_ok=True)
        # from src.model.decoder.gof_render import render 
        # for camera in mesh_cameras:
        #     print("Debugging purposes, visualize which cameras are used")

        #     extrinsics = camera.extrinsics.unsqueeze(0)
        #     intrinsics = camera.intrinsics.unsqueeze(0)
        #     nears = camera.znear
        #     fars = camera.zfar
        #     image_shape = (camera.image_height, camera.image_width)
        #     background_color = torch.tensor([0.0, 0.0, 0.0]).to(gaussians.means.device).unsqueeze(0)

        #     outputs = render(
        #         extrinsics=extrinsics,
        #         intrinsics=intrinsics,
        #         near=nears,
        #         far=fars,
        #         image_shape=image_shape,
        #         background_color=background_color,
        #         gaussian_means=gaussians.means,
        #         gaussian_covariances=gaussians.covariances,
        #         gaussian_scaling=gaussians.scales,
        #         gaussian_rotation=gaussians.rotations,
        #         gaussian_sh_coefficients=gaussians.harmonics,
        #         gaussian_opacities=gaussians.opacities,
        #         scale_invariant=False,
        #         use_sh=True,
        #         kernel_size=0.0
        #     )
        #     color = outputs[0, :3]

        #     print(color.shape)

        #     Image.fromarray(prep_image(color)).save(save_dir / "debug" / f"color_debug_{camera.uid}.png")

        # #####################################################################################################

        ####### Extract the mesh ####################
        marching_tetrahedra_with_binary_search(
            render_path=save_dir,
            views=mesh_cameras,
            gaussians=gaussians,
            background=torch.tensor([0.0, 0.0, 0.0]).to(gaussians.means.device),
            kernel_size=0.0,
            scale_invariant=decoder.cfg.scale_invariant,
            filter_mesh=cfg_dict['filter_mesh'],
            texture_mesh=cfg_dict['texture_mesh'],
            n_binary_steps=cfg_dict['n_binary_steps']
        )

        print(cyan(f"Extracted mesh for {scene} to {save_dir}. Quitting successfully..."))

        # Empty cache at the end of each scene reconstruction
        torch.cuda.empty_cache()
        
        # breakpoint()

    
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

    extract_and_save_meshes()
