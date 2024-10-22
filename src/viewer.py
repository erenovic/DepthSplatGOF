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
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    
    from src.dataset.camera import Camera
    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
    from src.model.decoder.decoder import DecoderOutput
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
    from src.model.types import Gaussians
    from src.model.encoder import get_encoder
    from src.model.decoder import get_decoder
    from src.dataset import get_dataset
    from src.visualization.visergui.gui import ViserViewer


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

    gaussians = encoder.forward(
        context_dict, step, deterministic=False, scene_names=scene_names,
        num_gaussians_level=1
    )
    return gaussians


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
        scale_invariant=False
    )
    return decoder_output


@torch.no_grad()
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def view_scene(cfg_dict: DictConfig):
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

    ####### Set up the viewer ###################
    lock = threading.Lock()

    viewer_save_dir = model_dir / "viewer"
    makedirs(viewer_save_dir, exist_ok=True)

    viser_viewer = ViserViewer(
        lock,
        background_color=(0.0, 0.0, 0.0),
        sh_degree=encoder.gaussian_adapter.cfg.sh_degree,
        save_dir=viewer_save_dir,
        image_format="jpeg",
        add_stop_continue_button=True
    )
    viser_viewer.start()

    for (ctxt_cameras, tgt_cameras, mesh_cameras) in dataset:
        scene = ctxt_cameras[0].image_name.split("_")[0]

        ####### Get the gaussians ###################
        gaussians = get_gaussians(encoder=encoder, cameras=ctxt_cameras)

        extrinsics = [camera.extrinsics for camera in tgt_cameras]
        intrinsics = [camera.intrinsics for camera in tgt_cameras]
        nears = [camera.znear for camera in tgt_cameras]
        fars = [camera.zfar for camera in tgt_cameras]

        h = tgt_cameras[0].image_height
        w = tgt_cameras[0].image_width

        extrinsics = torch.stack(extrinsics).unsqueeze(0)
        intrinsics = torch.stack(intrinsics).unsqueeze(0)
        nears = torch.stack(nears).transpose(0, 1)
        fars = torch.stack(fars).transpose(0, 1)

        viser_viewer._get_training_gaussians(
            gaussians, 
            extrinsics, 
            intrinsics, 
            nears, fars,
            (h, w)
        )

    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    view_scene()
