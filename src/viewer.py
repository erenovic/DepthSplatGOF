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
    from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
    from src.dataset import get_dataset
    from src.visualization.visergui.gui import ViserViewer
    from src.gof_binding.load_save_utils import load_model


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

    encoder: EncoderDepthSplat = load_model(cfg_dict, cfg, load_decoder=True)["encoder"]
    decoder: DecoderSplattingCUDA = load_model(cfg_dict, cfg, load_decoder=True)["decoder"]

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
        scale_invariant=decoder.cfg.scale_invariant,
        image_format="jpeg",
        add_stop_continue_button=True,
    )
    viser_viewer.init_models(encoder, decoder)
    viser_viewer.start()
    viser_viewer.iterate_for_test(dataset)

    
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    view_scene()
