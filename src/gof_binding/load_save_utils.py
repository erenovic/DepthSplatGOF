
import torch
from typing import Dict
from src.config import RootCfg
from omegaconf import DictConfig
from pathlib import Path

from src.logging import cyan
from src.model.encoder import get_encoder
from src.model.decoder import get_decoder
from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA


def load_model(
    checkpoint_path: Path, cfg: RootCfg, load_decoder: bool
) -> Dict[str, EncoderDepthSplat | DecoderSplattingCUDA]:
    
    encoder, _ = get_encoder(cfg.model.encoder)
    encoder = encoder.cuda().eval()

    # # Get the checkpoint which has value *_{args.iteration}.ckpt
    # if cfg_dict['iteration'] == 0:
    #     checkpoint_path = "pretrained/depthsplat-gs-small-re10k-256x256-49b2d15c.pth"
    # else:
    #     checkpoint_path = model_dir / "checkpoints"
    #     checkpoint_path = next(checkpoint_path.glob(f"*_{cfg_dict['iteration']}.ckpt"))

    # Load the encoder weights and remove the prefix "encoder." from the keys.
    checkpoint = torch.load(checkpoint_path, map_location="cuda")
    if "state_dict" in checkpoint:
        encoder_weights = {
            k.replace("encoder.", ""): v 
            for k, v in checkpoint["state_dict"].items() if k.startswith("encoder.")
        }

        enc_load_result = encoder.load_state_dict(encoder_weights, strict=False)
    
    elif "model" in checkpoint:
        depth_predictor_weights = checkpoint["model"]
        enc_load_result = encoder.depth_predictor.load_state_dict(
            depth_predictor_weights, strict=True
        )

    print(cyan(f"Loaded weights from {checkpoint_path}. Result: {enc_load_result}"))

    if load_decoder:
        decoder = get_decoder(cfg.model.decoder, cfg.dataset)
        decoder = decoder.cuda().eval()
        
        if "state_dict" in checkpoint:
            decoder_weights = {
                k.replace("decoder.", ""): v 
                for k, v in checkpoint["state_dict"].items() if k.startswith("decoder.")
            }

            dec_load_result = decoder.load_state_dict(decoder_weights, strict=False)
            print(cyan(f"Loaded weights from {checkpoint_path}. Result: {dec_load_result}"))
        else:
            print(cyan("No decoder weights found in the checkpoint."))
    
        return {"encoder": encoder, "decoder": decoder}

    return {"encoder": encoder}
