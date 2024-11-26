
from colorama import Fore
from omegaconf import DictConfig, OmegaConf
import wandb
from pathlib import Path
from pytorch_lightning.loggers import WandbLogger

from src.misc.TensorboardLogger import TensorboardLogger


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


def set_logger(cfg_dict: DictConfig, save_dir: Path) -> WandbLogger | TensorboardLogger:
    if cfg_dict.wandb.mode != "disabled":
        wandb_extra_kwargs = {}
        if cfg_dict.wandb.id is not None:
            wandb_extra_kwargs.update({'id': cfg_dict.wandb.id,
                                    'resume': "must"})
        logger = WandbLogger(
            entity=cfg_dict.wandb.entity,
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({save_dir.parent.name}/{save_dir.name})",
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=save_dir,
            config=OmegaConf.to_container(cfg_dict),
            **wandb_extra_kwargs,
        )
        
        if wandb.run is not None:
            wandb.run.log_code("src")

        print(
            cyan(
                f"Saving outputs to {save_dir}.\n"
                f"Wandb is used with name {cfg_dict.wandb.name}..."
            )
        )
    else:
        # logger = LocalLogger(
        #     save_dir=save_dir,
        #     name=f"{cfg_dict.wandb.name}",
        # )
        logger = TensorboardLogger(
            save_dir=save_dir,
            name="tb_log",
        )
        print(
            cyan(
                f"Saving outputs to {save_dir}.\n"
                f"TensorBoardLogger is used with name {cfg_dict.wandb.name}..."
            )
        )

    return logger
    