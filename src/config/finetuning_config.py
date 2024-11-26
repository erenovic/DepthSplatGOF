from dataclasses import dataclass
from typing import Optional
from pathlib import Path


@dataclass
class DatasetCfg:
    sh_degree: int
    white_background: bool
    sample_more_highres: bool
    use_decoupled_appearance: bool

    model_path: Optional[str]


@dataclass
class OptimizationCfg:
    iterations: int

    percent_dense: float

    position_lr_init: float
    position_lr_final: float
    position_lr_delay_mult: float
    position_lr_max_steps: int

    feature_lr: float
    opacity_lr: float
    scaling_lr: float
    rotation_lr: float
    appearance_embeddings_lr: float
    appearance_network_lr: float

    lambda_dssim: float
    lambda_distortion: float
    distortion_from_iter: int
    lambda_depth_normal: float
    depth_normal_from_iter: int

    densification_interval: int
    densify_until_iter: int
    densify_from_iter: int
    densify_grad_threshold: float

    opacity_reset_interval: int


@dataclass
class FinetuningCfg:
    optimization: OptimizationCfg
    dataset: DatasetCfg

    testing_iterations: list[int]
    saving_iterations: list[int]
    checkpoint_iterations: list[int]

    save_imgs_every_n_steps: int
    ply_path: Optional[Path]
    model_path: Optional[Path]
    checkpoint_path: Optional[Path]

    colmap_dir: Optional[Path]