from dataclasses import dataclass
from typing import Literal
from pathlib import Path
import re
import math
import torch
import cv2
import numpy as np
import torchvision.transforms as tf
from einops import repeat
from jaxtyping import Float
from torch import Tensor

from .dataset import DatasetCfgCommon
from .types import Stage
from .view_sampler import ViewSampler
from .camera import Camera

from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan
from src.dataset.camera_dataset import CameraDataset
from src.dataset.shims.crop_shim import crop_sides
from src.dataset.colmap_utils.colmap_loader import (
    read_extrinsics_binary, 
    read_intrinsics_binary, 
    read_points3D_binary,
    getView2World,
    qvec2rotmat,
    rotmat2qvec,
)


@dataclass
class CameraDatasetTNTCfg(DatasetCfgCommon):
    name: Literal["camera_tnt"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_len: int
    test_chunk_interval: int
    # test_times_per_scene: int
    
    scene_ids: list[str]

    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = True
    train_times_per_scene: int = 1
    highres: bool = False
    use_index_to_load_chunk: bool = False
    is_finetuning: bool = False


class CameraDatasetTNT(CameraDataset):
    cfg: CameraDatasetTNTCfg
    
    scenes: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetTNTCfg,
        stage: Stage,
        view_sampler: ViewSampler
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()

        self.scene_ids = cfg.scene_ids

        assert stage == "test", "Currently only testing is supported for mesh datasets"
        print(cyan(f"Dataset is prepared for Finetuning: {self.cfg.is_finetuning}"))

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        # Collect chunks.
        self.scenes = []
        for root in cfg.roots:
            # root = root / "scans_test"
            root_scenes = sorted([path for path in root.iterdir() if path.is_dir()])
            self.scenes.extend(root_scenes)

        if len(cfg.scene_ids) == 0:
            self.scene_ids = list(self.view_sampler.index.keys())
        else:
            self.scene_ids = cfg.scene_ids

    def __iter__(self):

        # When testing, the data loaders alternate chunks.
        worker_info = torch.utils.data.get_worker_info()
        if self.stage == "test" and worker_info is not None:
            self.scenes = [
                chunk
                for chunk_index, chunk in enumerate(self.scenes)
                if chunk_index % worker_info.num_workers == worker_info.id
            ]

        for scene_id_w_test_num in self.scene_ids:
            scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
            test_num = scene_id_w_test_num.split("_")[-1]

            for scene_path in self.scenes:
                if scene_id != scene_path.name:
                    continue

                # depth_paths = self.get_data_paths("depth", sample)
                image_paths = self.get_data_paths("color", scene_path)
                sample_image = self.convert_images(image_paths[:1])[0]

                intrinsics, _, extrinsics = self.convert_poses(
                    scene_path, 
                    tuple(sample_image.shape[-2:]), 
                    tuple(sample_image.shape[-2:])
                )

                # A small hack with a while loop to keep sampling new indices
                # until we get a valid sample
                while True:
                    try:
                        context_indices, target_indices = self.view_sampler.sample(
                            scene_id_w_test_num,
                            extrinsics,
                            intrinsics,
                        )
                        context_indices = context_indices.tolist()
                        target_indices = target_indices.tolist()

                        # Check if context or target extrinsics have any infinite value
                        # Some samples have missing data, we skip those
                        if torch.isinf(extrinsics[context_indices]).any():
                            continue
                        if torch.isinf(extrinsics[target_indices]).any():
                            continue
                        if torch.isnan(extrinsics[context_indices]).any():
                            continue
                        if torch.isnan(extrinsics[target_indices]).any():
                            continue
                        
                        if self.cfg.is_finetuning:
                            # If we are finetuning, pick all cameras
                            task_indices = torch.arange(len(extrinsics)).tolist()
                        else: 
                            # Apply adaptive choice for cameras
                            combined_measure, _, t_measure = pose_distance(
                                extrinsics[context_indices], extrinsics
                            )

                            # Sample context indices from combined_measure row-wise
                            context_index_matrix = torch.tensor(context_indices).repeat(len(context_indices), 1)
                            combined_measure_upper_threshold = torch.gather(
                                combined_measure, dim=1, index=context_index_matrix
                            ).max(dim=1, keepdim=True).values
                            t_measure_upper_threshold = torch.gather(
                                t_measure, dim=1, index=context_index_matrix
                            ).max(dim=1, keepdim=True).values

                            mask = (
                                (combined_measure <= combined_measure_upper_threshold) &
                                (t_measure <= t_measure_upper_threshold)
                            )
                            mask = torch.all(mask, dim=0)
                            task_indices = torch.where(mask)[0].tolist()

                        print(cyan(f"Context indices: {context_indices}"))
                        print(cyan(f"Target indices: {target_indices}"))
                        print(cyan(f"Task indices: {task_indices}"))

                        break

                    except ValueError:
                        # Skip because the example doesn't have enough frames.
                        continue

                yield self.cam_iterator(
                    intrinsics,
                    extrinsics,
                    context_indices,
                    target_indices,
                    task_indices,
                    image_paths,
                    self.near,
                    self.far,
                    tuple(self.cfg.image_shape),
                    scene_id,
                    test_num
                )

    @classmethod
    def convert_poses(
        cls, 
        scan_dir: Path, 
        img_shape: tuple[int, int], 
        depth_shape: tuple[int, int] = (1, 1)
    ):
        poses_dir = scan_dir / "sparse" / "0"
        
        images = read_extrinsics_binary(poses_dir / "images.bin")
        cameras = read_intrinsics_binary(poses_dir / "cameras.bin")
        img_ids = sorted([im.id for im in images.values()])

        color_intrinsics = torch.zeros((len(img_ids), 3, 3))
        color_intrinsics[:, 2, 2] = 1.0
        poses = torch.zeros((len(img_ids), 4, 4))
        poses[:, 3, 3] = 1.0

        for order, img_id in enumerate(img_ids):
            img = images[img_id]
            cam = cameras[img.camera_id]

            rotmat = qvec2rotmat(img.qvec)
            tvec = img.tvec
            c2w = getView2World(rotmat, tvec)
            
            # For pinhole cameras, cam.params will be (fx, fy, cx, cy).
            if cam.model != "PINHOLE":
                print(f"Expected pinhole camera, but got {cam.model}")

            H, W = cam.height, cam.width
            fx, fy, cx, cy = cam.params

            color_intrinsics[order, 0, 0] = fx / W
            color_intrinsics[order, 1, 1] = fy / H
            color_intrinsics[order, 0, 2] = cx / W
            color_intrinsics[order, 1, 2] = cy / H

            poses[order] = c2w

        return (
            color_intrinsics.type(torch.float32), 
            None, 
            poses.type(torch.float32)       # This is actually c2w matrix
        )
    
    @classmethod
    def convert_images(
        cls,
        image_paths: list[Path],
    ) -> Float[Tensor, "batch 3 height width"] | Float[Tensor, "batch 1 height width"]:
        torch_images = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path), -1)
            torch_images.append(cls.to_tensor(image))

        img_batch = torch.stack(torch_images)

        # Add channel dimension (required for depth images)
        if img_batch.dim() == 3:
            img_batch = img_batch.unsqueeze(1)
        
        img_batch = img_batch.type(torch.float32)
        return crop_sides(img_batch, 10)
    
    @classmethod
    def get_data_paths(cls, data_type: Literal['color', 'depth'], scan_dir: Path):
        if data_type == "color":
            image_dir = scan_dir / "images"
        elif data_type == "depth":
            raise NotImplementedError("Depth data is not supported yet.")
        
        image_files = sorted(image_dir.glob("*.*"), key=cls.get_order)
        return image_files
    
    @classmethod
    def get_order(cls, file):
        file_pattern = re.compile(r'.*?(\d+).*')
        match = file_pattern.match(file.name)
        if not match:
            return math.inf
        return int(match.groups()[0])
    
    def get_cameras_from_indices(
        self, 
        chosen_scene: str, 
        test_num: str, 
        ctxt_cam_indices: list[int],
        tgt_cam_indices: list[int],
        mesh_cam_indices: list[int],
    ):
        # Load the scene.
        for scene_path in self.scenes:
            if scene_path.name == chosen_scene:
                break

        # depth_paths = self.get_data_paths("depth", sample)
        image_paths = self.get_data_paths("color", scene_path)

        sample_image = self.convert_images(image_paths[:1])[0]

        intrinsics, _, extrinsics = self.convert_poses(
            scene_path, 
            tuple(sample_image.shape[-2:]), 
            tuple(sample_image.shape[-2:])
        )

        return self.cam_iterator(
            intrinsics,
            extrinsics,
            ctxt_cam_indices,
            tgt_cam_indices,
            mesh_cam_indices,
            image_paths,
            self.near,
            self.far,
            tuple(self.cfg.image_shape),
            chosen_scene,
            test_num
        )

