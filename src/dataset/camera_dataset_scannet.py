from dataclasses import dataclass
from typing import Literal
from pathlib import Path
import re
import math
import torch
import cv2
import numpy as np
from torch.utils.data import IterableDataset
import torchvision.transforms as tf
from einops import repeat
from jaxtyping import Float
from torch import Tensor

from .dataset import DatasetCfgCommon
from .types import Stage
from .view_sampler import ViewSampler
from .camera import Camera
from .shims.crop_shim import rescale_and_crop, crop_sides

from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan


@dataclass
class CameraDatasetScannetCfg(DatasetCfgCommon):
    name: Literal["camera_scannet"]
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


class CameraDatasetScannet(IterableDataset):
    cfg: CameraDatasetScannetCfg
    stage: Stage
    view_sample: ViewSampler

    to_tensor: tf.ToTensor
    scenes: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetScannetCfg,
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
            root = root / "scans_test"
            root_scenes = sorted([path for path in root.iterdir()])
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

                # Load the images.
                all_indices = list(set(task_indices + context_indices + target_indices))
                images = [image_paths[index] for index in all_indices]
                images = self.convert_images(images).to(torch.device("cuda"))

                # Crop 10 pixels from sides of Scannet images because it has black borders
                images = crop_sides(images, 10)

                raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

                intrinsics = intrinsics[all_indices].to(images.device)
                extrinsics = extrinsics[all_indices].to(images.device)

                images, intrinsics, depths, masks = rescale_and_crop(
                    images, 
                    intrinsics, 
                    tuple(self.cfg.image_shape),
                    depths=None,
                    masks=None
                )

                ctxt_cameras = []
                tgt_cameras = []
                task_cameras = []

                near = torch.Tensor([self.near]).to(images.device)
                far = torch.Tensor([self.far]).to(images.device)

                for order, camera_index in enumerate(all_indices):
                    
                    cam = Camera(
                        colmap_id=f"{camera_index:04d}",
                        image_name=f"{scene_id}_{camera_index:04d}",
                        uid=camera_index,
                        near=near, far=far,
                        data_device=images.device,
                        image=images[order],
                        raw_image_shape=raw_image_shapes[order],
                        extrinsics=extrinsics[order],
                        intrinsics=intrinsics[order],
                        gt_alpha_mask=masks[order] if masks is not None else None
                    ).to(images.device)

                    if camera_index in context_indices:
                        ctxt_cameras.append(cam)
                    if camera_index in target_indices:
                        tgt_cameras.append(cam)
                    
                    task_cameras.append(cam)

                yield ctxt_cameras, tgt_cameras, task_cameras, test_num

    @classmethod
    def convert_poses(
        cls, 
        scan_dir: Path, 
        img_shape: tuple[int, int], 
        depth_shape: tuple[int, int] = (1, 1)
    ):
        poses_dir = scan_dir / "data" / "pose"
        poses_files = sorted(poses_dir.glob("*.*"), key=cls.get_order)
        b = len(poses_files)

        color_intrinsics_path = scan_dir / "data" / "intrinsic" / "intrinsic_color.txt"
        depth_intrinsics_path = scan_dir / "data" / "intrinsic" / "intrinsic_depth.txt"

        color_intrinsics = torch.from_numpy(np.loadtxt(color_intrinsics_path))[:3, :3]
        depth_intrinsics = torch.from_numpy(np.loadtxt(depth_intrinsics_path))[:3, :3]

        # Normalize intrinsics to adjust with Re10K data ingestion
        color_intrinsics[0, 0] /= img_shape[1]
        color_intrinsics[1, 1] /= img_shape[0]
        color_intrinsics[0, 2] /= img_shape[1]
        color_intrinsics[1, 2] /= img_shape[0]

        depth_intrinsics[0, 0] /= depth_shape[1]
        depth_intrinsics[1, 1] /= depth_shape[0]
        depth_intrinsics[0, 2] /= depth_shape[1]
        depth_intrinsics[1, 2] /= depth_shape[0]

        color_intrinsics = repeat(color_intrinsics, "h w -> b h w", b=b)
        depth_intrinsics = repeat(depth_intrinsics, "h w -> b h w", b=b)

        poses = []

        for file in poses_files:
            pose = np.loadtxt(file)
            pose = torch.from_numpy(pose)
            # pose[:3, 1] *= -1
            # pose[:3, 2] *= -1
            poses.append(pose)

        poses = torch.stack(poses)

        return (
            color_intrinsics.type(torch.float32), 
            depth_intrinsics.type(torch.float32), 
            poses.type(torch.float32)       # This is actually c2w matrix
        )
    
    def convert_images(
        self,
        image_paths: list[Path],
    ) -> Float[Tensor, "batch 3 height width"] | Float[Tensor, "batch 1 height width"]:
        torch_images = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path), -1)
            torch_images.append(self.to_tensor(image))

        img_batch = torch.stack(torch_images)

        # Add channel dimension (required for depth images)
        if img_batch.dim() == 3:
            img_batch = img_batch.unsqueeze(1)
        
        return img_batch.type(torch.float32)
    
    @classmethod
    def get_data_paths(cls, data_type: Literal['color', 'depth'], scan_dir: Path):
        image_dir = scan_dir / "data" / data_type
        image_files = sorted(image_dir.glob("*.*"), key=cls.get_order)
        return image_files
    
    @classmethod
    def get_order(cls, file):
        file_pattern = re.compile(r'.*?(\d+).*')
        match = file_pattern.match(file.name)
        if not match:
            return math.inf
        return int(match.groups()[0])
    
    def get_scene_cameras(self, scene: str, view_ids: list[int]):

        scene_path_candidates = [path for path in self.scenes if scene in path.name]

        assert len(scene_path_candidates) == 1, f"Scene {scene} not found in dataset"
        scene_path = scene_path_candidates[0]

        # depth_paths = self.get_data_paths("depth", sample)
        image_paths = self.get_data_paths("color", scene_path)

        sample_image = self.convert_images(image_paths[:1])[0]

        intrinsics, _, extrinsics = self.convert_poses(
            scene_path, 
            tuple(sample_image.shape[-2:]), 
            tuple(sample_image.shape[-2:])
        )

        # Load the images.
        # all_indices = view_ids
        all_indices = [idx for idx in range(len(extrinsics))]
        
        images = [image_paths[index] for index in all_indices]
        images = self.convert_images(images).to(torch.device("cuda"))

        # Crop 10 pixels from sides of Scannet images because it has black borders
        images = crop_sides(images, 10)
        
        raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

        intrinsics = intrinsics[all_indices].to(images.device)
        extrinsics = extrinsics[all_indices].to(images.device)

        images, intrinsics, depths, masks = rescale_and_crop(
            images, 
            intrinsics, 
            tuple(self.cfg.image_shape),
            depths=None,
            masks=None
        )

        cameras = []

        near = torch.Tensor([self.near]).to(images.device)
        far = torch.Tensor([self.far]).to(images.device)

        for order, camera_index in enumerate(all_indices):
            cam = Camera(
                colmap_id=f"{camera_index:04d}",
                image_name=f"{scene}_{camera_index:04d}",
                uid=camera_index,
                near=near, far=far,
                data_device=images.device,
                image=images[order],
                raw_image_shape=raw_image_shapes[order],
                extrinsics=extrinsics[order],
                intrinsics=intrinsics[order],
                gt_alpha_mask=masks[order] if masks is not None else None
            ).to(images.device)

            cameras.append(cam)

        return cameras