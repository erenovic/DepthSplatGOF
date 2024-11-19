import json
from dataclasses import dataclass
from typing import Literal, Callable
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
from .shims.crop_shim import rescale_and_crop

from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan


@dataclass
class CameraDatasetScannetPPCfg(DatasetCfgCommon):
    name: Literal["camera_scannetpp"]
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


class CameraDatasetScannetPP(IterableDataset):
    cfg: CameraDatasetScannetPPCfg

    scenes: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetScannetPPCfg,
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
            root = root / "undistorted"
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

        for sample in self.scenes:
            scene = sample.name

            if scene not in self.scene_ids:
                continue
            
            # depth_paths = self.get_data_paths("depth", sample)
            color_dir = self.color_dir(sample)
            image_paths = self.sort_paths(list(color_dir.glob("*.*")))
            
            sample_image = self.convert_images(image_paths[:1])[0]

            intrinsics, _, extrinsics = self.convert_poses(
                sample, image_paths, tuple(sample_image.shape[-2:]), None
            )

            # A small hack with a while loop to keep sampling new indices
            # until we get a valid sample
            while True:
                try:
                    ctxt_file_names, tgt_file_names = self.view_sampler.sample(
                        scene,
                        extrinsics,
                        intrinsics,
                    )
                    context_indices = [
                        image_paths.index(self.color_dir(sample) / ctxt_file) 
                        for ctxt_file in ctxt_file_names
                    ]
                    target_indices = [
                        image_paths.index(self.color_dir(sample) / tgt_file) 
                        for tgt_file in tgt_file_names
                    ]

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

            self.cam_iterator(
                intrinsics,
                extrinsics,
                context_indices, 
                target_indices, 
                task_indices,
                image_paths,
                self.near,
                self.far,
                tuple(self.cfg.image_shape),
                scene,
                self.to_tensor
            )

    def cam_iterator(
        cls,
        intrinsics: Tensor,
        extrinsics: Tensor,
        context_indices: list, 
        target_indices: list, 
        task_indices: list,
        image_paths: list[Path],
        near: float,
        far: float,
        image_shape: tuple[int, int],
        scene: str,
        to_tensor_func: Callable = tf.ToTensor(),
    ):
        # Load the images.
        all_indices = list(set(task_indices + context_indices + target_indices))
        images = [image_paths[index] for index in all_indices]
        images = cls.convert_images(images, to_tensor_func).to(torch.device("cuda"))

        raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

        intrinsics = intrinsics[all_indices].to(images.device)
        extrinsics = extrinsics[all_indices].to(images.device)

        images, intrinsics, depths, masks = rescale_and_crop(
            images, 
            intrinsics, 
            tuple(image_shape),
            depths=None,
            masks=None
        )

        ctxt_cameras = []
        tgt_cameras = []
        task_cameras = []

        near = torch.Tensor([near]).to(images.device)
        far = torch.Tensor([far]).to(images.device)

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
                gt_alpha_mask=masks[order] if masks is not None else None,
            ).to(images.device)

            if camera_index in context_indices:
                ctxt_cameras.append(cam)
            if camera_index in target_indices:
                tgt_cameras.append(cam)
            
            task_cameras.append(cam)

        test_num = "00"
        yield ctxt_cameras, tgt_cameras, task_cameras, test_num

    @classmethod
    def convert_poses(
        cls, 
        scan_dir: Path, 
        img_paths: list[Path], 
        img_shape: tuple[int, int], 
        depth_shape: tuple[int, int] | None
    ):
        poses = []

        with open(cls.pose_path(scan_dir), "r") as f:
            camera_dict = json.load(f)

            # Arrange camera intrinsics
            color_intrinsics = torch.eye(3, dtype=torch.float32)
            color_intrinsics[0, 0] = camera_dict["fl_x"] / img_shape[1]
            color_intrinsics[1, 1] = camera_dict["fl_y"] / img_shape[0]
            color_intrinsics[0, 2] = camera_dict["cx"] / img_shape[1]
            color_intrinsics[1, 2] = camera_dict["cy"] / img_shape[0]
            
            if depth_shape:
                depth_intrinsics[0, 0] /= depth_shape[1]
                depth_intrinsics[1, 1] /= depth_shape[0]
                depth_intrinsics[0, 2] /= depth_shape[1]
                depth_intrinsics[1, 2] /= depth_shape[0]
                
            # Add poses to a single dictionary for ease
            pose_dict = {}
            for file_pose in (camera_dict["frames"] + camera_dict["test_frames"]):
                pose_dict[file_pose["file_path"]] = {
                    "transform_matrix": file_pose["transform_matrix"],
                    "is_bad": file_pose["is_bad"]
                }
            
            bad_filtered_img_paths = img_paths.copy()

            for img_path in img_paths:
                img_name = img_path.name

                if pose_dict[img_name]["is_bad"]:
                    bad_filtered_img_paths.remove(img_path)
                    continue

                pose = pose_dict[img_name]["transform_matrix"]
                pose = torch.tensor(pose)
                pose[:3, 1] *= -1
                pose[:3, 2] *= -1
                poses.append(pose)

            poses = torch.stack(poses)

        b = len(bad_filtered_img_paths)
        color_intrinsics = repeat(color_intrinsics, "h w -> b h w", b=b)

        if depth_shape:
            depth_intrinsics = repeat(depth_intrinsics, "h w -> b h w", b=b)
            depth_intrinsics = depth_intrinsics.type(torch.float32)
        else:
            depth_intrinsics = None

        img_paths = bad_filtered_img_paths

        return (
            color_intrinsics.type(torch.float32), 
            depth_intrinsics, 
            poses.type(torch.float32)       # This is actually c2w matrix
        )
    
    @classmethod
    def convert_images(
        cls,
        image_paths: list[Path],
        to_tensor_func: Callable
    ) -> Float[Tensor, "batch 3 height width"] | Float[Tensor, "batch 1 height width"]:
        torch_images = []
        for image_path in image_paths:
            image = cv2.imread(str(image_path), -1)
            torch_images.append(to_tensor_func(image))

        img_batch = torch.stack(torch_images)

        # Add channel dimension (required for depth images)
        if img_batch.dim() == 3:
            img_batch = img_batch.unsqueeze(1)
        
        return img_batch.type(torch.float32)
    
    @classmethod
    def color_dir(cls, scan_dir: Path):
        return scan_dir / "undistorted_images"

    @classmethod
    def pose_path(cls, scan_dir: Path):
        return scan_dir / "nerfstudio" / "transforms_undistorted.json"
    
    @classmethod
    def get_data_paths(cls, data_type: Literal['color', 'depth'], scan_dir: Path):
        if data_type == 'color':
            image_dir = scan_dir / "undistorted_images"
        elif data_type == 'depth':
            raise NotImplementedError
        
        image_files = sorted(image_dir.glob("*.*"), key=cls.get_file_order)
        return image_files
    
    @classmethod
    def sort_paths(cls, paths: list[Path]):
        return sorted(paths, key=cls.get_file_order)
    
    @classmethod
    def get_file_order(cls, file):
        file_pattern = re.compile(r'.*?(\d+).*')
        match = file_pattern.match(file.name)
        if not match:
            return math.inf
        return int(match.groups()[0])