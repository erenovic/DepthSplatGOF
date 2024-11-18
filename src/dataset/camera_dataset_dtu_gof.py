from dataclasses import dataclass
from typing import Literal, Optional
from pathlib import Path
import torch
from torch.utils.data import IterableDataset
import torchvision.transforms as tf
from jaxtyping import Float, UInt8
from torch import Tensor
from PIL import Image
from io import BytesIO
import json
import os

from .dataset import DatasetCfgCommon
from .dataset_re10k import DatasetRE10k
from .types import Stage
from .view_sampler import ViewSampler
from .view_sampler.view_sampler_evaluation import ViewSamplerEvaluation
from .camera import Camera
from .shims.crop_shim import rescale_and_crop
from ..geometry.projection import get_fov
from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan
from src.dataset.colmap_utils.colmap_loader import read_intrinsics_binary, read_extrinsics_binary, qvec2rotmat, getView2World, PILtoTorch


@dataclass
class CameraDatasetDTUCfg(DatasetCfgCommon):
    name: Literal["camera_dtu_gof"]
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
    use_index_to_load_chunk: Optional[bool] = False
    is_finetuning: bool = False


class CameraDatasetDTU(IterableDataset):
    cfg: CameraDatasetDTUCfg
    stage: Stage
    view_sample: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0

    @classmethod
    def cam_dir(cls, scene_path: Path): return scene_path / "sparse" / "0"

    @classmethod
    def img_dir(cls, scene_path: Path): return scene_path / "images"

    def __init__(
        self,
        cfg: CameraDatasetDTUCfg,
        stage: Stage,
        view_sampler: ViewSampler
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()

        assert stage == "test", "Currently only testing is supported for mesh datasets"

        print(cyan(f"Dataset is prepared for Finetuning: {self.cfg.is_finetuning}"))

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        # Collect chunks.
        self.chunks = []
        for root in cfg.roots:
            root_chunks = sorted([path for path in root.iterdir()])
            self.chunks.extend(root_chunks)

        if len(cfg.scene_ids) == 0:
            self.scene_ids = list(self.view_sampler.index.keys())
        else:
            self.scene_ids = cfg.scene_ids

    def __iter__(self):

        # When testing, the data loaders alternate chunks.
        worker_info = torch.utils.data.get_worker_info()
        if self.stage == "test" and worker_info is not None:
            self.chunks = [
                chunk
                for chunk_index, chunk in enumerate(self.chunks)
                if chunk_index % worker_info.num_workers == worker_info.id
            ]

        for scene_id_w_test_num in self.scene_ids:
            scene_id = scene_id_w_test_num.split("_")[0]

            for scene_path in self.chunks:
                if scene_id != scene_path.name:
                    continue
                
                # Load the scene.
                cam_dir = self.cam_dir(scene_path)
                img_dir = self.img_dir(scene_path)
                
                extrinsics, intrinsics, image_paths = self.convert_poses(
                    cam_dir / "cameras.bin",
                    cam_dir / "images.bin",
                    img_dir
                )

                assert len(extrinsics) !=0, f"{scene_id} is invalid! Choose a valid DTU scene ID."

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

                # Skip the example if the field of view is too wide.
                if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                    print(f"Skipping {scene_id} because the field of view is too wide.")
                    continue
                
                # Load the images.
                all_indices = list(set(task_indices + context_indices + target_indices))
                image_paths_list = [image_paths[index] for index in all_indices]
                images, masks = self.convert_images_and_masks(image_paths_list)
                images = images.cuda().contiguous()

                # Select the cameras
                intrinsics = intrinsics[all_indices].to(images.device).contiguous()
                extrinsics = extrinsics[all_indices].to(images.device).contiguous()

                raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

                images, intrinsics, depths, masks = rescale_and_crop(
                    images,
                    intrinsics, 
                    tuple(self.cfg.image_shape),
                    depths=None,
                    masks=masks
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
                        gt_alpha_mask=masks[order]
                    ).to(images.device)

                    if camera_index in context_indices:
                        ctxt_cameras.append(cam)
                    if camera_index in target_indices:
                        tgt_cameras.append(cam)
                    
                    task_cameras.append(cam)

                # mesh_cameras = get_mesh_cameras(ctxt_cameras[0], ctxt_cameras[-1])
                test_num = scene_id_w_test_num.split("_")[-1]
                yield ctxt_cameras, tgt_cameras, task_cameras, test_num

    @classmethod
    def convert_poses(
        cls, 
        extrinsics_path: Path, 
        intrinsics_path: Path, 
        image_dir: Path
    ) -> tuple[torch.Tensor, torch.Tensor, list[Path]]:
        cameras = read_intrinsics_binary(extrinsics_path)
        images = read_extrinsics_binary(intrinsics_path)
        img_ids = sorted([im.id for im in images.values()])

        extrinsics = torch.zeros((len(images), 4, 4))
        intrinsics = torch.zeros((len(images), 3, 3))
        image_paths = []

        for cam_idx, img_id in enumerate(img_ids):
            img = images[img_id]
            cam = cameras[img.camera_id]

            rotmat = qvec2rotmat(img.qvec)
            tvec = img.tvec

            c2w = getView2World(rotmat, tvec)

            focal_x = cam.params[0]
            focal_y = cam.params[1]
            W, H = cam.width, cam.height

            intr = torch.tensor([
                [focal_x, 0, W/2.],
                [0, focal_y, H/2.],
                [0, 0, 1]
            ]).float()

            intr[0, 0] /= W
            intr[1, 1] /= H
            intr[0, 2] /= W
            intr[1, 2] /= H
            intr[2, 2] = 1
            
            extrinsics[cam_idx] = c2w
            intrinsics[cam_idx] = intr

            image_path = image_dir / img.name

            if not os.path.exists(image_path) or "sky_mask" in img.name:
                print("skip =====", image_path)
                continue
            
            image_paths.append(image_path)

        return extrinsics, intrinsics, image_paths
    
    @classmethod
    def convert_images_and_masks(cls, image_paths_list: list[Path]) -> tuple[Tensor, Tensor]:
        image_list = [Image.open(image_path) for image_path in image_paths_list]
        resolutions = [(image.width, image.height) for image in image_list]

        images = torch.zeros((len(image_list), 3, resolutions[0][1], resolutions[0][0]))
        masks = torch.zeros((len(image_list), 1, resolutions[0][1], resolutions[0][0]))
        for order, (image, resolution) in enumerate(zip(image_list, resolutions)):
            if len(image.split()) > 3:

                resized_image_rgb = torch.cat(
                    [PILtoTorch(im, resolution) for im in image.split()[:3]], 
                    dim=0
                )
                loaded_mask = PILtoTorch(image.split()[3], resolution)
                gt_image = resized_image_rgb
            else:
                resized_image_rgb = PILtoTorch(image, resolution)
                loaded_mask = None
                gt_image = resized_image_rgb

            images[order] = gt_image

            if loaded_mask is not None:
                masks[order] = loaded_mask

        return images, masks

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage