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

from .dataset import DatasetCfgCommon
from .dataset_re10k import DatasetRE10k
from .types import Stage
from .view_sampler import ViewSampler
from .camera import Camera
from .shims.crop_shim import rescale_and_crop
from ..geometry.projection import get_fov
from src.logging import cyan


@dataclass
class CameraDatasetRE10kCfg(DatasetCfgCommon):
    name: Literal["camera_re10k"]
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


class CameraDatasetRE10k(IterableDataset):
    cfg: CameraDatasetRE10kCfg
    stage: Stage
    view_sample: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetRE10kCfg,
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
            root = root / self.data_stage
            root_chunks = sorted(
                [path for path in root.iterdir() if path.suffix == ".torch"]
            )
            self.chunks.extend(root_chunks)

        if len(cfg.scene_ids) == 0:
            self.scene_ids = list(self.view_sampler.index.keys())
        else:
            self.scene_ids = cfg.scene_ids
        
        self.chunks = [self.index[scene_id] for scene_id in self.scene_ids]

    def __iter__(self):

        # When testing, the data loaders alternate chunks.
        worker_info = torch.utils.data.get_worker_info()
        if self.stage == "test" and worker_info is not None:
            self.chunks = [
                chunk
                for chunk_index, chunk in enumerate(self.chunks)
                if chunk_index % worker_info.num_workers == worker_info.id
            ]

        for chunk_path in self.chunks:
            # print(chunk_path)
            # Load the chunk.
            chunk = torch.load(chunk_path)

            for sample in chunk:
                scene = sample["key"]

                if scene not in self.scene_ids:
                    continue

                extrinsics, intrinsics = DatasetRE10k.convert_poses(sample["cameras"])

                assert len(extrinsics) !=0, f"`scene_id`: {scene} is invalid! Choose a valid Re10K scene ID."

                try:
                    context_indices, target_indices = self.view_sampler.sample(
                        scene,
                        extrinsics,
                        intrinsics,
                    )

                    if self.cfg.is_finetuning:
                        # If we are finetuning, pick all cameras
                        task_indices = torch.arange(len(extrinsics)).tolist()
                    else:
                        # Otherwise we are doing mesh extraction
                        task_indices = [
                            idx for idx in range(
                                context_indices.min().item(), 
                                context_indices.max().item()+1
                            )
                        ]
                    # reverse the context
                    # context_indices = torch.flip(context_indices, dims=[0])
                    # print(context_indices)
                except ValueError:
                    # Skip because the example doesn't have enough frames.
                    continue

                # Skip the example if the field of view is too wide.
                if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                    print(f"Skipping {scene} because the field of view is too wide.")
                    continue

                # Load the images.

                images = [sample['images'][index] for index in task_indices]
                images = self.convert_images(images).to(torch.device("cuda"))

                intrinsics = intrinsics[task_indices].to(images.device)
                extrinsics = extrinsics[task_indices].to(images.device)

                raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

                # Skip the example if the images don't have the right shape.
                if self.cfg.highres:
                    expected_shape = (3, 720, 1280)
                else:
                    expected_shape = (3, 360, 640)

                image_invalid = images.shape[1:] != expected_shape
                if self.cfg.skip_bad_shape and image_invalid:
                    print(
                        f"Skipped bad example {scene}. Context shape was "
                        f"{images.shape[1:]} but expected {expected_shape}."
                    )
                    continue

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

                for order, camera_index in enumerate(task_indices):
                    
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

                    if camera_index in context_indices:
                        ctxt_cameras.append(cam)
                    if camera_index in target_indices:
                        tgt_cameras.append(cam)
                    
                    task_cameras.append(cam)

                # mesh_cameras = get_mesh_cameras(ctxt_cameras[0], ctxt_cameras[-1])
                test_num = "00"
                yield ctxt_cameras, tgt_cameras, task_cameras, test_num

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
    ) -> Float[Tensor, "batch 3 height width"]:
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    @property
    def index(self):
        merged_index = {}
        data_stages = [self.data_stage]

        for data_stage in data_stages:
            for i, root in enumerate(self.cfg.roots):
                # Load the root's index.
                with (root / data_stage / "index.json").open("r") as f:
                    index = json.load(f)
                index = {k: Path(root / data_stage / v) for k, v in index.items()}

                # The constituent datasets should have unique keys.
                assert not (set(merged_index.keys()) & set(index.keys()))

                # Merge the root's index into the main index.
                merged_index = {**merged_index, **index}
        return merged_index