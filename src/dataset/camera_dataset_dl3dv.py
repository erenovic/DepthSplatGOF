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

from .dataset import DatasetCfgCommon
from .dataset_dl3dv import DatasetDL3DV
from .types import Stage
from .view_sampler import ViewSampler
from .camera import Camera
from .shims.crop_shim import rescale_and_crop
from ..geometry.projection import get_fov
from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan


@dataclass
class CameraDatasetDL3DVCfg(DatasetCfgCommon):
    name: Literal["camera_dl3dv"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_len: int
    test_chunk_interval: int
    train_times_per_scene: int
    test_times_per_scene: int
    ori_image_shape: list[int]
    scene_ids: list[str]
    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = True
    no_mix_test_set: bool = True
    load_depth: bool = False
    min_views: int = 0
    max_views: int = 0
    highres: bool = False
    sort_target_index: Optional[bool] = False
    overfit_max_views: Optional[int] = None
    sort_context_index: Optional[bool] = False
    use_index_to_load_chunk: Optional[bool] = False
    is_finetuning: bool = False


class CameraDatasetDL3DV(IterableDataset):
    cfg: CameraDatasetDL3DVCfg
    stage: Stage
    view_sample: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetDL3DVCfg,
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

                extrinsics, intrinsics = DatasetDL3DV.convert_poses(sample["cameras"])

                assert len(extrinsics) !=0, f"`scene_id`: {scene} is invalid! Choose a valid Re10K scene ID."

                try:
                    context_indices, target_indices = self.view_sampler.sample(
                        scene,
                        extrinsics,
                        intrinsics,
                        min_context_views=self.cfg.min_views,
                        max_context_views=self.cfg.max_views
                    )
                    context_indices = (
                        context_indices.sort()[0]
                        if self.cfg.sort_context_index
                        else context_indices
                    ).tolist()
                    target_indices = (
                        target_indices.sort()[0]
                        if self.cfg.sort_target_index
                        else target_indices
                    ).tolist()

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
                    
                except ValueError:
                    # Skip because the example doesn't have enough frames.
                    continue
                
                # Skip the example if the field of view is too wide.
                if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                    continue

                # Load the images.
                all_indices = list(set(task_indices + context_indices + target_indices))
                images = [sample['images'][index] for index in all_indices]
                
                try:
                    images = self.convert_images(images).to(torch.device("cuda"))
                except OSError:
                    # some data might be corrupted
                    continue

                raw_image_shapes = [(image.shape[-2], image.shape[-1]) for image in images]

                # Skip the example if the images don't have the right shape.
                expected_shape = tuple([3, *self.cfg.ori_image_shape])  # (3, 270, 480) or (3, 540, 960)

                image_invalid = images.shape[1:] != expected_shape

                if self.cfg.skip_bad_shape and image_invalid:
                    print(
                        f"Skipped bad example {scene}. Context shape was "
                        f"{images.shape[1:]} but expected {expected_shape}."
                    )
                    continue

                # check the extrinsics
                if any(torch.isnan(torch.det(extrinsics[task_indices][:, :3, :3]))):
                    print('invalid extrinsics')
                    continue
                if not torch.allclose(torch.det(extrinsics[task_indices][:, :3, :3]), torch.det(extrinsics[target_indices][:, :3, :3]).new_tensor(1)):
                    print('invalid extrinsics')
                    continue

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