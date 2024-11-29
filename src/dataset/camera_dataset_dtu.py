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
from .view_sampler.view_sampler_evaluation import ViewSamplerEvaluation
from .camera import Camera
from .shims.crop_shim import rescale_and_crop
from ..geometry.projection import get_fov
from src.dataset.view_sampler.adaptive_sampling import pose_distance
from src.logging import cyan
from .camera_dataset import CameraDataset


@dataclass
class CameraDatasetDTUCfg(DatasetCfgCommon):
    name: Literal["camera_dtu"]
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


class CameraDatasetDTU(CameraDataset):
    cfg: CameraDatasetDTUCfg

    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0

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
    
        for scene_id_w_test_num in self.scene_ids:
            scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
            test_num = scene_id_w_test_num.split("_")[-1]
            
            chunk_path = self.index[scene_id]
            # Load the chunk.
            chunk = torch.load(chunk_path)


            for sample in chunk:
                scene = sample["key"]

                if scene != scene_id:
                    continue

                extrinsics, intrinsics = self.convert_poses(sample["cameras"])

                assert len(extrinsics) !=0, f"`scene_id`: {scene} is invalid! Choose a valid Re10K scene ID."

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
                    sample["images"],
                    self.near,
                    self.far,
                    tuple(self.cfg.image_shape),
                    scene_id,
                    test_num,
                )

    @classmethod
    def convert_poses(cls, poses) -> tuple[Float[Tensor, "batch 4 4"], Float[Tensor, "batch 3 3"]]:
        return DatasetRE10k.convert_poses(poses)

    @classmethod
    def convert_images(
        cls, images: list[UInt8[Tensor, "..."]],
    ) -> Float[Tensor, "batch 3 height width"]:
        return DatasetRE10k.convert_images(images)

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
    
    @classmethod
    def rescale_vertices(cls, vertices):
        """
        The conversion of data from MVS dataset scales the extrinsics matrix last column
        (camera position) by (1. / 200). This function rescales the vertices to the original scale.
        """
        return vertices * 200.0
    
    @classmethod
    def rescale_camera_params(cls, extrinsics, intrinsics):
        """
        The conversion of data from MVS dataset scales the extrinsics matrix last column
        (camera position) by (1. / 200). This function rescales the extrinsics to the original scale.
        """
        extrinsics[:, :, -1] *= 200.0
        # intrinsics[:, :2] *= 0.25
        return extrinsics, intrinsics
    
    def get_cameras_from_indices(
        self, 
        chosen_scene: str, 
        test_num: str, 
        ctxt_cam_indices: list[int],
        tgt_cam_indices: list[int],
        mesh_cam_indices: list[int],
    ):
        chunk_path = self.index[chosen_scene]

        # Load the chunk.
        chunk = torch.load(chunk_path)

        for sample in chunk:
            scene = sample["key"]

            if scene != chosen_scene:
                continue

            extrinsics, intrinsics = self.convert_poses(sample["cameras"])

            # Skip the example if the field of view is too wide.
            if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                print(f"Skipping {scene} because the field of view is too wide.")
                continue

            return self.cam_iterator(
                intrinsics,
                extrinsics,
                ctxt_cam_indices,
                tgt_cam_indices,
                mesh_cam_indices,
                sample["images"],
                self.near,
                self.far,
                tuple(self.cfg.image_shape),
                scene,
                test_num=test_num,
            )