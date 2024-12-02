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
import numpy as np
import cv2 as cv

from .dataset import DatasetCfgCommon
from .types import Stage
from .view_sampler import ViewSampler
from ..geometry.projection import get_fov
from src.logging import cyan
from .camera_dataset import CameraDataset


def load_K_Rt_from_P(filename, P=None):
    if P is None:
        lines = open(filename).read().splitlines()
        if len(lines) == 4:
            lines = lines[1:]
        lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines)]
        P = np.asarray(lines).astype(np.float32).squeeze()

    out = cv.decomposeProjectionMatrix(P)
    K = out[0]
    R = out[1]
    t = out[2]

    K = K / K[2, 2]
    intrinsics = np.eye(4)
    intrinsics[:3, :3] = K

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()  # ? why need transpose here
    pose[:3, 3] = (t[:3] / t[3])[:, 0]

    return intrinsics, pose  # ! return cam2world matrix here


@dataclass
class CameraDatasetDTUTestCfg(DatasetCfgCommon):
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


class CameraDatasetDTUTest(CameraDataset):
    cfg: CameraDatasetDTUTestCfg

    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: CameraDatasetDTUTestCfg,
        stage: Stage,
        view_sampler: ViewSampler
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler

        self.root = Path("./datasets/DTU_TEST/set0")

        assert stage == "test", "Currently only testing is supported for mesh datasets"

        print(cyan(f"Dataset is prepared for Finetuning: {self.cfg.is_finetuning}"))

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        # Collect chunks.
        self.scenes = [scene_path for scene_path in self.root.iterdir() if scene_path.is_dir()]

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
            
            for scene_path in self.scenes:
                if scene_path.name in scene_id:
                    break

            image_paths = sorted((scene_path / "image").glob("*.png"))
            images = self.convert_images(image_paths)
            extrinsics, intrinsics = self.convert_poses(scene_path, tuple(images.shape))

            context_indices, target_indices = self.view_sampler.sample(
                scene_id_w_test_num,
                extrinsics,
                intrinsics,
            )
            context_indices = context_indices.tolist()
            target_indices = target_indices.tolist()

            task_indices = [0, 1, 2]
            
            print(cyan(f"Context indices: {context_indices}"))
            print(cyan(f"Target indices: {target_indices}"))
            print(cyan(f"Task indices: {task_indices}"))

            # # Scale the intrinsics early to account for image scaling
            # *_, h_in, w_in = images.shape
            # h_out, w_out = self.cfg.image_shape
            # scale_factor = max(h_out / h_in, w_out / w_in)
            # intrinsics[:, :1] *= scale_factor
            # intrinsics[:, 1:2] *= scale_factor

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
                test_num,
            )

    @classmethod
    def convert_poses(
        cls, 
        scene_dir: Path, 
        img_shape: tuple[int, int, int, int]
    ) -> tuple[Float[Tensor, "batch 4 4"], Float[Tensor, "batch 3 3"]]:
        num_imgs, c, h, w = img_shape
        cam_file = scene_dir / "cameras.npz"

        # Load the cameras.
        camera_dict = np.load(cam_file, allow_pickle=True)
        world_mats_np = [
            camera_dict['world_mat_%d' % idx].astype(np.float32) 
            for idx in range(num_imgs)
        ]

        intrinsics = []
        poses = []

        for idx in range(num_imgs):
            P = world_mats_np[idx]
            P = P[:3, :4]
            intr, c2w = load_K_Rt_from_P(None, P)

            intr[:1] /= w
            intr[1:2] /= h

            c2w[:3, 3] /= 200.0

            intrinsics.append(torch.from_numpy(intr[:3, :3]))
            poses.append(torch.from_numpy(c2w))

        intrinsics = torch.stack(intrinsics)
        poses = torch.stack(poses)

        return (
            poses.type(torch.float32), 
            intrinsics.type(torch.float32)
        )

    @classmethod
    def convert_images(cls, image_paths: list[Path]) -> Float[Tensor, "batch 3 height width"]:
        images = [Image.open(image_path) for image_path in image_paths]
        tensor_images = torch.stack([cls.to_tensor(image) for image in images])
        return tensor_images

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
    def scale_vertices(cls, vertices):
        """
        The conversion of data from MVS dataset scales the extrinsics matrix last column
        (camera position) by (1. / 200). This function scales the vertices to the new scale.
        """
        return vertices / 200.0
    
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
        for scene_id_w_test_num in self.scene_ids:
            scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
            test_num = scene_id_w_test_num.split("_")[-1]
            
            if scene_id != chosen_scene:
                continue

            for scene_path in self.scenes:
                if scene_path.name in scene_id:
                    break

            image_paths = sorted((scene_path / "image").glob("*.png"))
            images = self.convert_images(image_paths)
            extrinsics, intrinsics = self.convert_poses(scene_path, tuple(images.shape))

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
                scene_id,
                test_num=test_num,
            )