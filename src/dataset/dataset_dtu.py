import json
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional, Callable

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset

from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler
from src.logging import cyan
from src.dataset.view_sampler.adaptive_sampling import sample_views


@dataclass
class DatasetDTUCfg(DatasetCfgCommon):
    name: Literal["dtu"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_len: int
    test_chunk_interval: int
    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = True
    train_times_per_scene: int = 1
    highres: bool = False
    use_index_to_load_chunk: Optional[bool] = False


class DatasetDTU(IterableDataset):
    cfg: DatasetDTUCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: Callable = tf.ToTensor()
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0
    SCALING_FACTOR: float = (1 / 200.)  # To adjust the scale of scene

    def __init__(
        self,
        cfg: DatasetDTUCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        print(cyan("Loading all scenes together"))
        self.pair_filepath = cfg.roots[0] / "dtu_pairs.txt"
        with open(cfg.roots[0] / (self.data_stage + ".txt")) as f:
            self.scans = [line.rstrip() for line in f.readlines()]

        self.num_all_imgs = 49
        self.metas, self.ref_src_pairs = self.build_metas()
        self.extrinsics, intrinsics, self.near_fars = self.load_cam_info(self.num_all_imgs)
        self.intrinsics = intrinsics[:, :3, :3]
        self.extrinsics = torch.inverse(self.extrinsics)
        
        self.build_remap([x for x in range(self.num_all_imgs)])

        # if self.cfg.overfit_to_scene is not None:
        #     chunk_path = self.index[self.cfg.overfit_to_scene]
        #     self.chunks = [chunk_path] * len(self.chunks)
        # if self.stage == "test":
        #     # testing on a subset for fast speed
        #     self.chunks = self.chunks[::cfg.test_chunk_interval]

    def build_remap(self, allview_ids: list[int]):
        self.remap = np.zeros(np.max(allview_ids) + 1).astype('int')
        for i, item in enumerate(allview_ids):
            self.remap[item] = i

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def __iter__(self):
        # Chunks must be shuffled here (not inside __init__) for validation to show
        # random chunks.
        if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train")):
            self.metas = self.shuffle(self.metas)

        # When testing, the data loaders alternate chunks.
        worker_info = torch.utils.data.get_worker_info()
        if self.stage == "test" and worker_info is not None:
            self.metas = [
                meta
                for meta_index, meta in enumerate(self.metas)
                if meta_index % worker_info.num_workers == worker_info.id
            ]

        for meta in self.metas:
            scan, light_idx, ref_view, src_views = meta

            # ctxt_view_ids = self.shuffle(src_views)[:self.view_sampler.num_context_views]
            # tgt_view_ids = [ref_view]

            # ctxt_view_ids = src_view_ids[:self.view_sampler.num_context_views]
            # tgt_view_candidates = sample_views(self.extrinsics, ctxt_view_ids)
            # tgt_view_ids = [x for x in tgt_view_candidates if x not in ctxt_view_ids]
            # tgt_view_ids = self.shuffle(tgt_view_ids)[
            #     :self.view_sampler.num_target_views
            # ]
            context_indices, target_indices = self.view_sampler.sample(
                scan,               # Dummy
                self.extrinsics,
                self.intrinsics,    # Dummy
            )
            context_indices = context_indices.tolist()
            target_indices = target_indices.tolist()

            all_ids = context_indices + target_indices
            # extrinsics, intrinsics = self.convert_poses(view_paths)
            extrinsics = self.extrinsics[self.remap[all_ids]]
            intrinsics = self.intrinsics[self.remap[all_ids]]
            near_fars = self.near_fars[self.remap[all_ids]]

            # Load the images.
            image_paths = [
                self.cfg.roots[0] / 
                f"Rectified/{scan}_train/rect_{view_id + 1:03d}_{light_idx}_r5000.png"
                for view_id in all_ids
            ]
            images = self.convert_images(image_paths)

            H, W = images.shape[-2:]

            extrinsics[:, :3, 3] *= self.SCALING_FACTOR         # To adjust the scale of scene
            near_fars *= self.SCALING_FACTOR                    # To adjust the scale of scene
            intrinsics[:, 0] /= W
            intrinsics[:, 1] /= H

            # Skip the example if the field of view is too wide.
            if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                continue

            example = {
                "context": {
                    "extrinsics": extrinsics[:len(context_indices)],
                    "intrinsics": intrinsics[:len(context_indices)],
                    "image": images[:len(context_indices)],
                    "near": near_fars[:len(context_indices), 0],
                    "far": near_fars[:len(context_indices), 1],
                    "index": torch.Tensor(context_indices),
                },
                "target": {
                    "extrinsics": extrinsics[len(context_indices):],
                    "intrinsics": intrinsics[len(context_indices):],
                    "image": images[len(context_indices):],
                    "near": near_fars[len(context_indices):, 0],
                    "far": near_fars[len(context_indices):, 1],
                    "index": torch.Tensor(target_indices),
                },
                "scene": scan,
            }

            if self.stage == "train" and self.cfg.augment:
                example = apply_augmentation_shim(example)
            yield apply_crop_shim(example, tuple(self.cfg.image_shape))

    def load_cam_info(self, num_all_imgs: int):
        all_intrinsics = []
        all_extrinsics = []
        all_near_fars = []

        for vid in range(num_all_imgs):
            proj_mat_filename = self.cfg.roots[0] / f'Cameras/train/{vid:08d}_cam.txt'
            intrinsic, extrinsic, near_far = self.read_cam_file(proj_mat_filename)
            intrinsic[:2] *= 4  # * the provided intrinsics is 4x downsampled, now keep the same scale with image
            all_intrinsics.append(intrinsic)
            all_extrinsics.append(extrinsic)
            all_near_fars.append(near_far)
        
        all_extrinsics = torch.from_numpy(np.stack(all_extrinsics))
        all_intrinsics = torch.from_numpy(np.stack(all_intrinsics))
        all_near_fars = torch.from_numpy(np.asarray(all_near_fars)).type(torch.float32)
        return all_extrinsics, all_intrinsics, all_near_fars
    
    def read_cam_file(cls, filename):
        """
        Load camera file e.g., 00000000_cam.txt
        """
        with open(filename) as f:
            lines = [line.rstrip() for line in f.readlines()]
        
        # extrinsics: line [1,5), 4x4 matrix
        extrinsics = np.fromstring(' '.join(lines[1:5]), dtype=np.float32, sep=' ')
        extrinsics = extrinsics.reshape((4, 4))
        # intrinsics: line [7-10), 3x3 matrix
        intrinsics = np.fromstring(' '.join(lines[7:10]), dtype=np.float32, sep=' ')
        intrinsics = intrinsics.reshape((3, 3))
        # depth_min & depth_interval: line 11
        depth_min = float(lines[11].split()[0])
        depth_max = depth_min + float(lines[11].split()[1]) * 192
        
        depth_interval = float(lines[11].split()[1])
        intrinsics_ = np.float32(np.diag([1, 1, 1, 1]))
        intrinsics_[:3, :3] = intrinsics

        return intrinsics_, extrinsics, [depth_min, depth_max]

    @classmethod
    def convert_images(cls, image_paths: list[Path]) -> Float[Tensor, "batch 3 height width"]:
        torch_images = []
        for image_path in image_paths:
            image = Image.open(image_path)
            torch_images.append(cls.to_tensor(image))
        return torch.stack(torch_images)
    
    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    def __len__(self) -> int:
        return len(self.metas)

    def build_metas(self):
        metas = []
        ref_src_pairs = {}
        light_idxs = [3] if 'train' not in self.stage else range(7)

        with open(self.pair_filepath) as f:
            num_viewpoint = int(f.readline())
            # viewpoints (49)
            for _ in range(num_viewpoint):
                ref_view = int(f.readline().rstrip())
                src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]

                ref_src_pairs[ref_view] = src_views

        for light_idx in light_idxs:
            for scan in self.scans:
                with open(self.pair_filepath) as f:
                    num_viewpoint = int(f.readline())
                    # viewpoints (49)
                    for _ in range(num_viewpoint):
                        ref_view = int(f.readline().rstrip())
                        src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]

                        # # ! only for validation
                        # if len(self.test_ref_views) > 0 and ref_view not in self.test_ref_views:
                        #     continue

                        metas += [(scan, light_idx, ref_view, src_views)]

        return metas, ref_src_pairs

