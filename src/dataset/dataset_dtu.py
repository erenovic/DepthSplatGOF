from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Callable

import numpy as np
import cv2
import re
import torch
import torchvision.transforms as tf
from einops import repeat, einsum, rearrange
from jaxtyping import Float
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
from src.dataset.dtu_preprocessing import calculate_scale_matrix, read_pfm, load_K_Rt_from_P
from src.geometry.projection import homogenize_points, sample_image_grid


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
        self.extrinsics, self.intrinsics, self.near_fars = self.load_cam_info(self.num_all_imgs)
        # self.extrinsics = torch.inverse(self.extrinsics)
        
        self.build_remap([x for x in range(self.num_all_imgs)])
        
        # if self.cfg.overfit_to_scene is not None:
        #     chunk_path = self.index[self.cfg.overfit_to_scene]
        #     self.chunks = [chunk_path] * len(self.chunks)
        
        if self.stage == "test":
            # testing on DTU_TEST samples (taken view ids from VolRecon, 23, 24, 33)
            updated_metas = []
            light_idx = 3
            for scan_id in self.view_sampler.index.keys():
                updated_metas.append(
                    (scan_id, light_idx, -1, []) # -1 and [] are dummy values
                )
            self.metas = updated_metas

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

            # All this part is for the view sampler ################
            if self.stage not in ("test"):
                shuffled_src_views = self.shuffle(src_views)
                context_indices = shuffled_src_views[:self.view_sampler.num_context_views]
                target_indices = [ref_view]

                tgt_view_candidates = sample_views(self.extrinsics, context_indices)
                additional_tgt_view_ids = [x for x in tgt_view_candidates if x not in context_indices]
                additional_tgt_view_ids = self.shuffle(additional_tgt_view_ids)

                additional_tgt_view_ids = list(
                    set(additional_tgt_view_ids) - set(target_indices + context_indices)
                )

                if len(target_indices) < self.view_sampler.num_target_views:
                    target_indices += additional_tgt_view_ids[
                        :self.view_sampler.num_target_views - len(target_indices)
                    ]
                
                if len(target_indices) < self.view_sampler.num_target_views:
                    missing = self.view_sampler.num_target_views - len(target_indices)
                    target_indices += shuffled_src_views[
                        self.view_sampler.num_context_views : self.view_sampler.num_context_views + missing
                    ]

                all_ids = context_indices + target_indices
                all_ids = (self.remap[all_ids]).tolist()

            else:
                context_indices, target_indices = self.view_sampler.sample(
                    scan,
                    extrinsics=self.extrinsics,
                    intrinsics=self.intrinsics,
                )
                context_indices = context_indices.tolist()
                target_indices = target_indices.tolist()

                all_ids = context_indices + target_indices
            ########################################################

            # Load the images.
            image_paths = [
                self.cfg.roots[0] / 
                f"Rectified/{scan}_train/rect_{view_id + 1:03d}_{light_idx}_r5000.png"
                for view_id in all_ids
            ]
            images = self.convert_images(image_paths)

            H, W = images.shape[-2:]

            extrinsics = self.extrinsics[all_ids]
            intrinsics = self.intrinsics[all_ids]
            near_fars = self.near_fars[all_ids]

            depths = [None] * len(all_ids)

            if self.stage != "test":
                depths = self.load_depths(scan, all_ids)          # * self.SCALING_FACTOR

            # if self.apply_scaling:
            #     extrinsics, intrinsics, near_fars, depths, _ = scale_camera_params(
            #         img_hw=(H, W), extrinsics=extrinsics, intrinsics=intrinsics, 
            #         near_fars=near_fars, depths=depths, factor=1.1
            #     )

            # scale_matrix, scale_factor = calculate_scale_matrix(
            #     img_hw=(H, W), extrinsics=extrinsics, intrinsics=intrinsics,
            #     near_fars=near_fars, factor=1.1
            # )

            # intrinsics, extrinsics, near_fars, depths = self.scale_camera_parameters(
            #     intrinsics=intrinsics, extrinsics=extrinsics, depths=depths,
            #     scale_matrix=scale_matrix, scale_factor=scale_factor
            # )
            # extrinsics = torch.inverse(extrinsics)
            # intrinsics[:, 0] /= W
            # intrinsics[:, 1] /= H

            # xy_ray, _ = sample_image_grid((H, W), device=intrinsics.device)
            # coordinates = rearrange(homogenize_points(xy_ray), "h w d -> (h w) d")
            # directions = einsum(intrinsics.inverse(), coordinates, "v i j, r j -> v r i")
            # directions = rearrange(directions, "v (h w) d -> v h w d", h=H, w=W)
            # directions = directions / torch.linalg.norm(directions, dim=-1, keepdim=True)
            # depths = depths / directions[..., 2] if depths[0] is not None else None

            extrinsics = torch.inverse(extrinsics)
            extrinsics[:, :3, 3] *= self.SCALING_FACTOR         # To adjust the scale of scene
            near_fars *= self.SCALING_FACTOR                    # To adjust the scale of scene
            intrinsics[:, 0] /= W
            intrinsics[:, 1] /= H

            if isinstance(depths, list): 
                depths = None
            else:
                depths = depths * self.SCALING_FACTOR

            # Skip the example if the field of view is too wide.
            if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                continue

            example = {
                "context": {
                    "extrinsics": extrinsics[:len(context_indices)],
                    "intrinsics": intrinsics[:len(context_indices)],
                    "image": images[:len(context_indices)],
                    "depth": depths[:len(context_indices)] if depths is not None else None,
                    "near": near_fars[:len(context_indices), 0],
                    "far": near_fars[:len(context_indices), 1],
                    "index": torch.tensor(context_indices, dtype=torch.int32),
                },
                "target": {
                    "extrinsics": extrinsics[len(context_indices):],
                    "intrinsics": intrinsics[len(context_indices):],
                    "image": images[len(context_indices):],
                    "depth": depths[len(context_indices):] if depths is not None else None,
                    "near": near_fars[len(context_indices):, 0],
                    "far": near_fars[len(context_indices):, 1],
                    "index": torch.tensor(target_indices, dtype=torch.int32),
                },
                "scene": scan,
                # "scale_matrix": scale_matrix,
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
        all_intrinsics = torch.from_numpy(np.stack(all_intrinsics))[:, :3, :3]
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

    def load_depths(self, scan: str, ids: list[int]):
        depths = []
        
        for vid in ids:
            depth_filename = self.cfg.roots[0] / f"Depths/{scan}_train/depth_map_{vid:04d}.pfm"
            depth = self.read_depth(depth_filename)
            depth[np.isnan(depth)] = 0.0
            depth = cv2.resize(depth, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_LINEAR)
            depth = torch.from_numpy(depth)
            depths.append(depth)

            # depth_filename = self.cfg.roots[0] / f"Depths_raw/{scan}/depth_map_{vid:04d}.pfm"
            # depth = self.read_depth(depth_filename)
            # depth = torch.from_numpy(depth)
            # depths.append(depth)
        
        depths = torch.stack(depths)
        
        return depths
    
    @classmethod
    def read_depth(cls, filename):
        depth_h = np.array(read_pfm(filename)[0], dtype=np.float32)  # (1200, 1600)
        # breakpoint()
        # depth_h = cv2.resize(depth_h, None, fx=0.5, fy=0.5,
        #                      interpolation=cv2.INTER_NEAREST)  # (600, 800)
        # depth_h = depth_h[44:556, 80:720]  # (512, 640)
        return depth_h

    # def read_depth(self, filename):
    #     depth_h = np.array(read_pfm(filename)[0], dtype=np.float32)  # (1200, 1600)
    #     depth_h = cv2.resize(depth_h, None, fx=0.5, fy=0.5,
    #                          interpolation=cv2.INTER_NEAREST)  # (600, 800)
    #     depth_h = depth_h[44:556, 80:720]  # (512, 640)
    #     return depth_h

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

    def scale_camera_parameters(
        self, 
        intrinsics: Float[Tensor, "batch 3 3"],
        extrinsics: Float[Tensor, "batch 4 4"],
        depths: Float[Tensor, "batch height width"] | list[None],
        scale_matrix: np.ndarray,
        scale_factor: float
    ):
        new_near_fars = []
        new_c2ws = []
        new_depths_h = []
        for intrinsic, extrinsic, depth in zip(intrinsics, extrinsics, depths):
            P = intrinsic @ (extrinsic @ scale_matrix)[:3]
            P = P[:3, :4]
            
            c2w = load_K_Rt_from_P(None, P.cpu().numpy())[1]
            new_c2ws.append(torch.from_numpy(c2w))

            camera_o = c2w[:3, 3]
            dist = np.sqrt(np.sum(camera_o ** 2))
            near = dist - 1
            far = dist + 1
            new_near_fars.append(torch.tensor([0.95 * near, 1.05 * far], dtype=torch.float32))
            new_depths_h.append(depth * scale_factor if depth is not None else None)

        if depth is not None:
            depths_h = torch.stack(new_depths_h)
        else:
            depths_h = depths

        c2ws, near_fars = torch.stack(new_c2ws), torch.stack(new_near_fars)

        return intrinsics, c2ws, near_fars, depths_h

