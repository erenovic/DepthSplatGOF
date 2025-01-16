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
from .shims.crop_shim import rescale_and_crop
from .types import Stage
from .view_sampler import ViewSampler
from src.logging import cyan
from src.dataset.view_sampler.adaptive_sampling import sample_views
from src.dataset.dtu_preprocessing import calculate_scale_matrix, read_pfm, load_K_Rt_from_P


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
    # SCALING_FACTOR: float = (1 / 200.)  # To adjust the scale of scene
    # test_dir = Path("./datasets/DTU_TEST/set0")

    def __init__(
        self,
        cfg: DatasetDTUCfg,
        stage: Stage,
        view_sampler: ViewSampler,
        set_id: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler

        self.num_context_views = cfg.view_sampler.num_context_views

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        data_stage = self.data_stage

        if cfg.overfit_to_scene: # Overfit to single scene
            data_stage = "train"
            chosen_scene = cfg.overfit_to_scene

        print(cyan("Loading all scenes together"))
        self.pair_filepath = cfg.roots[0] / "dtu_pairs.txt"
        with open(cfg.roots[0] / (data_stage + ".txt")) as f:
            self.scans = [line.rstrip() for line in f.readlines()]

        self.num_all_imgs = 49
        self.metas, self.ref_src_pairs = self.build_metas()

        self.all_extrinsics, _, _ = self.load_cam_info_from_txt(list(range(self.num_all_imgs)))

        self.build_remap([x for x in range(self.num_all_imgs)])

        if self.stage == "test":
            # testing on a subset for fast speed
            new_metas = []
            for scene, index_entry in self.view_sampler.index.items():
                new_metas.append(
                    (
                        scene,
                        0,
                        index_entry.context,
                        index_entry.target,
                    )
                )
            self.metas = new_metas

        if cfg.overfit_to_scene: # Overfit to single scene
            # self.metas, _ = self.build_metas()
            chosen_scene_metas = []
            for meta in self.metas:
                if chosen_scene == meta[0].split("_")[0]:
                    chosen_scene_metas.append(meta)

            self.metas = chosen_scene_metas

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

            all_ids, context_indices, target_indices = self.sample_view_ids(scan, ref_view, src_views)

            if (scan == "scan96") and (47 in all_ids):
                print("Depth map for scan96_47 has invalid shape, skipping...")
                continue

            # Load raw camera parameters
            unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_txt(
                all_ids
            ) # w2c, K, near_far

            # Use reference view to adjust other camera views
            if self.stage in ["test", "mesh_gof", "mesh_tsdf", "mesh_sdf"]: 
                ref_view = 23
            
            ref_view_idx = all_ids.index(ref_view)
            w2c_ref_view = unscaled_extrinsics[ref_view_idx]
            w2c_inv_ref_view = torch.inverse(w2c_ref_view)
            # w2c_inv_ref_view = torch.eye(4)
            unscaled_extrinsics = einsum(unscaled_extrinsics, w2c_inv_ref_view, "v i j, j k -> v i k")                
        
            # Load the images.
            if self.stage not in ["test", "mesh_gof", "mesh_tsdf", "mesh_sdf"]:
                images = self.load_mvs_training_images(scan, light_idx, all_ids)
                depths = self.load_depths(scan, all_ids) # * self.SCALING_FACTOR
            else:
                scan_wo_test_num = "_".join(scan.split("_")[:-1])
                images = self.load_mvs_training_images(scan_wo_test_num, light_idx, all_ids)
                depths = self.load_depths(scan_wo_test_num, all_ids)

            # Scale and crop the images into desired shape, modify intrinsics
            images, intrinsics, depths, _ = rescale_and_crop(
                images, 
                unscaled_intrinsics, 
                tuple(self.cfg.image_shape),
                depths=depths,
                masks=None
            )
            H, W = images.shape[-2:]

            # Calculate scaling matrix and factor to scale into unit box
            scale_matrix, scale_factor = calculate_scale_matrix(
                img_hw=(H, W), extrinsics=unscaled_extrinsics, intrinsics=intrinsics,
                near_fars=near_fars, factor=1.1
            )
            # Apply scaling to extrinsics, near_fars and depths
            unnormalized_intrinsics, extrinsics, near_fars, depths = self.scale_camera_parameters(
                intrinsics=intrinsics, extrinsics=unscaled_extrinsics, depths=depths,
                scale_matrix=scale_matrix, scale_factor=scale_factor
            ) # This is c2w
            unscaled_extrinsics = torch.inverse(unscaled_extrinsics) # This is c2w

            # Normalize the intrinsics
            intrinsics = unnormalized_intrinsics.clone()
            intrinsics[:, 0] /= W
            intrinsics[:, 1] /= H

            # Adjust depth according to normalized z direction
            if depths is not None:
                # xy_ray, _ = sample_image_grid((H, W), device=intrinsics.device)
                # coordinates = rearrange(homogenize_points(xy_ray), "h w d -> (h w) d")
                # directions = einsum(intrinsics.inverse(), coordinates, "v i j, r j -> v r i")
                # directions = rearrange(directions, "v (h w) d -> v h w d", h=H, w=W)
                # directions = directions / torch.linalg.norm(directions, dim=-1, keepdim=True)
                # depths = depths / directions[..., 2]
                pass
            else:
                # Dummy depth of 0's
                depths = torch.zeros_like(images[:, 0])

            # Skip the example if the field of view is too wide.
            if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
                continue

            example = {
                "context": {
                    "extrinsics": extrinsics[:len(context_indices)],
                    "intrinsics": intrinsics[:len(context_indices)],
                    "image": images[:len(context_indices)],
                    "depth": depths[:len(context_indices)],
                    "near": near_fars[:len(context_indices), 0],
                    "far": near_fars[:len(context_indices), 1],
                    "index": torch.tensor(context_indices, dtype=torch.int32),
                },
                "target": {
                    "extrinsics": extrinsics[len(context_indices):],
                    "intrinsics": intrinsics[len(context_indices):],
                    "image": images[len(context_indices):],
                    "depth": depths[len(context_indices):],
                    "near": near_fars[len(context_indices):, 0],
                    "far": near_fars[len(context_indices):, 1],
                    "index": torch.tensor(target_indices, dtype=torch.int32),
                },
                "dataset": "dtu",
                "scene": scan,
                "scale_matrix": scale_matrix,
                "trans_matrix": w2c_inv_ref_view,
                "extrinsic_render_view": unscaled_extrinsics[:len(context_indices)],
                "intrinsic_render_view": unnormalized_intrinsics[:len(context_indices)],
            }

            if self.stage == "train" and self.cfg.augment:
                example = apply_augmentation_shim(example)
            # yield apply_crop_shim(example, tuple(self.cfg.image_shape))
            yield example

    def load_cam_info_from_txt(self, view_ids: list[int]):
        all_intrinsics = []
        all_extrinsics = []
        all_near_fars = []

        for vid in view_ids:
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
    
    def load_mvs_training_images(self, scan, light_idx, all_ids):
        image_paths = [
            self.cfg.roots[0] / 
            f"Rectified/{scan}_train/rect_{view_id + 1:03d}_{light_idx}_r5000.png"
            for view_id in all_ids
        ]
        images = self.convert_images(image_paths)
        return images
    
    @classmethod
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
            depth_filename = self.cfg.roots[0] / f"Depths_raw/{scan}/depth_map_{vid:04d}.pfm"
            depth = self.read_depth(depth_filename)
            depth = torch.from_numpy(depth)
            depths.append(depth)

        depths = torch.stack(depths)
        
        return depths
    
    @classmethod
    def read_depth(cls, filename):
        depth_h = np.array(read_pfm(filename)[0], dtype=np.float32)  # (1200, 1600)
        depth_h = cv2.resize(depth_h, None, fx=0.5, fy=0.5,
                             interpolation=cv2.INTER_NEAREST)  # (600, 800)
        depth_h = depth_h[44:556, 80:720]  # (512, 640)
        return depth_h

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
        depths: Float[Tensor, "batch height width"] | None,
        scale_matrix: np.ndarray,
        scale_factor: float
    ):
        if depths is None: depths = [None] * len(intrinsics)
        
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

        if depths[0] is not None:
            depths_h = torch.stack(new_depths_h)
        else:
            depths_h = None

        c2ws, near_fars = torch.stack(new_c2ws), torch.stack(new_near_fars)

        return intrinsics, c2ws, near_fars, depths_h

    def sample_view_ids(self, scan, ref_view, src_views):

        # All this part is for the view sampler ################
        if self.stage not in ("test"):
            shuffled_src_views = self.shuffle(src_views)
            context_indices = shuffled_src_views[:self.num_context_views]
            target_indices = [ref_view]

            # Find views that have close camera parameters to the context_indices
            tgt_view_candidates = sample_views(self.all_extrinsics, context_indices)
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
                    self.num_context_views : self.num_context_views + missing
                ]

            all_ids = context_indices + target_indices
            all_ids = (self.remap[all_ids]).tolist()

        else:
            context_indices, target_indices = self.view_sampler.sample(
                scan,
                extrinsics=None,
                intrinsics=None,
            )
            context_indices = context_indices.tolist()
            target_indices = target_indices.tolist()

            all_ids = context_indices + target_indices
        ########################################################

        return all_ids, context_indices, target_indices

    # def iterate_cameras(self):

    #     # When testing, the data loaders alternate chunks.
    #     worker_info = torch.utils.data.get_worker_info()
    #     if self.stage == "test" and worker_info is not None:
    #         self.chunks = [
    #             chunk
    #             for chunk_index, chunk in enumerate(self.chunks)
    #             if chunk_index % worker_info.num_workers == worker_info.id
    #         ]

    #     scene_ids = list(self.view_sampler.index.keys())
    #     scene_paths = [scene_path for scene_path in self.test_dir.iterdir() if scene_path.is_dir()]

    #     for scene_id_w_test_num in scene_ids:
    #         scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
    #         test_num = scene_id_w_test_num.split("_")[-1]
            
    #         for scene_path in scene_paths:
    #             if scene_path.name in scene_id:
    #                 break

    #         context_indices, target_indices = self.view_sampler.sample(
    #             scene_id_w_test_num,
    #             extrinsics=None,
    #             intrinsics=None,
    #         )
    #         context_indices = context_indices.tolist()
    #         target_indices = target_indices.tolist()
    #         task_indices = [0, 1, 2]

    #         unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_npy(
    #             scene_path, context_indices
    #         ) # c2w, K, near_far

    #         image_paths = sorted((scene_path / "image").glob("*.png"))
    #         images = self.convert_images(image_paths)

    #         depths = None

    #         # Scale and crop the images into desired shape, modify intrinsics
    #         images, intrinsics, depths, _ = rescale_and_crop(
    #             images, 
    #             unscaled_intrinsics, 
    #             tuple(self.cfg.image_shape),
    #             depths=depths,
    #             masks=None
    #         )
    #         H, W = images.shape[-2:]

    #         w2c = torch.inverse(unscaled_extrinsics)
    #         scale_matrix, scale_factor = calculate_scale_matrix(
    #             img_hw=(H, W), extrinsics=w2c, intrinsics=intrinsics,
    #             near_fars=near_fars, factor=1.1
    #         )

    #         unnormalized_intrinsics, extrinsics, near_fars, depths = self.scale_camera_parameters(
    #             intrinsics=intrinsics, extrinsics=w2c, depths=depths,
    #             scale_matrix=scale_matrix, scale_factor=scale_factor
    #         )
            
    #         # Normalize the intrinsics
    #         intrinsics = unnormalized_intrinsics.clone()
    #         intrinsics[:, 0] /= W
    #         intrinsics[:, 1] /= H

    #         print(cyan(f"Context indices: {context_indices}"))
    #         print(cyan(f"Target indices: {target_indices}"))
    #         print(cyan(f"Task indices: {task_indices}"))

    #         example = {
    #             "context": {
    #                 "extrinsics": extrinsics[:len(context_indices)].unsqueeze(0),
    #                 "intrinsics": intrinsics[:len(context_indices)].unsqueeze(0),
    #                 "image": images[:len(context_indices)].unsqueeze(0),
    #                 "depth": depths[:len(context_indices)].unsqueeze(0) if depths is not None else None,
    #                 "near": near_fars[:len(context_indices), 0].unsqueeze(0),
    #                 "far": near_fars[:len(context_indices), 1].unsqueeze(0),
    #                 "index": torch.tensor(context_indices, dtype=torch.int32).unsqueeze(0),
    #             },
    #             "target": {
    #                 "extrinsics": extrinsics[len(context_indices):].unsqueeze(0),
    #                 "intrinsics": intrinsics[len(context_indices):].unsqueeze(0),
    #                 "image": images[len(context_indices):].unsqueeze(0),
    #                 "depth": depths[len(context_indices):].unsqueeze(0) if depths is not None else None,
    #                 "near": near_fars[len(context_indices):, 0].unsqueeze(0),
    #                 "far": near_fars[len(context_indices):, 1].unsqueeze(0),
    #                 "index": torch.tensor(target_indices, dtype=torch.int32).unsqueeze(0),
    #             },
    #             "scene": scene_id,
    #             "test_num": test_num,
    #             "extrinsic_render_view": unscaled_extrinsics[:len(context_indices)],
    #             "intrinsic_render_view": unnormalized_intrinsics[:len(context_indices)],
    #         }

    #         yield example

    # def load_cam_info_from_npy(
    #     self,
    #     scene_dir: Path, 
    #     view_ids: list[int]
    # ) -> tuple[Float[Tensor, "batch 4 4"], Float[Tensor, "batch 3 3"], Float[Tensor, "batch 2"]]:
    #     cam_file = scene_dir / "cameras.npz"

    #     # Load the cameras.
    #     camera_dict = np.load(cam_file, allow_pickle=True)
    #     world_mats_np = [
    #         camera_dict['world_mat_%d' % idx].astype(np.float32) 
    #         for idx in view_ids
    #     ]

    #     intrinsics = []
    #     poses = []
    #     near_fars = []

    #     for idx in view_ids:
    #         P = world_mats_np[idx]
    #         P = P[:3, :4]
    #         intr, c2w = load_K_Rt_from_P(None, P)

    #         intrinsics.append(torch.from_numpy(intr[:3, :3]))
    #         poses.append(torch.from_numpy(c2w))

    #         camera_o = c2w[:3, 3]
    #         dist = np.sqrt(np.sum(camera_o ** 2))
    #         near = dist - 1
    #         far = dist + 1
    #         near_fars.append([0.95 * near, 1.05 * far])

    #     intrinsics = torch.stack(intrinsics)
    #     poses = torch.stack(poses)
    #     near_fars = torch.tensor(near_fars)

    #     return (
    #         poses.type(torch.float32), 
    #         intrinsics.type(torch.float32),
    #         near_fars.type(torch.float32)
    #     )
