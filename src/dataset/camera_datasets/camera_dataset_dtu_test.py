from dataclasses import dataclass
from typing import Literal, Optional
from pathlib import Path
import torch
from jaxtyping import Float
from torch import Tensor
from PIL import Image
import json
import numpy as np
import cv2 as cv
import itertools
from einops import rearrange, einsum

from ..dataset import DatasetCfgCommon
from ..types import Stage
from ..view_sampler import ViewSampler
from src.logging import cyan
from .camera_dataset import CameraDataset
from ..dtu_preprocessing import load_K_Rt_from_P, scale_camera_params
from ..shims.crop_shim import rescale_and_crop
from .camera import Camera, get_intermediate_cameras
from src.dataset.dtu_preprocessing import calculate_scale_matrix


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
        view_sampler: ViewSampler,
        set_id: str | None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler

        if set_id is not None:
            self.root = Path(f"./datasets/DTU_TEST/{set_id}")
        else:
            raise ValueError("set_id must be provided for DTU_TEST dataset")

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

            context_indices, target_indices = self.view_sampler.sample(
                scene_id_w_test_num,
                extrinsics=None,
                intrinsics=None,
            )
            context_indices = context_indices.tolist()
            target_indices = target_indices.tolist()

            print(cyan(f"Context indices: {context_indices}"))
            print(cyan(f"Target indices: {target_indices}"))

            unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_npy(
                scene_path, context_indices
            ) # c2w, K, near_far
            ref_c2w = unscaled_extrinsics[0]
            ref_w2c = torch.linalg.inv(ref_c2w)

            image_paths = sorted((scene_path / "image").glob("*.png"))
            images = self.convert_images(image_paths).to("cuda")

            gt_H, gt_W = images.shape[-2:]

            # Scale and crop the images into desired shape, modify intrinsics
            images, intrinsics, _, _ = rescale_and_crop(
                images, 
                unscaled_intrinsics, 
                tuple(self.cfg.image_shape),
                depths=None,
                masks=None
            )
            H, W = images.shape[-2:]

            w2c_unscaled = torch.inverse(unscaled_extrinsics)
            w2c_unscaled = einsum(w2c_unscaled, ref_c2w, "v i j, j k -> v i k")                

            near_fars = torch.stack(
                [torch.tensor([425., 900.0]) for _ in range(len(unscaled_extrinsics))]
            ).to(w2c_unscaled.device)

            scale_matrix, scale_factor = calculate_scale_matrix(
                img_hw=(H, W), extrinsics=w2c_unscaled, intrinsics=intrinsics,
                near_fars=near_fars, factor=1.1
            )
            scale_matrix = torch.from_numpy(scale_matrix)

            unnormalized_intrinsics, extrinsics, near_fars, _ = self.scale_camera_parameters(
                intrinsics=intrinsics, extrinsics=w2c_unscaled, depths=None,
                scale_matrix=scale_matrix, scale_factor=scale_factor
            ) # c2w
            
            # Normalize the intrinsics
            intrinsics = unnormalized_intrinsics.clone()
            intrinsics[:, 0] /= W
            intrinsics[:, 1] /= H

            all_indices = list(set(context_indices + target_indices))

            ctxt_cameras = []
            tgt_cameras = []

            for order, camera_index in enumerate(all_indices):
                cam = Camera(
                    colmap_id=f"{camera_index:04d}",
                    image_name=f"{scene_id}_{camera_index:04d}",
                    uid=camera_index,
                    near=near_fars[order, 0:1], far=near_fars[order, 1:2],
                    data_device=images.device,
                    image=images[order],
                    raw_image_shape=(gt_H, gt_W),
                    extrinsics=extrinsics[order],
                    intrinsics=intrinsics[order],
                    extrinsics_render_view=unscaled_extrinsics[order],
                    intrinsics_render_view=unnormalized_intrinsics[order],
                    scale_matrix=scale_matrix,
                    trans_matrix=ref_c2w,
                    gt_alpha_mask=None,
                ).to(images.device)

                if camera_index in context_indices:
                    ctxt_cameras.append(cam)
                if camera_index in target_indices:
                    tgt_cameras.append(cam)
            
            task_cameras = []
            for cam_a, cam_b in itertools.combinations(ctxt_cameras, 2):
                intermediate_cams = get_intermediate_cameras(
                    cam_a, cam_b, num_frames=10, smooth=False
                )
                task_cameras.extend(intermediate_cams)

            print(cyan(f"Number of task cameras: {len(task_cameras)}"))

            yield (ctxt_cameras, tgt_cameras, task_cameras, test_num)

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
    def rescale_vertices(cls, vertices, scale_matrix: Float[Tensor, "4 4"]):
        """
        The conversion of data from MVS dataset scales the extrinsics matrix with scale_matrix.
        Now we revert this scaling effect on vertices.
        """
        vertices = torch.tensor(vertices, dtype=torch.float32).to(scale_matrix.device)
        vertices = vertices * scale_matrix[0, 0] + scale_matrix[:3, 3][None]
        return vertices.cpu().numpy()
    
    @classmethod
    def scale_vertices(cls, vertices, scale_matrix: Float[Tensor, "4 4"]):
        """
        The conversion of data from MVS dataset scales the extrinsics matrix with scale_matrix.
        Now we apply this scaling effect on vertices.
        """
        vertices = torch.tensor(vertices, dtype=torch.float32).to(scale_matrix.device)
        vertices = (vertices - scale_matrix[:3, 3][None]) / scale_matrix[0, 0]
        return vertices.cpu().numpy()
    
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

            unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_npy(
                scene_path, ctxt_cam_indices
            ) # c2w, K, near_far

            image_paths = sorted((scene_path / "image").glob("*.png"))
            images = self.convert_images(image_paths).to("cuda")

            gt_H, gt_W = images.shape[-2:]

            # Scale and crop the images into desired shape, modify intrinsics
            images, intrinsics, _, _ = rescale_and_crop(
                images, 
                unscaled_intrinsics, 
                tuple(self.cfg.image_shape),
                depths=None,
                masks=None
            )
            H, W = images.shape[-2:]

            w2c = torch.inverse(unscaled_extrinsics)
            scale_matrix, scale_factor = calculate_scale_matrix(
                img_hw=(H, W), extrinsics=w2c, intrinsics=intrinsics,
                near_fars=near_fars, factor=1.1
            )
            scale_matrix = torch.from_numpy(scale_matrix)

            unnormalized_intrinsics, extrinsics, near_fars, _ = self.scale_camera_parameters(
                intrinsics=intrinsics, extrinsics=w2c, depths=None,
                scale_matrix=scale_matrix, scale_factor=scale_factor
            )
            
            # Normalize the intrinsics
            intrinsics = unnormalized_intrinsics.clone()
            intrinsics[:, 0] /= W
            intrinsics[:, 1] /= H

            ctxt_cameras = []

            for order, camera_index in enumerate(ctxt_cam_indices):
                cam = Camera(
                    colmap_id=f"{camera_index:04d}",
                    image_name=f"{scene_id}_{camera_index:04d}",
                    uid=camera_index,
                    near=near_fars[order, 0:1], far=near_fars[order, 1:2],
                    data_device=images.device,
                    image=images[order],
                    raw_image_shape=(gt_H, gt_W),
                    extrinsics=extrinsics[order],
                    intrinsics=intrinsics[order],
                    extrinsics_render_view=unscaled_extrinsics[order],
                    intrinsics_render_view=unnormalized_intrinsics[order],
                    scale_matrix=scale_matrix,
                    gt_alpha_mask=None,
                ).to(images.device)

                if camera_index in ctxt_cam_indices:
                    ctxt_cameras.append(cam)
                
            task_cameras = []
            for cam_a, cam_b in itertools.combinations(ctxt_cameras, 2):
                intermediate_cams = get_intermediate_cameras(
                    cam_a, cam_b, num_frames=10, smooth=False
                )
                task_cameras.extend(intermediate_cams)

            return ctxt_cameras, ctxt_cameras, task_cameras, test_num

    def load_cam_info_from_npy(
        self,
        scene_dir: Path, 
        view_ids: list[int]
    ) -> tuple[Float[Tensor, "batch 4 4"], Float[Tensor, "batch 3 3"], Float[Tensor, "batch 2"]]:
        cam_file = scene_dir / "cameras.npz"

        # Load the cameras.
        camera_dict = np.load(cam_file, allow_pickle=True)
        world_mats_np = [
            camera_dict['world_mat_%d' % idx].astype(np.float32) 
            for idx in view_ids
        ]

        intrinsics = []
        poses = []
        near_fars = []

        for idx in view_ids:
            P = world_mats_np[idx]
            P = P[:3, :4]
            intr, c2w = load_K_Rt_from_P(None, P)

            intrinsics.append(torch.from_numpy(intr[:3, :3]))
            poses.append(torch.from_numpy(c2w))

            camera_o = c2w[:3, 3]
            dist = np.sqrt(np.sum(camera_o ** 2))
            near = dist - 1
            far = dist + 1
            near_fars.append([0.95 * near, 1.05 * far])

        intrinsics = torch.stack(intrinsics)
        poses = torch.stack(poses)
        near_fars = torch.tensor(near_fars)

        return (
            poses.type(torch.float32), 
            intrinsics.type(torch.float32),
            near_fars.type(torch.float32)
        )
    
    def scale_camera_parameters(
        self, 
        intrinsics: Float[Tensor, "batch 3 3"],
        extrinsics: Float[Tensor, "batch 4 4"],
        depths: Float[Tensor, "batch height width"] | None,
        scale_matrix: Float[Tensor, "4 4"],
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
    

# ############################################################################################

# from dataclasses import dataclass
# from typing import Literal, Optional
# from pathlib import Path
# import torch
# from jaxtyping import Float
# from torch import Tensor
# from PIL import Image
# import json
# import numpy as np
# import cv2 as cv
# import itertools
# from einops import rearrange, einsum

# from ..dataset import DatasetCfgCommon
# from ..types import Stage
# from ..view_sampler import ViewSampler
# from src.logging import cyan
# from .camera_dataset import CameraDataset
# from ..dtu_preprocessing import load_K_Rt_from_P, scale_camera_params
# from ..shims.crop_shim import rescale_and_crop
# from .camera import Camera, get_intermediate_cameras
# from src.dataset.dtu_preprocessing import calculate_scale_matrix
# from src.dataset.dataset_dtu import DatasetDTU


# @dataclass
# class CameraDatasetDTUTestCfg(DatasetCfgCommon):
#     name: Literal["camera_dtu"]
#     roots: list[Path]
#     baseline_epsilon: float
#     max_fov: float
#     make_baseline_1: bool
#     augment: bool
#     test_len: int
#     test_chunk_interval: int
#     # test_times_per_scene: int
#     scene_ids: list[str]
#     skip_bad_shape: bool = True
#     near: float = -1.0
#     far: float = -1.0
#     baseline_scale_bounds: bool = True
#     shuffle_val: bool = True
#     train_times_per_scene: int = 1
#     highres: bool = False
#     use_index_to_load_chunk: Optional[bool] = False
#     is_finetuning: bool = False


# class CameraDatasetDTUTest(CameraDataset):
#     cfg: CameraDatasetDTUTestCfg

#     chunks: list[Path]
#     near: float = 0.1
#     far: float = 1000.0

#     def __init__(
#         self,
#         cfg: CameraDatasetDTUTestCfg,
#         stage: Stage,
#         view_sampler: ViewSampler,
#         set_id: str | None,
#     ) -> None:
#         super().__init__()
#         self.cfg = cfg
#         self.stage = stage
#         self.view_sampler = view_sampler

#         if set_id is not None:
#             self.root = Path(f"./datasets/mvs_training/dtu")
#             self.set_id = set_id
#             self.ref_view_id = 23
#             self.light_id = 3
#         else:
#             raise ValueError("set_id must be provided for DTU_TEST dataset")

#         assert stage == "test", "Currently only testing is supported for mesh datasets"

#         print(cyan(f"Dataset is prepared for Finetuning: {self.cfg.is_finetuning}"))

#         if cfg.near != -1:
#             self.near = cfg.near
#         if cfg.far != -1:
#             self.far = cfg.far

#         # Collect chunks.
#         self.scenes = [scene_path for scene_path in self.root.iterdir() if scene_path.is_dir()]

#         if len(cfg.scene_ids) == 0:
#             self.scene_ids = list(self.view_sampler.index.keys())
#         else:
#             self.scene_ids = cfg.scene_ids

#         self.num_all_imgs = 49
#         self.all_extrinsics, _, _ = self.load_cam_info_from_txt(list(range(self.num_all_imgs)))
#         self.build_remap([x for x in range(self.num_all_imgs)])

#     def build_remap(self, allview_ids: list[int]):
#         self.remap = np.zeros(np.max(allview_ids) + 1).astype('int')
#         for i, item in enumerate(allview_ids):
#             self.remap[item] = i

#     def __iter__(self):

#         # When testing, the data loaders alternate chunks.
#         worker_info = torch.utils.data.get_worker_info()
#         if self.stage == "test" and worker_info is not None:
#             self.chunks = [
#                 chunk
#                 for chunk_index, chunk in enumerate(self.chunks)
#                 if chunk_index % worker_info.num_workers == worker_info.id
#             ]

#         for scene_id_w_test_num in self.scene_ids:
#             scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
#             test_num = scene_id_w_test_num.split("_")[-1]
            
#             for scene_path in self.scenes:
#                 if scene_path.name in scene_id:
#                     break

#             context_indices, target_indices = self.view_sampler.sample(
#                 scene_id_w_test_num,
#                 extrinsics=None,
#                 intrinsics=None,
#             )
#             context_indices = context_indices.tolist()
#             target_indices = target_indices.tolist()

#             print(cyan(f"Context indices: {context_indices}"))
#             print(cyan(f"Target indices: {target_indices}"))

#             unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_txt(
#                 context_indices
#             ) # c2w, K, near_far

#             # Transform from world system to reference view system
#             ref_view = self.ref_view_id
#             ref_view_idx = context_indices.index(ref_view)
#             w2c_ref_view = unscaled_extrinsics[ref_view_idx]
#             w2c_inv_ref_view = torch.inverse(w2c_ref_view)
#             # w2c_inv_ref_view = torch.eye(4)
#             unscaled_extrinsics = einsum(unscaled_extrinsics, w2c_inv_ref_view, "v i j, j k -> v i k")                

#             images = self.load_mvs_training_images(scene_id, self.light_id, context_indices)

#             gt_H, gt_W = images.shape[-2:]

#             # Scale and crop the images into desired shape, modify intrinsics
#             images, intrinsics, _, _ = rescale_and_crop(
#                 images, 
#                 unscaled_intrinsics, 
#                 tuple(self.cfg.image_shape),
#                 depths=None,
#                 masks=None
#             )
#             H, W = images.shape[-2:]

#             scale_matrix, scale_factor = calculate_scale_matrix(
#                 img_hw=(H, W), extrinsics=unscaled_extrinsics, intrinsics=intrinsics,
#                 near_fars=near_fars, factor=1.1
#             )
#             scale_matrix = torch.from_numpy(scale_matrix)

#             unnormalized_intrinsics, extrinsics, near_fars, _ = self.scale_camera_parameters(
#                 intrinsics=intrinsics, extrinsics=unscaled_extrinsics, depths=None,
#                 scale_matrix=scale_matrix, scale_factor=scale_factor
#             ) # c2w
#             unscaled_extrinsics = torch.inverse(unscaled_extrinsics) # This is c2w

#             # Normalize the intrinsics
#             intrinsics = unnormalized_intrinsics.clone()
#             intrinsics[:, 0] /= W
#             intrinsics[:, 1] /= H

#             all_indices = list(set(context_indices + target_indices))

#             ctxt_cameras = []
#             tgt_cameras = []

#             images = images.to("cuda")
            
#             for order, camera_index in enumerate(all_indices):
#                 cam = Camera(
#                     colmap_id=f"{camera_index:04d}",
#                     image_name=f"{scene_id}_{camera_index:04d}",
#                     uid=camera_index,
#                     near=near_fars[order, 0:1], far=near_fars[order, 1:2],
#                     data_device=images.device,
#                     image=images[order],
#                     raw_image_shape=(gt_H, gt_W),
#                     extrinsics=extrinsics[order],
#                     intrinsics=intrinsics[order],
#                     extrinsics_render_view=unscaled_extrinsics[order],
#                     intrinsics_render_view=unnormalized_intrinsics[order],
#                     scale_matrix=scale_matrix,
#                     trans_matrix=w2c_inv_ref_view,
#                     gt_alpha_mask=None,
#                 ).to(images.device)

#                 if camera_index in context_indices:
#                     ctxt_cameras.append(cam)
#                 if camera_index in target_indices:
#                     tgt_cameras.append(cam)
            
#             task_cameras = []
#             for cam_a, cam_b in itertools.combinations(ctxt_cameras, 2):
#                 intermediate_cams = get_intermediate_cameras(
#                     cam_a, cam_b, num_frames=10, smooth=False
#                 )
#                 task_cameras.extend(intermediate_cams)

#             print(cyan(f"Number of task cameras: {len(task_cameras)}"))

#             yield (ctxt_cameras, tgt_cameras, task_cameras, test_num)

#     def load_mvs_training_images(self, scan, light_idx, all_ids):
#         image_paths = [
#             self.root / 
#             f"Rectified/{scan}_train/rect_{view_id + 1:03d}_{light_idx}_r5000.png"
#             for view_id in all_ids
#         ]
#         images = self.convert_images(image_paths)
#         return images

#     @classmethod
#     def convert_poses(
#         cls, 
#         scene_dir: Path, 
#         img_shape: tuple[int, int, int, int]
#     ) -> tuple[Float[Tensor, "batch 4 4"], Float[Tensor, "batch 3 3"]]:
#         num_imgs, c, h, w = img_shape
#         cam_file = scene_dir / "cameras.npz"

#         # Load the cameras.
#         camera_dict = np.load(cam_file, allow_pickle=True)
#         world_mats_np = [
#             camera_dict['world_mat_%d' % idx].astype(np.float32) 
#             for idx in range(num_imgs)
#         ]

#         intrinsics = []
#         poses = []

#         for idx in range(num_imgs):
#             P = world_mats_np[idx]
#             P = P[:3, :4]
#             intr, c2w = load_K_Rt_from_P(None, P)

#             intr[:1] /= w
#             intr[1:2] /= h

#             c2w[:3, 3] /= 200.0

#             intrinsics.append(torch.from_numpy(intr[:3, :3]))
#             poses.append(torch.from_numpy(c2w))

#         intrinsics = torch.stack(intrinsics)
#         poses = torch.stack(poses)

#         return (
#             poses.type(torch.float32), 
#             intrinsics.type(torch.float32)
#         )

#     @classmethod
#     def convert_images(cls, image_paths: list[Path]) -> Float[Tensor, "batch 3 height width"]:
#         images = [Image.open(image_path) for image_path in image_paths]
#         tensor_images = torch.stack([cls.to_tensor(image) for image in images])
#         return tensor_images

#     @property
#     def data_stage(self) -> Stage:
#         if self.cfg.overfit_to_scene is not None:
#             return "test"
#         if self.stage == "val":
#             return "test"
#         return self.stage

#     @property
#     def index(self):
#         merged_index = {}
#         data_stages = [self.data_stage]

#         for data_stage in data_stages:
#             for i, root in enumerate(self.cfg.roots):
#                 # Load the root's index.
#                 with (root / data_stage / "index.json").open("r") as f:
#                     index = json.load(f)
#                 index = {k: Path(root / data_stage / v) for k, v in index.items()}

#                 # The constituent datasets should have unique keys.
#                 assert not (set(merged_index.keys()) & set(index.keys()))

#                 # Merge the root's index into the main index.
#                 merged_index = {**merged_index, **index}
#         return merged_index

#     @classmethod
#     def rescale_vertices(cls, vertices, scale_matrix: Float[Tensor, "4 4"]):
#         """
#         The conversion of data from MVS dataset scales the extrinsics matrix with scale_matrix.
#         Now we revert this scaling effect on vertices.
#         """
#         vertices = torch.tensor(vertices, dtype=torch.float32).to(scale_matrix.device)
#         vertices = vertices * scale_matrix[0, 0] + scale_matrix[:3, 3][None]
#         return vertices.cpu().numpy()
    
#     @classmethod
#     def scale_vertices(cls, vertices, scale_matrix: Float[Tensor, "4 4"]):
#         """
#         The conversion of data from MVS dataset scales the extrinsics matrix with scale_matrix.
#         Now we apply this scaling effect on vertices.
#         """
#         vertices = torch.tensor(vertices, dtype=torch.float32).to(scale_matrix.device)
#         vertices = (vertices - scale_matrix[:3, 3][None]) / scale_matrix[0, 0]
#         return vertices.cpu().numpy()
    
#     def get_cameras_from_indices(
#         self, 
#         chosen_scene: str, 
#         test_num: str, 
#         ctxt_cam_indices: list[int],
#         tgt_cam_indices: list[int],
#         mesh_cam_indices: list[int],
#     ):
#         for scene_id_w_test_num in self.scene_ids:
#             scene_id = "_".join(scene_id_w_test_num.split("_")[:-1])
#             test_num = scene_id_w_test_num.split("_")[-1]
            
#             if scene_id != chosen_scene:
#                 continue

#             for scene_path in self.scenes:
#                 if scene_path.name in scene_id:
#                     break

#             unscaled_extrinsics, unscaled_intrinsics, near_fars = self.load_cam_info_from_txt(
#                 scene_path, ctxt_cam_indices
#             ) # c2w, K, near_far

#             image_paths = sorted((scene_path / "image").glob("*.png"))
#             images = self.convert_images(image_paths).to("cuda")

#             gt_H, gt_W = images.shape[-2:]

#             # Scale and crop the images into desired shape, modify intrinsics
#             images, intrinsics, _, _ = rescale_and_crop(
#                 images, 
#                 unscaled_intrinsics, 
#                 tuple(self.cfg.image_shape),
#                 depths=None,
#                 masks=None
#             )
#             H, W = images.shape[-2:]

#             w2c = torch.inverse(unscaled_extrinsics)
#             scale_matrix, scale_factor = calculate_scale_matrix(
#                 img_hw=(H, W), extrinsics=w2c, intrinsics=intrinsics,
#                 near_fars=near_fars, factor=1.1
#             )
#             scale_matrix = torch.from_numpy(scale_matrix)

#             unnormalized_intrinsics, extrinsics, near_fars, _ = self.scale_camera_parameters(
#                 intrinsics=intrinsics, extrinsics=w2c, depths=None,
#                 scale_matrix=scale_matrix, scale_factor=scale_factor
#             )
            
#             # Normalize the intrinsics
#             intrinsics = unnormalized_intrinsics.clone()
#             intrinsics[:, 0] /= W
#             intrinsics[:, 1] /= H

#             ctxt_cameras = []

#             breakpoint()

#             for order, camera_index in enumerate(ctxt_cam_indices):
#                 cam = Camera(
#                     colmap_id=f"{camera_index:04d}",
#                     image_name=f"{scene_id}_{camera_index:04d}",
#                     uid=camera_index,
#                     near=near_fars[order, 0:1], far=near_fars[order, 1:2],
#                     data_device=images.device,
#                     image=images[order],
#                     raw_image_shape=(gt_H, gt_W),
#                     extrinsics=extrinsics[order],
#                     intrinsics=intrinsics[order],
#                     extrinsics_render_view=unscaled_extrinsics[order],
#                     intrinsics_render_view=unnormalized_intrinsics[order],
#                     scale_matrix=scale_matrix,
#                     gt_alpha_mask=None,
#                 ).to(images.device)

#                 if camera_index in ctxt_cam_indices:
#                     ctxt_cameras.append(cam)
                
#             task_cameras = []
#             for cam_a, cam_b in itertools.combinations(ctxt_cameras, 2):
#                 intermediate_cams = get_intermediate_cameras(
#                     cam_a, cam_b, num_frames=10, smooth=False
#                 )
#                 task_cameras.extend(intermediate_cams)

#             return ctxt_cameras, ctxt_cameras, task_cameras, test_num

#     def load_cam_info_from_txt(self, view_ids: list[int]):
#         all_intrinsics = []
#         all_extrinsics = []
#         all_near_fars = []

#         for vid in view_ids:
#             proj_mat_filename = self.cfg.roots[0] / f'Cameras/train/{vid:08d}_cam.txt'
#             intrinsic, extrinsic, near_far = DatasetDTU.read_cam_file(proj_mat_filename)
#             intrinsic[:2] *= 4  # * the provided intrinsics is 4x downsampled, now keep the same scale with image
#             all_intrinsics.append(intrinsic)
#             all_extrinsics.append(extrinsic)
#             all_near_fars.append(near_far)
        
#         all_extrinsics = torch.from_numpy(np.stack(all_extrinsics))
#         all_intrinsics = torch.from_numpy(np.stack(all_intrinsics))[:, :3, :3]
#         all_near_fars = torch.from_numpy(np.asarray(all_near_fars)).type(torch.float32)
#         return all_extrinsics, all_intrinsics, all_near_fars

#     def scale_camera_parameters(
#         self, 
#         intrinsics: Float[Tensor, "batch 3 3"],
#         extrinsics: Float[Tensor, "batch 4 4"],
#         depths: Float[Tensor, "batch height width"] | None,
#         scale_matrix: Float[Tensor, "4 4"],
#         scale_factor: float
#     ):
#         if depths is None: depths = [None] * len(intrinsics)
        
#         new_near_fars = []
#         new_c2ws = []
#         new_depths_h = []
#         for intrinsic, extrinsic, depth in zip(intrinsics, extrinsics, depths):
#             P = intrinsic @ (extrinsic @ scale_matrix)[:3]
#             P = P[:3, :4]
            
#             c2w = load_K_Rt_from_P(None, P.cpu().numpy())[1]
#             new_c2ws.append(torch.from_numpy(c2w))

#             camera_o = c2w[:3, 3]
#             dist = np.sqrt(np.sum(camera_o ** 2))
#             near = dist - 1
#             far = dist + 1
#             new_near_fars.append(torch.tensor([0.95 * near, 1.05 * far], dtype=torch.float32))
#             new_depths_h.append(depth * scale_factor if depth is not None else None)

#         if depths[0] is not None:
#             depths_h = torch.stack(new_depths_h)
#         else:
#             depths_h = None

#         c2ws, near_fars = torch.stack(new_c2ws), torch.stack(new_near_fars)

#         return intrinsics, c2ws, near_fars, depths_h