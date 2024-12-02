
from pathlib import Path
import torch
from torch.utils.data import IterableDataset
from torch import Tensor
from typing import Callable
from torchvision import transforms as tf
from abc import ABC, abstractmethod

from src.dataset.shims.crop_shim import rescale_and_crop
from src.dataset.camera_datasets.camera import Camera
from src.dataset.view_sampler import ViewSampler
from src.dataset.types import Stage


class CameraDataset(IterableDataset, ABC):
    to_tensor: Callable = tf.ToTensor()
    stage: Stage
    view_sample: ViewSampler

    @classmethod    
    def cam_iterator(
        cls,
        intrinsics: Tensor,
        extrinsics: Tensor,
        context_indices: list, 
        target_indices: list, 
        task_indices: list,
        image_paths: list[Path] | list[Tensor],
        near: float,
        far: float,
        image_shape: tuple[int, int],
        scene: str,
        test_num: str,
    ):
        # Load the images.
        all_indices = list(set(task_indices + context_indices + target_indices))
        images = [image_paths[index] for index in all_indices]
        images = cls.convert_images(images).to(torch.device("cuda"))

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
            if camera_index in task_indices:
                task_cameras.append(cam)

        return ctxt_cameras, tgt_cameras, task_cameras, test_num

    @classmethod
    @abstractmethod
    def convert_images(cls, images) -> Tensor:
        pass
    
    @classmethod
    @abstractmethod
    def convert_poses(
        cls, 
        scan_dir: Path, 
        img_shape: tuple[int, int], 
        depth_shape: tuple[int, int]
    ):
        pass

    @abstractmethod
    def get_cameras_from_indices(
        self, 
        chosen_scene: str, 
        test_num: str, 
        ctxt_cam_indices: list[int],
        tgt_cam_indices: list[int],
        mesh_cam_indices: list[int],
    ) -> tuple[list[Camera], list[Camera], list[Camera], str]:
        pass

    @classmethod
    def scale_vertices(cls, vertices):
        """
        By default, returns the vertices back. But for some datasets, 
        the vertices need to be scaled.
        """
        return vertices

    @classmethod
    def rescale_vertices(cls, vertices):
        """
        By default, returns the vertices back. But for some datasets, 
        the vertices need to be rescaled.
        """
        return vertices
    
    @classmethod
    def rescale_camera_params(cls, extrinsics, intrinsics):
        """
        By default, returns the extrinsics and intrinsics back. But for some datasets, 
        the extrinsics and intrinsics need to be rescaled.
        """
        return extrinsics, intrinsics