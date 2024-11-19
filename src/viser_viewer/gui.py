import time
import os, sys
import json
import trimesh
import viser
from pathlib import Path
import viser.transforms as tf
import torchvision.transforms as tvf
import numpy as np
from PIL import Image
import open3d as o3d
import cv2
import random
from tqdm import tqdm
from typing import List
import imageio.v3 as iio
from pathlib import Path
import torch
from dataclasses import dataclass

from src.dataset.colmap_utils.colmap_loader import (
    read_intrinsics_binary, 
    read_extrinsics_binary, 
    read_points3D_binary,
    getView2World,
    qvec2rotmat,
    rotmat2qvec,
)

from src.model.types import Gaussians
from src.dataset.camera import Camera, load_cameras
from src.viser_viewer.client import ClientThread, ViewerOutput
from viser import ClientHandle


class ViewerGui:
    def __init__(
        self, 
        gaussians_path: Path,
        mesh_path: Path | None, 
        cameras_dir: Path,
        max_sh_degree: int,
        device: torch.device
    ):
        self.rendering_options = list(ViewerOutput.__annotations__.keys())
        self.device = device
        self.server = viser.ViserServer()
        self.server.scene.world_axes.visible = True
        self.image_format = "png"
        self.jpeg_quality_when_static = 95

        # Get total device memory in MB
        self.total_device_memory = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory / (1024 ** 2)

        self.gaussians = Gaussians.load_ply(max_sh_degree, gaussians_path, device)
        self.background_color = torch.tensor([0.0, 0.0, 0.0], device=device)

        if mesh_path is not None:
            self._mesh = trimesh.load(mesh_path)
        else:
            print("No mesh provided, creating empty mesh")
            self._mesh = trimesh.Trimesh(vertices=np.zeros((1, 3)), faces=np.zeros((1, 3)))

        self.cameras: list[Camera] = load_cameras(cameras_dir, device=device)

        self.frames: List[viser.FrameHandle] = []

        self.mesh = self.server.scene.add_mesh_trimesh(
            name="mesh",
            mesh=self._mesh,
            visible=True
        )

        self.point_cloud = self.server.scene.add_point_cloud(
            name="point_cloud",
            points=self.gaussians.means[0].cpu().numpy(),
            colors=self.gaussians.harmonics[0, :, :, 0].cpu().numpy(),
            point_size=0.01,
            visible=False
        )

        # Keep track of all clients
        self.clients: dict[str, ClientThread] = {}

        # register hooks
        self.server.on_client_connect(self._handle_new_client)
        self.server.on_client_disconnect(self._handle_client_disconnect)

    @property
    def gpu_memory_usage(self):
        total_memory = torch.cuda.memory_allocated() + torch.cuda.memory_reserved() 
        return f"{total_memory / 1024 ** 2:.1f} / {self.total_device_memory:.1f} MB"

    def set_gui(self):
        self.fps = self.server.gui.add_text('fps', initial_value='-1 FPS')
        self.gpu_mem = self.server.gui.add_text("Memory Usage", initial_value=self.gpu_memory_usage)

        # self.gui_points = self.server.gui.add_slider(
        #     "Max points",
        #     min=1,
        #     max=len(self.gaussians),
        #     step=1,
        #     initial_value=len(self.gaussians),
        # )
        # self.gui_frames = self.server.gui.add_slider(
        #     "Max frames",
        #     min=1,
        #     max=len(self.cameras),
        #     step=1,
        #     initial_value=len(self.cameras),
        # )
        self.gui_render_mode = self.server.gui.add_dropdown(
            "Render Mode",
            options=["mesh", "pcd"] + self.rendering_options,
            initial_value="mesh"
        )
        @self.gui_render_mode.on_update
        def _(_) -> None:
            self.update_gui()

        self.gui_point_cloud_point_size = self.server.gui.add_slider(
            "Point Cloud Point Size",
            min=0.001,
            max=0.005,
            step=0.0005,
            initial_value=0.005
        )
        @self.gui_point_cloud_point_size.on_update
        def _(_) -> None:
            self.point_cloud.point_size = self.gui_point_cloud_point_size.value

        self.gui_mesh_colored = self.server.gui.add_checkbox(
            "Color Mesh",
            initial_value=True
        )
        @self.gui_mesh_colored.on_update
        def _(event: viser.GuiEvent) -> None:
            visible = self.mesh.visible
            self.mesh.remove()

            if self.gui_mesh_colored.value:
                self.mesh = event.client.scene.add_mesh_trimesh(
                    name="mesh",
                    mesh=self._mesh,
                    visible=visible
                )
            else:
                self.mesh = event.client.scene.add_mesh_simple(
                    name="mesh",
                    vertices=np.asarray(self._mesh.vertices),
                    faces=np.asarray(self._mesh.faces)
                )

    def _handle_new_client(self, client: ClientHandle) -> None:
        """
        Create and start a thread for every new client
        """
        # create client thread
        client_thread = ClientThread(self, client)
        client_thread.start()
        # store this thread
        print(f"New client connected with ID: {client.client_id}")
        self.clients[client.client_id] = client_thread

    def _handle_client_disconnect(self, client: ClientHandle):
        """
        Destroy client thread when client disconnected
        """

        try:
            print(f"Client disconnected with ID: {client.client_id}")
            self.clients[client.client_id].stop()
            del self.clients[client.client_id]
        except Exception as err:
            print(err)

    def update_gui(self):
        selected_modes = self.gui_render_mode.value

        if "mesh" in selected_modes:
            self.mesh.visible = True
        else:
            self.mesh.visible = False

        if "pcd" in selected_modes:
            self.point_cloud.visible = True
        else:
            self.point_cloud.visible = False

    def attach_callback(
        self, frustum: viser.CameraFrustumHandle, frame: viser.FrameHandle
    ) -> None:
        @frustum.on_click
        def _(event: viser.SceneNodePointerEvent) -> None:
            client = event.client
            client.camera.wxyz = frame.wxyz
            client.camera.position = frame.position

    def visualize_frames(self) -> None:
        """Send all COLMAP elements to viser for visualization. This could be optimized
        a ton!"""

        # Remove existing image frames.
        for frame in self.frames:
            frame.remove()
        self.frames.clear()

        for cam in self.cameras:
            img_id = cam.uid
            wxyz = rotmat2qvec(cam.extrinsics[:3, :3].cpu().numpy())
            translation = cam.extrinsics[:3, 3].cpu().numpy()

            frame = self.server.scene.add_frame(
                f"/colmap/frame_{img_id}",
                wxyz=wxyz,
                position=translation,
                axes_length=0.1,
                axes_radius=0.005,
            )
            self.frames.append(frame)

            H, W = cam.image_height, cam.image_width
            fy = cam.intrinsics[1, 1].item() * H
            image = cam.original_image.cpu().numpy().transpose(1, 2, 0)
            frustum = self.server.scene.add_camera_frustum(
                f"/colmap/frame_{img_id}/frustum",
                fov=2 * np.arctan2(H / 2, fy),
                aspect=W / H,
                scale=0.15,
                image=image,
            )
            self.attach_callback(frustum, frame)

    def run_visualizer(self):

        # self.default_wxyz: np.ndarray = np.array([1., 0., 0., 0.])
        # self.up_direction = np.asarray([0., 0., -1.])
        # self.default_campos: np.ndarray = np.array([0., 0., 0.])
        # self.default_fov: float = 60.

        while True:
            time.sleep(4.0)
