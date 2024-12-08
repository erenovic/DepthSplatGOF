
import viser
import threading
from typing import TYPE_CHECKING
import time
import torch
import traceback
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange
import matplotlib.pyplot as plt
import numpy as np

from src.dataset.camera_datasets.camera import Camera
from src.dataset.colmap_utils.colmap_loader import fov2focal
from src.viser_viewer.cam_utils import get_extrinsics
from src.model.decoder.gof_render import render
from src.visualization.vis_depth import depth_map

if TYPE_CHECKING:
    from src.viser_viewer.gui import ViewerGui


def color_map(map: torch.Tensor) -> torch.Tensor:
    clm_colors = torch.tensor(plt.cm.get_cmap("turbo").colors, device="cuda")

    if not map.min() == map.max():
        map = (map - map.min()) / (map.max() - map.min())
        map = (map * 255).round().long().squeeze()
        map = clm_colors[map].permute(2, 0, 1)
        return map
    else:
        map = torch.zeros_like(map, device=map.device).round().long().squeeze()
        map = clm_colors[map].permute(2, 0, 1)
        return map


@dataclass
class ViewerOutput:
    rgb_image: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    alpha: torch.Tensor
    depth_distortion: torch.Tensor


class ClientThread(threading.Thread):
    def __init__(self, viewer: "ViewerGui", client: viser.ClientHandle):
        super().__init__()
        self.viewer = viewer
        self.client = client
        self.render_trigger = threading.Event()
        self.last_move_time = 0
        self.last_camera = None  # store camera information
        self.state = "low"  # low or high render resolution
        self.stop_client = False  # whether stop this thread
        
        # client.camera.up_direction = viewer.up_direction
        # client.camera.wxyz = viewer.default_wxyz
        # client.camera.position = viewer.default_campos
        # client.camera.fov = viewer.default_fov

        @client.camera.on_update
        def _(cam: viser.CameraHandle) -> None:
            with self.client.atomic():
                self.last_camera = cam
                self.state = "low"  # switch to low resolution mode when a new camera received
                self.render_trigger.set()

    def _destroy(self):
        print("client thread #{} destroyed".format(self.client.client_id))
        self.viewer = None
        self.client = None
        self.last_camera = None

    def stop(self):
        self.stop_client = True

    def make_camera(self, cam):
        image_height = 256
        image_width = 256

        fx = fov2focal(cam.fov, image_width)
        fy = fov2focal(cam.fov, image_height)
        cx = image_width // 2
        cy = image_height // 2
        intrinsics = torch.tensor(
            [[fx/image_width, 0, cx/image_width], 
             [0, fy/image_height, cy/image_height], 
             [0, 0, 1]]
        ).to(self.viewer.device)
        extrinsics = get_extrinsics(cam.wxyz, cam.position).to(self.viewer.device)
        return intrinsics, extrinsics
        
    def render_image(self, instrinsics: torch.Tensor, extrinsics: torch.Tensor):
        
        image = render(
            extrinsics=extrinsics.unsqueeze(0),
            intrinsics=instrinsics.unsqueeze(0),
            near=self.viewer.cameras[0].znear,
            far=self.viewer.cameras[0].zfar,
            image_shape=(self.viewer.cameras[0].image_height, self.viewer.cameras[0].image_width),
            background_color=self.viewer.background_color.unsqueeze(0),
            gaussian_means=self.viewer.gaussians.means,
            gaussian_scaling=self.viewer.gaussians.scales,
            gaussian_opacities=self.viewer.gaussians.opacities,
            gaussian_rotation=self.viewer.gaussians.rotations,
            gaussian_sh_coefficients=self.viewer.gaussians.harmonics,
            gaussian_mask=self.viewer.gaussians.mask,
            gaussian_covariances=self.viewer.gaussians.covariances,
            scale_invariant=False,
            use_sh=True,
            subpixel_offset=None,
            kernel_size=0.0,
            return_stats=False
        )

        rgb_image = image[0, :3].clamp(0., 1.)
        
        normal_image = F.normalize(image[:, 3:6], p=2, dim=1)[0]
        normal_image = rearrange(normal_image, "c h w -> c (h w)")
        normal_image = extrinsics[:3, :3] @ normal_image
        normal_image = rearrange(
            normal_image, "c (h w) -> c h w", 
            h=self.viewer.cameras[0].image_height, 
            w=self.viewer.cameras[0].image_width
        ) * 0.5 + 0.5

        depth_image = torch.nan_to_num(image[0, 6:7], 0, 0)
        depth_image = depth_map(depth_image)[0]

        accumulated_alpha = image[0, 7:8]
        accumulated_alpha = color_map(accumulated_alpha.unsqueeze(-1))

        distortion_map = image[0, 8:9]
        distortion_map = color_map(distortion_map.unsqueeze(-1))

        return ViewerOutput(
            rgb_image=rgb_image,
            depth=depth_image,
            normal=normal_image,
            alpha=accumulated_alpha,
            depth_distortion=distortion_map
        )


    @torch.no_grad()
    def render_and_send(self):

        with self.client.atomic():
            self.last_move_time = time.time()

            if self.viewer.gui_render_mode.value in self.viewer.rendering_options:

                intrinsics, extrinsics = self.make_camera(self.last_camera)
                render_pkg = self.render_image(intrinsics, extrinsics)
                image = getattr(render_pkg, self.viewer.gui_render_mode.value)
                image = torch.permute(image, (1, 2, 0))

                self.client.scene.set_background_image(
                    image.cpu().numpy(),
                    format=self.viewer.image_format,
                    jpeg_quality=int(self.viewer.jpeg_quality_when_static),
                )
            else:
                # Remove background image by setting it to white (1, 1, 1)
                bg = np.ones((256, 256, 3), dtype=np.float32)
                self.client.scene.set_background_image(bg)

            end = time.time()
        
        self.viewer.fps.value = f"{1 / (end - self.last_move_time):.2f} FPS"
        self.viewer.gpu_mem.value = self.viewer.gpu_memory_usage

    
    def run(self):

        need_update = True

        self.viewer.visualize_frames()

        while True:
            if self.stop_client: break
            
            trigger_wait_return = self.render_trigger.wait(timeout=0.2)

            if not trigger_wait_return:
                if self.last_camera is None: continue

                if self.state == "low":
                    self.state = "high"
                else:
                    continue

            self.render_trigger.clear()

            try:
                self.render_and_send()
            except Exception as e:
                print(f"Error in client thread: {e}")
                traceback.print_exc()
                self.render_trigger.clear()
                self.render_and_send()

            time.sleep(0.1)

            print(f"Camera pose for client {id}")
            print(f"\twxyz: {self.client.camera.wxyz}")
            print(f"\tposition: {self.client.camera.position}")
            print(f"\tfov: {self.client.camera.fov}")
            print(f"\taspect: {self.client.camera.aspect}")
            print(f"\tlast update: {self.client.camera.update_timestamp}")

        self._destroy()