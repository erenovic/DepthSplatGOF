import threading
import viser.transforms as vtf
import torch
import numpy as np
from viser.theme import TitlebarButton, TitlebarConfig, TitlebarImage
from viser import ViserServer, ClientHandle, GuiButtonHandle
from jaxtyping import Float
from torch import Tensor
from typing import Literal, ContextManager
from pathlib import Path
import time
from contextlib import nullcontext

from src.model.types import Gaussians
from src.geometry.projection import get_fov
from src.visualization.visergui.viewer_renderer import ViewerRenderer
from src.visualization.visergui.client import ClientThread
from src.visualization.visergui.panels.render_panel import RenderPanel
from src.visualization.visergui.panels.transform_panel import TransformPanel
from src.visualization.visergui.panels.mesh_panel import MeshPanel
from src.dataset.camera_datasets.camera import Camera, patch_shim
from src.model.encoder.encoder_depthsplat import EncoderDepthSplat
from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDA
from torch.utils.data import IterableDataset


class ViserViewer:
    def __init__(
        self, 
        thread_lock: ContextManager | None, 
        background_color: tuple[float, float, float], 
        sh_degree: int,
        save_dir: Path,
        scale_invariant: bool,
        image_format: Literal["jpeg", "png"] = "jpeg",
        crop_box_size: float = 16.0,
        add_stop_continue_button: bool = False
    ):
        self.render_type_name = {
            "RGB": 'render', 
            "Alpha": 'rend_alpha', 
            "Normal": 'rend_normal', 
            "Depth": 'rend_depth',
            "Opacity": 'rend_opacity',
            # "Depth": 'surf_depth',
            "Depth-Distort": 'rend_dist',
            # "Depth-to-Normal": 'surf_normal',
            "None": 'render',
        }
        self.save_dir = save_dir
        self.lock: ContextManager = thread_lock if thread_lock is not None else nullcontext()
        self.iter = 0
        self.loss = 0.0
        self.point_cloud = None
        self.iter_label = None
        self.loss_label = None
        self.server: ViserServer | None = None
        self.device = torch.device("cuda")

        self.background_color = background_color
        self.sh_degree = sh_degree
        self.image_format = image_format

        self.up_direction = np.asarray([0., 0., 1.])
        self.crop_box_size = crop_box_size

        # Get total device memory in MB
        self.total_device_memory = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory / (1024 ** 2)
        
        # If we are using the viewer.py, we can set this button to stop and continue the rendering
        # for the next scene
        self.add_stop_continue_button = add_stop_continue_button
        self.stop_continue_button_clicked = False

        # Keep track of all clients
        self.clients: dict[str, ClientThread] = {}

        self.default_wxyz: np.ndarray = np.array([1., 0., 0., 0.])
        self.default_campos: np.ndarray = np.array([0., 0., 0.])
        self.default_fov: float = 60.
        self.edge_cams: list[Camera] | None = None

        self.scale_invariant = scale_invariant

        # Initialize the Viewer Renderer
        self.viewer_renderer = ViewerRenderer(
            torch.tensor(background_color).to(self.device),
            sh_degree=sh_degree,
            device=self.device,
        )

    def init_models(self, encoder: EncoderDepthSplat, decoder: DecoderSplattingCUDA):
        self.encoder = encoder
        self.decoder = decoder

    def start(self):
        # Initialize the server here, in the same thread
        self.server = ViserServer()
        self.server.scene.set_up_direction(self.up_direction)
        self._setup_titles()

        tabs = self.server.gui.add_tab_group()

        # Set up GUI elements
        with tabs.add_tab("General"):
            if self.add_stop_continue_button:
                with self.server.gui.add_folder("Next Scene Control"):
                    self.stop_continue_button: GuiButtonHandle = self.server.gui.add_button(
                        "Continue to Next Scene",
                        visible=self.add_stop_continue_button,
                    )

                    # This button is used to break the infinite loop in the 
                    # _get_training_gaussians function
                    @self.stop_continue_button.on_click
                    def _(event) -> None:
                        self.stop_continue_button_clicked = True

            with self.server.gui.add_folder("Training Info"):
                self.iter_label = self.server.gui.add_text("Iteration", initial_value="0")
                self.loss_label = self.server.gui.add_text("Loss", initial_value="0.0")
                self.gpu_mem = self.server.gui.add_text(
                    "Memory Usage", initial_value=self.get_gpu_memory_usage()
                )
                self.fps = self.server.gui.add_text('fps', initial_value=' frame/sec')

            # Add new GUI folder for visualization options            
            with self.server.gui.add_folder("Image Options"):
                self.max_res_when_static = self.server.gui.add_slider(
                    "Max Res",
                    min=128,
                    max=3840,
                    step=128,
                    initial_value=1920,
                )
                self.max_res_when_static.on_update(self._handle_option_updated)
                self.max_res_when_moving = self.server.gui.add_slider(
                    "(when Move)",
                    min=128,
                    max=1920,
                    step=128,
                    initial_value=1024,
                )
                self.jpeg_quality_when_static = self.server.gui.add_slider(
                    "JPEG Quality",
                    min=0,
                    max=100,
                    step=1,
                    initial_value=100,
                )
                self.jpeg_quality_when_static.on_update(self._handle_option_updated)

                self.jpeg_quality_when_moving = self.server.gui.add_slider(
                    "(when Move)",
                    min=0,
                    max=100,
                    step=1,
                    initial_value=60,
                )

            with self.server.gui.add_folder("Render Options"):
                self.render_type = self.server.gui.add_dropdown(
                    "Render Type", tuple(self.render_type_name.keys())[:-1]
                )
                self.depth_ratio_slider = self.server.gui.add_slider(
                    "Depth Ratio (mean ~ med)",
                    min=0.,
                    max=1.,
                    step=0.1,
                    initial_value=0.,
                )
            
                with self.server.gui.add_folder("screen split"):
                    self.enable_split = self.server.gui.add_checkbox(
                        "use Split",
                        initial_value=False,
                    )
                    self.mode_slider = self.server.gui.add_slider(
                        "Split Slider",
                        min=0.,
                        max=0.99,
                        step=0.01,
                        initial_value=0.5,
                    )

                    self.render_type1 = self.server.gui.add_dropdown(
                        "Left Type", tuple(self.render_type_name.keys())[:-1]
                    )
                    self.render_type2 = self.server.gui.add_dropdown(
                        "Right Type", tuple(self.render_type_name.keys())[:-1]
                    )

            with self.server.gui.add_folder("Gaussian Model"):
                self.enable_ptc = self.server.gui.add_checkbox(
                    "as Pointcloud",
                    initial_value=False,
                )
                self.surfel_mode = self.server.gui.add_button_group("View Type", ("ptc", "disk"))
                self.point_size = self.server.gui.add_slider(
                    "Point Size",
                    min=0.001,
                    max=0.1,
                    initial_value=0.01,
                    step=0.001,
                )
                self.scale_slider = self.server.gui.add_slider(
                    "Scaler",
                    min=0.01,
                    max=2.,
                    step=0.1,
                    initial_value=1.,
                )
                self.sparsity_slider = self.server.gui.add_slider(
                    "Sparsity",
                    min=1,
                    max=10,
                    step=1,
                    initial_value=1,
                )
                self.opacity_prune_slider = self.server.gui.add_slider(
                    "Opacity Prune",
                    min=-0.1,
                    max=0.99,
                    step=0.01,
                    initial_value=-0.1
                )
                
                if self.viewer_renderer.gaussians.max_sh_degree > 0:
                    self.active_sh_degree_slider = self.server.gui.add_slider(
                        "SH Degree",
                        min=0,
                        max=self.viewer_renderer.gaussians.max_sh_degree,
                        step=1,
                        initial_value=self.viewer_renderer.gaussians.max_sh_degree,
                    )
                    @self.active_sh_degree_slider.on_update
                    def _(event): 
                        with self.server.atomic(): self._handle_option_updated(_)

            with self.server.gui.add_folder("Crop Box"):
                self.enable_crop = self.server.gui.add_checkbox(
                    "use Crop",
                    initial_value=False,
                )
                self.box_x = self.server.gui.add_multi_slider(
                    'x range', 
                    min = -self.crop_box_size,
                    max = self.crop_box_size,
                    step = 0.1,
                    initial_value= [-4.0, 4.0]
                )
                self.box_y = self.server.gui.add_multi_slider(
                    'y range', 
                    min = -self.crop_box_size,
                    max = self.crop_box_size,
                    step = 0.1,
                    initial_value=[-4.0, 4.0]
                )
                self.box_z = self.server.gui.add_multi_slider(
                    'z range', 
                    min = -self.crop_box_size,
                    max = self.crop_box_size,
                    step = 0.1,
                    initial_value=[-4.0, 4.0]
                )
        
            @self.render_type.on_update
            @self.render_type1.on_update
            @self.render_type2.on_update
            @self.enable_split.on_update
            @self.mode_slider.on_update
            @self.depth_ratio_slider.on_update
            @self.scale_slider.on_update
            @self.sparsity_slider.on_update
            @self.enable_ptc.on_update
            @self.surfel_mode.on_click
            @self.point_size.on_update
            @self.opacity_prune_slider.on_update
            @self.enable_crop.on_update
            @self.box_x.on_update 
            @self.box_y.on_update 
            @self.box_z.on_update
            def _(_): 
                with self.server.atomic(): self._handle_option_updated(_)

        with tabs.add_tab("Mesh") as mesh_tab:
            self.mesh_panel = MeshPanel(self.server, self, mesh_tab)
            @self.mesh_panel.show_point_cloud_checkbox.on_update
            @self.mesh_panel.show_mesh_button.on_click 
            @self.mesh_panel.unshow_mesh_button.on_click
            def _(event): 
                with self.server.atomic(): self._handle_option_updated(_)

        with tabs.add_tab("Transform"):
            self.transform_panel = TransformPanel(self.server, self)
            
        with tabs.add_tab("Render"):
            self.render_panel = RenderPanel(
                self.server, 
                self, 
                background_color=self.background_color,
                sh_degree=self.sh_degree,
            )

        self.mesh_panel = None
    
        # register hooks
        self.server.on_client_connect(self._handle_new_client)
        self.server.on_client_disconnect(self._handle_client_disconnect)

    def _handle_option_updated(self, _):
        """
        Simply push new render to all client
        """
        return self.rerender_for_all_client()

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
            
    def _setup_titles(self):
        buttons = (
            TitlebarButton(
                text="Viser Viewer for MVSGOF",
                icon="GitHub",
            ),
            TitlebarButton(
                text="Eren Cetin",
                icon="GitHub",
                # href="https://github.com/hwanhuh",
            ),
        )
        image = TitlebarImage(
            image_url_light="https://viser.studio/latest/_static/logo.svg",
            image_alt="Logo",
            href="https://github.com/nerfstudio-project/viser"
        )
        titlebar_theme = TitlebarConfig(buttons=buttons, image=image)
        brand_color = self.server.gui.add_rgb("Brand color", (10, 10, 10), visible=False)
        self.server.configure_theme(
            titlebar_content=titlebar_theme,
            show_logo=True,
            brand_color=brand_color.value,
        )

    def get_gpu_memory_usage(self):
        total_memory = torch.cuda.memory_allocated() + torch.cuda.memory_reserved() 
        return f"{total_memory / 1024 ** 2:.1f} / {self.total_device_memory:.1f} MB"

    def set_iter(self, value: int):
        with self.lock:
            self.iter = value
            if self.iter_label is not None:
                self.iter_label.content = f"Iteration: {value}"

    def set_loss(self, value: float):
        with self.lock:
            self.loss = value
            if self.loss_label is not None:
                self.loss_label.content = f"Loss: {value:.6f}"

    def rerender_for_all_client(self):
        for client_id in self.clients:
            try:
                # switch to low resolution mode first, then notify the client to render
                self.clients[client_id].state = "low"
                self.clients[client_id].render_trigger.set()
            except:
                # ignore errors
                pass

    def _set_cameras(self, tgt_cameras: list[Camera]):
        extrinsics = [camera.extrinsics for camera in tgt_cameras]
        intrinsics = [camera.intrinsics for camera in tgt_cameras]
        nears = [camera.znear for camera in tgt_cameras]
        fars = [camera.zfar for camera in tgt_cameras]

        h = tgt_cameras[0].image_height
        w = tgt_cameras[0].image_width

        extrinsics = torch.stack(extrinsics).unsqueeze(0)
        intrinsics = torch.stack(intrinsics).unsqueeze(0)
        nears = torch.stack(nears).transpose(0, 1)
        fars = torch.stack(fars).transpose(0, 1)

        fov_x, fov_y = get_fov(intrinsics[0, 0:1]).unbind(dim=-1)
        fov = ((fov_x + fov_y) / 2)[0].item()
        # aspect = float(image_shape[1]) / image_shape[0]

        cam_a = Camera(
            colmap_id="0000",
            image_name="cam_a",
            uid=0,
            near=nears[0, 0:1],
            far=fars[0, 0:1],
            data_device=self.device,
            image=torch.zeros((3, h, w), device=self.device),   # Not required
            extrinsics=extrinsics[0, 0],
            intrinsics=intrinsics[0, 0],
            gt_alpha_mask=None
        )
        cam_b = Camera(
            colmap_id="0001",
            image_name="cam_b",
            uid=1,
            near=nears[0, -1:],
            far=fars[0, -1:],
            data_device=self.device,
            image=torch.zeros((3, h, w), device=self.device),   # Not required
            extrinsics=extrinsics[0, -1],
            intrinsics=intrinsics[0, -1],
            gt_alpha_mask=None
        )

        c2w_cam_a = cam_a.extrinsics

        # Rotate the camera 180 degrees
        c2w_cam_a[:3, 1:3] *= -1
        R = vtf.SO3.from_matrix(c2w_cam_a[:3, :3].cpu().numpy())
        R = R @ vtf.SO3.from_x_radians(np.pi)
        campos = c2w_cam_a[:3, 3].cpu().numpy()
        
        self.default_campos = campos
        self.default_wxyz = R.wxyz
        self.default_fov = fov

        self.edge_cams = [cam_a, cam_b]

    @torch.no_grad()
    def iterate_for_test(self, dataset: IterableDataset):
        with self.lock:
            for (ctxt_cameras, tgt_cameras, mesh_cameras) in dataset:
                scene = ctxt_cameras[0].image_name.split("_")[0]

                ctxt_cameras = patch_shim(
                    ctxt_cameras, self.encoder.cfg.shim_patch_size * self.encoder.cfg.downscale_factor)
                tgt_cameras = patch_shim(
                    tgt_cameras, self.encoder.cfg.shim_patch_size * self.encoder.cfg.downscale_factor)
                mesh_cameras = patch_shim(
                    mesh_cameras, self.encoder.cfg.shim_patch_size * self.encoder.cfg.downscale_factor)
                
                ####### Get the gaussians ###################
                gaussians = self.encoder.get_gaussians_from_camera(cameras=ctxt_cameras)
                self.viewer_renderer.gaussians.transfer_gaussians(gaussians)

                self._set_cameras(tgt_cameras)

                num_gaussians = (
                    gaussians.mask.sum().item()
                    if gaussians.mask is not None
                    else gaussians.means.shape[1]
                )
                print("Active number of Gaussians:", num_gaussians)

                while True:
                    if not self.add_stop_continue_button:
                        break
                    if self.stop_continue_button_clicked:
                        break

                    time.sleep(1)

                if self.add_stop_continue_button:
                    self.stop_continue_button_clicked = False

    @torch.no_grad()
    def _get_training_gaussians(
        self, 
        gaussians: Gaussians, 
        extrinsics: Float[Tensor, "b v 4 4"], 
        intrinsics: Float[Tensor, "b v 3 3"],
        nears: Float[Tensor, "b v"],
        fars: Float[Tensor, "b v"],
        image_shape: tuple[int, int],
        visualization_dump: dict | None = None
    ) -> None:
        """
        Takes a set of Gaussians and extrinsics (c2w actually!) and visualizes scene
        """
        with self.lock:
            self.viewer_renderer.gaussians.transfer_gaussians(gaussians)

            fov_x, fov_y = get_fov(intrinsics[0, 0:1]).unbind(dim=-1)
            fov = ((fov_x + fov_y) / 2)[0].item()
            # aspect = float(image_shape[1]) / image_shape[0]

            cam_a = Camera(
                colmap_id="0000",
                image_name="cam_a",
                uid=0,
                near=nears[0, 0:1],
                far=fars[0, 0:1],
                data_device=self.device,
                image=torch.zeros((3, *image_shape), device=self.device),   # Not required
                extrinsics=extrinsics[0, 0],
                intrinsics=intrinsics[0, 0],
                gt_alpha_mask=None
            )
            cam_b = Camera(
                colmap_id="0001",
                image_name="cam_b",
                uid=1,
                near=nears[0, -1:],
                far=fars[0, -1:],
                data_device=self.device,
                image=torch.zeros((3, *image_shape), device=self.device),   # Not required
                extrinsics=extrinsics[0, -1],
                intrinsics=intrinsics[0, -1],
                gt_alpha_mask=None
            )

            c2w_cam_a = cam_a.extrinsics

            # Rotate the camera 180 degrees
            c2w_cam_a[:3, 1:3] *= -1
            R = vtf.SO3.from_matrix(c2w_cam_a[:3, :3].cpu().numpy())
            R = R @ vtf.SO3.from_x_radians(np.pi)
            campos = c2w_cam_a[:3, 3].cpu().numpy()
            
            self.default_campos = campos
            self.default_wxyz = R.wxyz
            self.default_fov = fov

            self.edge_cams = [cam_a, cam_b]

            print(
                "--->", 
                gaussians.mask.sum().item() if gaussians.mask is not None else gaussians.means.shape[1], 
                "points in the scene"
            )

            # Create an infinite loop and break it when the stop_continue_button is clicked
            # or it does not exist (self.stop_continue_button = False)
            while True:
                if not self.add_stop_continue_button:
                    break
                if self.stop_continue_button_clicked:
                    break

                time.sleep(1)

            if self.add_stop_continue_button:
                self.stop_continue_button_clicked = False