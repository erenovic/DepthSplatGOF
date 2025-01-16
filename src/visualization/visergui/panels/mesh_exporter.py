import sys 
import torch
import logging 
from pathlib import Path

from src.visualization.visergui.viewer_gaussians import ViewerGaussians
from src.dataset.camera_datasets.camera import Camera, get_intermediate_cameras
from src.surfacing.extract_mesh import marching_tetrahedra_with_binary_search
from src.model.types import Gaussians


class StreamToLogger(object):
    def __init__(self, logger, log_level=logging.INFO):
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ''

    def write(self, buf):
        for line in buf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())

    def flush(self):
        pass


class MeshExporter:
    def __init__(
        self, 
        iter: int, 
        save_dir: Path,
        bg_color: tuple = (0., 0., 0.)
    ):
        self.iter = iter
        self.bg_color = bg_color
        self.background = torch.tensor(self.bg_color, dtype=torch.float32, device="cuda")
        self.save_dir = save_dir
        self.logger: logging.Logger | None = None

    def start_logging(self, log_filename='logfile.txt'):
        logging.basicConfig(
            level=logging.INFO,
            format='%(message)s',
            handlers=[
                logging.FileHandler(log_filename)
            ]
        )
        self.logger = logging.getLogger(__name__)
        sys.stdout = StreamToLogger(self.logger, logging.INFO)

    def stop_logging(self):
        handlers = self.logger.handlers[:]
        for handler in handlers:
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)

    def export_mesh(
        self, 
        gaussians: ViewerGaussians, 
        edge_cams: list[Camera],
        n_binary_steps: int = 8,
        num_frames: int = 50,
        texture_mesh: bool = False
    ):

        mesh_cameras = get_intermediate_cameras(
            cam_a=edge_cams[0],
            cam_b=edge_cams[1],
            num_frames=num_frames,
            smooth=False
        )

        gaussians = Gaussians(
            means=gaussians.means.unsqueeze(0).contiguous(),
            covariances=gaussians.covariances.unsqueeze(0).contiguous(),
            harmonics=gaussians.harmonics.unsqueeze(0).contiguous(), 
            opacities=gaussians.opacities.unsqueeze(0).contiguous(),
            rotations=gaussians.rotations.unsqueeze(0).contiguous(),
            scales=gaussians.scales.unsqueeze(0).contiguous(),
        )

        mesh_path = marching_tetrahedra_with_binary_search(
            render_path=self.save_dir,
            views=mesh_cameras,
            gaussians=gaussians,
            background=torch.tensor([0.0, 0.0, 0.0]).to(gaussians.means.device),
            kernel_size=0.0,
            filter_mesh=True,
            texture_mesh=texture_mesh,
            n_binary_steps=n_binary_steps
        )

        print(f"mesh saved at {mesh_path}")
        return mesh_path