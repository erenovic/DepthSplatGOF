from jaxtyping import Float
import torch
from torch import Tensor
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
from einops import rearrange

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from src.visualization.visergui.viewer_gaussians import ViewerGaussians
from src.visualization.visergui.internal.cameras.cameras import Camera
from src.visualization.color_map import apply_color_map_to_image


# Color-map the result.
def depth_map(result):
    near = result[result > 0][:16_000_000].quantile(0.01).log()
    far = result.reshape(-1)[:16_000_000].quantile(0.99).log()
    result = result.log()
    result = 1 - (result - near) / (far - near)
    return apply_color_map_to_image(result, "turbo")


def color_map(map):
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


def gradient_map(image):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().unsqueeze(0).unsqueeze(0).cuda()/4
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().unsqueeze(0).unsqueeze(0).cuda()/4
    
    grad_x = torch.cat([F.conv2d(image[i].unsqueeze(0), sobel_x, padding=1) for i in range(image.shape[0])])
    grad_y = torch.cat([F.conv2d(image[i].unsqueeze(0), sobel_y, padding=1) for i in range(image.shape[0])])
    
    # gradient magnitude
    magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2).norm(dim=0, keepdim=True)
    return magnitude


class ViewerRenderer:
    def __init__(
            self, 
            background_color: Float[Tensor, "3"],
            sh_degree: int,
            device: torch.device,
        ):
        super().__init__()
        self.device = device
        self.sh_degree = sh_degree
        
        # Dummy initialization. Will be updated when Gaussians are retrieved
        self.gaussians = ViewerGaussians(
            means=torch.zeros(1, 3, device=self.device),
            covariances=torch.eye(3, device=self.device).unsqueeze(0),
            harmonics=torch.zeros(1, 3, (self.sh_degree + 1) ** 2, device=self.device),
            opacities=torch.ones(1, device=self.device),
            scales=torch.ones(1, 3, device=self.device),
            rotations=torch.ones(1, 4, device=self.device),
        )
        self.background_color = background_color
        self.clm_colors = torch.tensor(plt.cm.get_cmap("turbo").colors, device="cuda")

        # if do_initialize:
        #     self.update_pc_features()
        
    # def update_pc_features(self):
    #     self.all_ids = torch.ones(self.means.shape[0], dtype=torch.bool, device=self.means.device)
    #     screenspace_points = torch.zeros_like(self.means, dtype=self.means.dtype, requires_grad=True, device="cuda") + 0
        
    #     try:
    #         screenspace_points.retain_grad()
    #     except:
    #         pass
        
    #     self.means2D = screenspace_points
    #     self.opacities = self.gaussians.opacities
    #     self.scales = self.gaussians.scales
    #     self.rotations = self.gaussians.rotations
    #     self.harmonics = self.gaussians.harmonics

    def color_map(self, map):
        if not map.min() == map.max():
            map = (map - map.min()) / (map.max() - map.min())
            map = (map * 255).round().long().squeeze()
            map = self.clm_colors[map].permute(2, 0, 1)
            return map
        else:
            map = torch.zeros_like(map, device=map.device).round().long().squeeze()
            map = self.clm_colors[map].permute(2, 0, 1)
            return map

    def render_viewer(
        self,
        viewpoint_camera: Camera, 
        active_sh_degree: int, 
        scaling_modifier: float, 
        depth_ratio: float,
        bg_color: torch.Tensor, 
        sparsity: int = 1,
        show_ptc: bool = False,
        show_disk: bool = False,
        point_size: float = 0.001,
        valid_range = None,
        subpixel_offset = None
    ):
        """
        Render the scene. Background tensor (bg_color) must be on GPU!
        """
        raise NotImplementedError("This method is not fully implemented yet. NEED TO ADD SCALE_INVARIANT!")

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.fov_x * 0.5)
        tanfovy = math.tan(viewpoint_camera.fov_y * 0.5)

        if subpixel_offset is None:
            subpixel_offset = torch.zeros(
                (int(viewpoint_camera.height), int(viewpoint_camera.width), 2), 
                dtype=torch.float32, 
                device=self.gaussians.means.device
            )

        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.height),
            image_width=int(viewpoint_camera.width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            near=viewpoint_camera.near, far=viewpoint_camera.far,
            kernel_size=0.0,
            subpixel_offset=subpixel_offset,
            bg=bg_color,
            scale_modifier=1.0,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,  # This matches the original usage.
            debug=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        screenspace_points = torch.zeros_like(
            self.gaussians.means, 
            dtype=self.gaussians.means.dtype, 
            requires_grad=True, 
            device=self.gaussians.means.device
        ) + 0
        
        try:
            screenspace_points.retain_grad()
        except:
            pass

        if valid_range is not None:
            x_ranges = (valid_range[0][0], valid_range[0][1])
            y_ranges = (valid_range[1][0], valid_range[1][1])
            z_ranges = (valid_range[2][0], valid_range[2][1])
        else:
            x_ranges = y_ranges = z_ranges = (-torch.inf, torch.inf)
            
        is_x_in_range = (x_ranges[0] <= self.gaussians.means[:, 0]) & (self.gaussians.means[:, 0] <= x_ranges[1])
        is_y_in_range = (y_ranges[0] <= self.gaussians.means[:, 1]) & (self.gaussians.means[:, 1] <= y_ranges[1])
        is_z_in_range = (z_ranges[0] <= self.gaussians.means[:, 2]) & (self.gaussians.means[:, 2] <= z_ranges[1])
        is_in_box = is_x_in_range & is_y_in_range & is_z_in_range

        shs = rearrange(self.gaussians.harmonics, "g xyz n -> g n xyz").contiguous()

        rendered_image, _ = rasterizer(
            means3D=self.gaussians.means[is_in_box][::sparsity],
            means2D=screenspace_points[is_in_box][::sparsity],
            shs=shs[is_in_box][::sparsity],
            colors_precomp=None,
            opacities=self.gaussians.opacities[is_in_box][::sparsity],
            scales=(scaling_modifier * self.gaussians.scales)[is_in_box][::sparsity] \
                if show_ptc else self.gaussians.scales[is_in_box][::sparsity],
            # scales=(scaling_modifier * torch.full(self.gaussians.scales.shape, point_size*0.1).to(
            #     self.gaussians.scales.device)[is_in_box][::sparsity]) \
            rotations=self.gaussians.rotations[is_in_box][::sparsity],
            cov3D_precomp = None
        )

        color = rendered_image[0:3]
        _, h, w = color.shape

        rendered_normal = F.normalize(rendered_image[3:6], p=2, dim=0)
        rendered_normal = rearrange(rendered_normal, "c h w -> c (h w)")
        rendered_normal = viewpoint_camera.world_view_transform[:3, :3].T.inverse() @ rendered_normal
        rendered_normal = rearrange(rendered_normal, "c (h w) -> c h w", h=h, w=w) * 0.5 + 0.5

        rendered_depth = torch.nan_to_num(rendered_image[6:7], 0, 0)
        rendered_depth = depth_map(rendered_depth)[0]
        
        rendered_alpha = rendered_image[7:8]
        rendered_alpha = color_map(rendered_alpha.unsqueeze(-1))

        render_distortion = rendered_image[8:9]
        render_distortion = color_map(render_distortion.unsqueeze(-1))

        rets ={
            'render': color,
            'rend_alpha': rendered_alpha,
            'rend_depth': rendered_depth,
            'rend_normal': rendered_normal,
            'rend_dist': render_distortion
        }
        return rets

    def get_outputs(
        self, 
        camera, 
        valid_range: tuple=None, 
        split: bool=False, 
        slider: float=0.5,
        show_ptc: bool=False,
        show_disk: bool=False,
        point_size: float=0.01,
        active_sh_degree: int=3, 
        scaling_modifier: float=1., 
        sparsity: int=1,
        depth_ratio: float=0.,
        render_type: str="render",
        render_type1: str="render", 
        render_type2: str="render", 
    ):
        def get_result(results, type):
            if type in results.keys():
                return results[type]
            elif type == 'curvature':
                return self.color_map(gradient_map(results['surf_normal']))
            elif type == 'edge':
                return self.color_map(gradient_map(results['render']))
            else:
                # handle exception as RGB render
                return results['render']

        results = self.render_viewer(
            camera, 
            active_sh_degree, 
            scaling_modifier, 
            depth_ratio,
            self.background_color,
            sparsity=sparsity,
            valid_range=valid_range,
            show_ptc=show_ptc, 
            show_disk=show_disk,
            point_size=point_size, 
        )
        if not split: 
            return get_result(results, render_type)
        else:
            result = torch.zeros_like(results['render'])
            _, _, render_h = result.shape
            slider_pos = int(render_h * slider)
            result[:, :, :slider_pos] = get_result(results, render_type1)[:, :, :slider_pos]
            result[:, :, slider_pos:] = get_result(results, render_type2)[:, :, slider_pos:]
            result[:, :, slider_pos] = torch.ones_like(result[:, :, slider_pos])

            return result