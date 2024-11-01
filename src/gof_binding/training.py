#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import numpy as np
import torch
from torch import Tensor
import torchvision
import random
from random import randint
from utils.loss_utils import l1_loss, ssim, psnr
from tqdm import tqdm


from src.gof_binding.scene.gaussian_model import GaussianModel
from src.model.decoder.gof_render import render
from src.dataset.camera import Camera
from src.loss.loss_depth_normal_consistency import LossDepthNormalConsistency
from utils.vis_utils import apply_depth_colormap, colormap
# from utils.depth_utils import depth_to_normal


@torch.no_grad()
def create_offset_gt(image, offset):
    height, width = image.shape[1:]
    meshgrid = np.meshgrid(range(width), range(height), indexing='xy')
    id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
    id_coords = torch.from_numpy(id_coords).cuda()
    
    id_coords = id_coords.permute(1, 2, 0) + offset
    id_coords[..., 0] /= (width - 1)
    id_coords[..., 1] /= (height - 1)
    id_coords = id_coords * 2 - 1
    
    image = torch.nn.functional.grid_sample(image[None], id_coords[None], align_corners=True, padding_mode="border")[0]
    return image
    

def get_edge_aware_distortion_map(gt_image, distortion_map):
    grad_img_left = torch.mean(torch.abs(gt_image[:, 1:-1, 1:-1] - gt_image[:, 1:-1, :-2]), 0)
    grad_img_right = torch.mean(torch.abs(gt_image[:, 1:-1, 1:-1] - gt_image[:, 1:-1, 2:]), 0)
    grad_img_top = torch.mean(torch.abs(gt_image[:, 1:-1, 1:-1] - gt_image[:, :-2, 1:-1]), 0)
    grad_img_bottom = torch.mean(torch.abs(gt_image[:, 1:-1, 1:-1] - gt_image[:, 2:, 1:-1]), 0)
    max_grad = torch.max(torch.stack([grad_img_left, grad_img_right, grad_img_top, grad_img_bottom], dim=-1), dim=-1)[0]
    # pad
    max_grad = torch.exp(-max_grad)
    max_grad = torch.nn.functional.pad(max_grad, (1, 1, 1, 1), mode="constant", value=0)
    return distortion_map * max_grad
    

def L1_loss_appearance(image, gt_image, gaussians, view_idx, return_transformed_image=False):
    appearance_embedding = gaussians.get_apperance_embedding(view_idx)
    # center crop the image
    origH, origW = image.shape[1:]
    H = origH // 32 * 32
    W = origW // 32 * 32
    left = origW // 2 - W // 2
    top = origH // 2 - H // 2
    crop_image = image[:, top:top+H, left:left+W]
    crop_gt_image = gt_image[:, top:top+H, left:left+W]
    
    # down sample the image
    crop_image_down = torch.nn.functional.interpolate(crop_image[None], size=(H//32, W//32), mode="bilinear", align_corners=True)[0]
    
    crop_image_down = torch.cat([crop_image_down, appearance_embedding[None].repeat(H//32, W//32, 1).permute(2, 0, 1)], dim=0)[None]
    mapping_image = gaussians.appearance_network(crop_image_down)
    transformed_image = mapping_image * crop_image
    if not return_transformed_image:
        return l1_loss(transformed_image, crop_gt_image)
    else:
        transformed_image = torch.nn.functional.interpolate(transformed_image, size=(origH, origW), mode="bilinear", align_corners=True)[0]
        return transformed_image
    
def training(
    finetuning_cfg,
    gaussians: GaussianModel,
    cameras: list[Camera], 
    background: Tensor,
    testing_iterations, 
    saving_iterations, 
    checkpoint_iterations, 
    checkpoint
):
    first_iter = 0
    # gaussians = GaussianModel(dataset.sh_degree)
    gaussians.training_setup(finetuning_cfg)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, finetuning_cfg)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    # trainCameras = scene.getTrainCameras().copy()
    # testCameras = scene.getTestCameras().copy()
    # allCameras = trainCameras + testCameras
    # for idx, camera in enumerate(scene.getTrainCameras() + scene.getTestCameras()):
    #     camera.idx = idx

    # highresolution index
    highresolution_index = []
    for index, camera in enumerate(cameras):
        if camera.image_width >= 800:
            highresolution_index.append(index)

    gaussians.compute_3D_filter(cameras=cameras)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(
        range(first_iter, finetuning_cfg.iterations), desc="Training progress"
    )
    first_iter += 1
    for iteration in range(first_iter, finetuning_cfg.iterations + 1):        

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = cameras.copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        # Pick a random high resolution camera
        if random.random() < 0.3 and finetuning_cfg.sample_more_highres:
            viewpoint_cam = cameras[highresolution_index[randint(0, len(highresolution_index)-1)]]
           
        render_pkg = render(
            viewpoint_cam, 
            gaussians, 
            pipe, 
            background, 
            kernel_size=0.0,
            return_stats=True
        )
        rendering, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        image = rendering[:3, :, :]
        
        # rgb Loss
        gt_image = viewpoint_cam.original_image.cuda()
        
        Ll1 = l1_loss(image, gt_image)
        # use L1 loss for the transformed image if using decoupled appearance
        if finetuning_cfg.use_decoupled_appearance:
            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.idx)
        
        rgb_loss = (1.0 - finetuning_cfg.lambda_dssim) * Ll1 + \
            finetuning_cfg.lambda_dssim * (1.0 - ssim(image, gt_image))
        
        # depth distortion regularization
        distortion_map = rendering[8, :, :]
        # edge aware regularization is not really helpful so we disable it
        # distortion_map = get_edge_aware_distortion_map(gt_image, distortion_map)
        distortion_loss = distortion_map.mean()
        
        # depth normal consistency
        depth = rendering[6, :, :]
        depth_normal, _ = LossDepthNormalConsistency.depth_to_normal(
            depth,
            ...
        )
        # depth_normal, _ = depth_to_normal(viewpoint_cam, depth[None, ...])
        depth_normal = depth_normal.permute(2, 0, 1)

        render_normal = rendering[3:6, :, :]
        render_normal = torch.nn.functional.normalize(render_normal, p=2, dim=0)
        
        c2w = (viewpoint_cam.world_view_transform.T).inverse()
        normal2 = c2w[:3, :3] @ render_normal.reshape(3, -1)
        render_normal_world = normal2.reshape(3, *render_normal.shape[1:])
        
        normal_error: Tensor = 1 - (render_normal_world * depth_normal).sum(dim=0)
        depth_normal_loss = normal_error.mean()
        
        lambda_distortion = finetuning_cfg.lambda_distortion \
            if iteration >= finetuning_cfg.distortion_from_iter else 0.0
        lambda_depth_normal = finetuning_cfg.lambda_depth_normal \
            if iteration >= finetuning_cfg.depth_normal_from_iter else 0.0
        
        # Final loss
        loss: Tensor = (
            rgb_loss + 
            depth_normal_loss * lambda_depth_normal + 
            distortion_loss * lambda_distortion
        )
        loss.backward()
        
        iter_end.record()

        is_save_images = False # default to not save images
        if is_save_images and (iteration % finetuning_cfg.densification_interval == 0):
            with torch.no_grad():
                eval_cam = cameras[random.randint(0, len(cameras) -1)]
                
                rendering = render(
                    eval_cam, 
                    gaussians, 
                    pipe, 
                    background, 
                    kernel_size=0.0
                )
                image = rendering[:3, :, :]

                transformed_image = L1_loss_appearance(
                    image, 
                    eval_cam.original_image.cuda(), 
                    gaussians, 
                    eval_cam.idx, 
                    return_transformed_image=True
                )
                
                normal = rendering[3:6, :, :]
                normal = torch.nn.functional.normalize(normal, p=2, dim=0)
                
            # # transform to world space
            # c2w = (eval_cam.world_view_transform.T).inverse()
            # normal2 = c2w[:3, :3] @ normal.reshape(3, -1)
            # normal = normal2.reshape(3, *normal.shape[1:])
            # normal = (normal + 1.) / 2.
            
            # depth = rendering[6, :, :]
            # depth_normal, _ = depth_to_normal(eval_cam, depth[None, ...])
            # depth_normal = (depth_normal + 1.) / 2.
            # depth_normal = depth_normal.permute(2, 0, 1)
            
            # gt_image = eval_cam.original_image.cuda()
            
            # depth_map = apply_depth_colormap(depth[..., None], rendering[7, :, :, None], near_plane=None, far_plane=None)
            # depth_map = depth_map.permute(2, 0, 1)
            
            # accumlated_alpha = rendering[7, :, :, None]
            # colored_accum_alpha = apply_depth_colormap(accumlated_alpha, None, near_plane=0.0, far_plane=1.0)
            # colored_accum_alpha = colored_accum_alpha.permute(2, 0, 1)
            
            # distortion_map = rendering[8, :, :]
            # distortion_map = colormap(distortion_map.detach().cpu().numpy()).to(normal.device)
        
            # row0 = torch.cat([gt_image, image, depth_normal, normal], dim=2)
            # row1 = torch.cat([depth_map, colored_accum_alpha, distortion_map, transformed_image], dim=2)
            
            # image_to_show = torch.cat([row0, row1], dim=1)
            # image_to_show = torch.clamp(image_to_show, 0, 1)
            
            # os.makedirs(f"{finetuning_cfg.model_path}/log_images", exist_ok = True)
            # torchvision.utils.save_image(image_to_show, f"{finetuning_cfg.model_path}/log_images/{iteration}.jpg")
            
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, dataset.kernel_size))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < finetuning_cfg.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if (
                    iteration > finetuning_cfg.densify_from_iter and 
                    iteration % finetuning_cfg.densification_interval == 0
                ):
                    size_threshold = 20 if iteration > finetuning_cfg.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        finetuning_cfg.densify_grad_threshold, 
                        0.05, 
                        scene.cameras_extent, 
                        size_threshold
                    )
                    gaussians.compute_3D_filter(cameras=cameras)

                if (
                    iteration % finetuning_cfg.opacity_reset_interval == 0 or 
                    (finetuning_cfg.white_background and iteration == finetuning_cfg.densify_from_iter)
                ):
                    gaussians.reset_opacity()

            if iteration % 100 == 0 and iteration > finetuning_cfg.densify_until_iter:
                if iteration < finetuning_cfg.opt.iterations - 100:
                    # don't update in the end of training
                    gaussians.compute_3D_filter(cameras=cameras)
        
            # Optimizer step
            if iteration < finetuning_cfg.opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")