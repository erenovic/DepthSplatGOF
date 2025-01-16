# Adapted from SparseNeuS

from torch.utils.data import Dataset
import os, re
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms as T
from termcolor import colored
from einops import repeat
from dataclasses import dataclass
from typing import Literal, Optional, Callable
from pathlib import Path

from .dtu_preprocessing import get_boundingbox, load_K_Rt_from_P, read_pfm
from .types import Stage
from .dataset import DatasetCfgCommon
from torch.utils.data import IterableDataset
from .view_sampler import ViewSampler
import torchvision.transforms as tf
from src.logging import cyan

from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim


class MVSDataset(IterableDataset):
    def __init__(
        self, 
        root_dir=Path("./datasets/mvs_training/dtu"), 
        stage="train", 
        n_views=5, 
        img_wh=(640, 512),
        split_filepath="./datasets/mvs_training/dtu/train.txt", 
        pair_filepath="./datasets/mvs_training/dtu/dtu_pairs.txt", 
        N_rays=1024,
        batch_size=1,
        test_ref_views=[],
        **kwargs
    ):
        self.view_sampler: ViewSampler = kwargs["view_sampler"]

        self.root_dir = root_dir
        self.stage = stage

        self.img_wh = (640, 512)
        self.num_all_imgs = 49
        self.n_views = n_views 
        self.N_rays = N_rays
        self.batch_size = batch_size

        self.test_ref_views = test_ref_views  # used for validation
        self.scale_factor = 1.0
        self.scale_mat = np.float32(np.diag([1, 1, 1, 1.0]))

        if img_wh is not None:
            assert img_wh[0] % 32 == 0 and img_wh[1] % 32 == 0, \
                'img_wh must both be multiples of 32!'

        self.split_filepath = split_filepath

        if stage == "val":
            self.data_stage = "test"
        else:
            self.data_stage = stage

        print(cyan("Loading all scenes together"))
        self.pair_filepath = self.root_dir / "dtu_pairs.txt"
        with open(self.root_dir / (self.data_stage + ".txt")) as f:
            self.scans = [line.rstrip() for line in f.readlines()]

        self.all_intrinsics = []  # the cam info of the whole scene
        self.all_extrinsics = []
        self.all_near_fars = []

        self.metas, self.ref_src_pairs = self.build_metas()  # load ref-srcs view pairs info of the scene

        self.allview_ids = [i for i in range(self.num_all_imgs)]

        self.load_cam_from_txt()  # load camera info of DTU, and estimate scale_mat

        self.build_remap()
        self.define_transforms()

        self.img_W, self.img_H = self.img_wh
        h_line = (np.linspace(0,self.img_H-1,self.img_H))*2/(self.img_H-1) - 1
        w_line = (np.linspace(0,self.img_W-1,self.img_W))*2/(self.img_W-1) - 1
        h_mesh, w_mesh = np.meshgrid(h_line, w_line, indexing='ij')
        self.w_mesh_flat = w_mesh.reshape(-1)
        self.h_mesh_flat = h_mesh.reshape(-1)
        self.homo_pixel = np.stack([self.w_mesh_flat, self.h_mesh_flat, np.ones(len(self.h_mesh_flat)), np.ones(len(self.h_mesh_flat))])  #[4,HW]

        if self.stage == "test":
            # testing on DTU_TEST samples (taken view ids from VolRecon, 23, 24, 33)
            updated_metas = []
            light_idx = 3
            for scan_id in self.view_sampler.index.keys():
                updated_metas.append(
                    (scan_id, light_idx, -1, []) # -1 and [] are dummy values
                )
            self.metas = updated_metas


    def build_remap(self):
        self.remap = np.zeros(np.max(self.allview_ids) + 1).astype('int')
        for i, item in enumerate(self.allview_ids):
            self.remap[item] = i


    def define_transforms(self):
        self.to_tensor = T.Compose([T.ToTensor()])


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

                        # ! only for validation
                        if len(self.test_ref_views) > 0 and ref_view not in self.test_ref_views:
                            continue

                        metas += [(scan, light_idx, ref_view, src_views)]

        return metas, ref_src_pairs


    def read_cam_file(self, filename):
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
        
        self.depth_interval = float(lines[11].split()[1])
        intrinsics_ = np.float32(np.diag([1, 1, 1, 1]))
        intrinsics_[:3, :3] = intrinsics

        return intrinsics_, extrinsics, [depth_min, depth_max]

    def load_cam_from_txt(self):
        for vid in range(self.num_all_imgs):
            proj_mat_filename = os.path.join(self.root_dir,
                                             f'Cameras/train/{vid:08d}_cam.txt')
            intrinsic, extrinsic, near_far = self.read_cam_file(proj_mat_filename)
            intrinsic[:2] *= 4  # * the provided intrinsics is 4x downsampled, now keep the same scale with image
            self.all_intrinsics.append(intrinsic)
            self.all_extrinsics.append(extrinsic)
            self.all_near_fars.append(near_far)

    @classmethod
    def read_depth(cls, filename):
        depth_h = np.array(read_pfm(filename)[0], dtype=np.float32)  # (1200, 1600)

        # depth_h = cv2.resize(depth_h, None, fx=0.5, fy=0.5,
        #                     interpolation=cv2.INTER_NEAREST)  # (600, 800)
        # depth_h = depth_h[44:556, 80:720]  # (512, 640)

        depth_h = cv2.resize(depth_h, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_LINEAR)    
        return depth_h

    @classmethod
    def cal_scale_mat(cls, img_hw, intrinsics, extrinsics, near_fars, factor=1.):
        center, radius, _ = get_boundingbox(img_hw, intrinsics, extrinsics, near_fars)

        radius = radius * factor
        scale_mat = np.diag([radius, radius, radius, 1.0])
        scale_mat[:3, 3] = center.cpu().numpy()
        scale_mat = scale_mat.astype(np.float32)

        return scale_mat, 1. / radius.cpu().numpy()


    def __len__(self):
        return len(self.metas)


    def __iter__(self):
        # Get shuffled array for the self.metas
        metas_indices = np.arange(len(self))
        np.random.shuffle(metas_indices)

        for idx in metas_indices:
            sample = {}
            scan, light_idx, ref_view, src_views = self.metas[idx % len(self.metas)]

            if self.stage not in ("test"):
                view_ids = [ref_view] + src_views[:self.n_views-1]
            else:
                src_views, ref_view = self.view_sampler.sample(
                    scan,
                    torch.from_numpy(np.stack(self.all_extrinsics)),
                    torch.from_numpy(np.stack(self.all_intrinsics))[:, :3, :3]
                )
                ref_view = ref_view.tolist()[0]
                src_views = src_views.tolist()
                view_ids = [ref_view] + src_views
                
            w2c_ref = self.all_extrinsics[self.remap[ref_view]]
            w2c_ref_inv = np.linalg.inv(w2c_ref)

            imgs, depths_h = [], []
            intrinsics, w2cs, near_fars = [], [], []  # record proj mats between views

            for i, vid in enumerate(view_ids):
                # NOTE that the id in image file names is from 1 to 49 (not 0~48)
                img_filename = os.path.join(self.root_dir,
                                            f'Rectified/{scan}_train/rect_{vid + 1:03d}_{light_idx}_r5000.png')
                depth_filename = os.path.join(self.root_dir,
                                            f'Depths/{scan}_train/depth_map_{vid:04d}.pfm')
                
                img = Image.open(img_filename)
                img = self.to_tensor(img)
                imgs += [img]

                index_mat = self.remap[vid]
                near_fars.append(self.all_near_fars[index_mat])
                intrinsics.append(self.all_intrinsics[index_mat])

                # issue/7
                w2cs.append(self.all_extrinsics[index_mat] @ w2c_ref_inv)

                if os.path.exists(depth_filename):  # and i == 0
                    depth_h = self.read_depth(depth_filename)
                    depths_h.append(depth_h)

            scale_mat, scale_factor = self.cal_scale_mat(img_hw=(self.img_wh[1], self.img_wh[0]),
                                                        intrinsics=intrinsics, extrinsics=w2cs,
                                                        near_fars=near_fars, factor=1.1)
            new_near_fars = []
            new_w2cs = []
            new_c2ws = []
            new_depths_h = []
            for intrinsic, extrinsic, depth in zip(intrinsics, w2cs, depths_h):

                P = intrinsic @ extrinsic @ scale_mat
                P = P[:3, :4]
                c2w = load_K_Rt_from_P(None, P)[1]

                # w2c = np.linalg.inv(c2w)
                # new_w2cs.append(w2c)
                new_c2ws.append(c2w)

                camera_o = c2w[:3, 3]
                dist = np.sqrt(np.sum(camera_o ** 2))
                near = dist - 1
                far = dist + 1
                new_near_fars.append([0.95 * near, 1.05 * far])
                new_depths_h.append(depth * scale_factor)

            imgs = torch.stack(imgs).float()
            depths_h = np.stack(new_depths_h)

            intrinsics, c2ws, near_fars = np.stack(intrinsics), np.stack(new_c2ws), np.stack(new_near_fars)

            start_idx = 0

            sample['images'] = imgs[start_idx:]  # (V, 3, H, W)
            # sample['w2cs'] = torch.from_numpy(w2cs.astype(np.float32))[start_idx:]  # (V, 4, 4)
            sample['c2ws'] = torch.from_numpy(c2ws.astype(np.float32))[start_idx:]  # (V, 4, 4)
            sample['near_fars'] = torch.from_numpy(near_fars.astype(np.float32))[start_idx:]  # (V, 2)
            sample['intrinsics'] = torch.from_numpy(intrinsics.astype(np.float32))[start_idx:, :3, :3]  # (V, 3, 3)

            sample['meta'] = str(scan) + "_light" + str(light_idx) + "_refview" + str(ref_view)

            sample['scale_mat'] = torch.from_numpy(scale_mat)
            sample['trans_mat'] = torch.from_numpy(w2c_ref_inv)

            sample['ref_img'] = sample['images'][0:1] # 3, 512, 640
            sample['source_imgs'] = sample['images'][1:] # 3, 3, 512, 640

            intrinsics_pad = repeat(torch.eye(4), "X Y -> L X Y", L = len(sample['c2ws'])).clone()
            intrinsics_pad[:,:3,:3] = sample['intrinsics']
            
            # extrinsics
            # sample['ref_pose']         = (intrinsics_pad @ sample['w2cs'])[0]     # 4, 4
            # sample['source_poses']     = (intrinsics_pad @ sample['w2cs'])[1:] 
            # sample['ref_pose']         = sample['w2cs'][0]     # 4, 4
            # sample['source_poses']     = sample['w2cs'][1:] 
            sample['ref_pose_inv'] = sample['c2ws'][0]
            sample['source_poses_inv'] = sample['c2ws'][1:]
            
            # from 0~W to NDC's -1~1
            # normalize_matrix = torch.tensor([[1/((self.img_W-1)/2), 0, -1, 0], [0, 1/((self.img_H-1)/2), -1, 0], [0,0,1,0], [0,0,0,1]])
            sample['intrinsics'][:, :1] /= self.img_W
            sample['intrinsics'][:, 1:2] /= self.img_H
            intrinsics_pad[:, :1] /= self.img_W
            intrinsics_pad[:, 1:2] /= self.img_H
            # sample['ref_pose'] = normalize_matrix @ sample['ref_pose']
            # sample['source_poses'] = normalize_matrix @ sample['source_poses']
            # sample['ref_pose_inv'] = torch.inverse(sample['ref_pose'])
            # sample['source_poses_inv'] = torch.inverse(sample['source_poses'])
            
            sample['ray_o'] = sample['ref_pose_inv'][:3,-1]      # 3

            tmp_ray_d = (sample['ref_pose_inv'] @ self.homo_pixel)[:3] - sample['ray_o'][:,None]
            tmp_ray_d = tmp_ray_d / torch.linalg.norm(tmp_ray_d, dim=0, keepdim=True)
            sample['ray_d'] = tmp_ray_d

            # cam_ray_d = (torch.inverse(normalize_matrix @ intrinsics_pad[0]) @ self.homo_pixel)[:3]
            cam_ray_d = (torch.inverse(intrinsics_pad[0]) @ self.homo_pixel)[:3]
            cam_ray_d = cam_ray_d / torch.linalg.norm(cam_ray_d, dim=0, keepdim=True)
            sample['cam_ray_d'] = cam_ray_d

            depths_h = torch.from_numpy(depths_h.astype(np.float32))[start_idx:]
            V,H,W = depths_h.size()       
            depths_h = depths_h.view(V,-1)
            depths_h = depths_h/cam_ray_d[2:3,:]
            sample['depths_h'] = depths_h.view(V,H,W)

            example = {
                "context": {
                    "extrinsics": sample['source_poses_inv'],
                    "intrinsics": sample['intrinsics'][1:],
                    "image": sample['source_imgs'],
                    "depth": sample['depths_h'][1:],
                    "near": sample['near_fars'][1:, 0],
                    "far": sample['near_fars'][1:, 1],
                    "index": torch.tensor(src_views[:self.n_views-1], dtype=torch.int32),
                },
                "target": {
                    "extrinsics": sample['ref_pose_inv'].unsqueeze(0),
                    "intrinsics": sample['intrinsics'][:1],
                    "image": sample['ref_img'],
                    "depth": sample['depths_h'][:1],
                    "near": sample['near_fars'][:1, 0],
                    "far": sample['near_fars'][:1, 1],
                    "index": torch.tensor([ref_view], dtype=torch.int32),
                },
                "scene": scan,
                "scale_matrix": scale_mat,
            }

            if self.stage == "train" and True:
                example = apply_augmentation_shim(example)
            yield apply_crop_shim(example, (256, 256))