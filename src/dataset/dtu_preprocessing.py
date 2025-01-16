
from typing import Tuple
import torch
from torch import Tensor
import numpy as np
import cv2
import re


def scale_camera_params(
    img_hw: Tuple[int, int],
    extrinsics: Tensor,
    intrinsics: Tensor,
    near_fars: Tensor,
    depths: Tensor | list[None],
    factor: float = 1.1        
):
    
    scale_mat, scale_factor = calculate_scale_matrix(
        img_hw, intrinsics, extrinsics, near_fars, factor
    )

    for idx, (intrinsic, extrinsic, depth) in enumerate(zip(intrinsics, extrinsics, depths)):
        P = intrinsic @ (extrinsic @ scale_mat)[:3]
        P = P[:3, :4]

        c2w = load_K_Rt_from_P(None, P.cpu().numpy())[1]
        # w2c = np.linalg.inv(c2w)
        # new_w2cs.append(w2c)
        # new_c2ws.append(c2w)

        camera_o = c2w[:3, 3]
        dist = np.sqrt(np.sum(camera_o ** 2))
        near = dist - 1
        far = dist + 1
        
        near = 0.95 * near
        far = 1.05 * far
        
        if depth is not None:
            new_depth = depth * scale_factor
            depths[idx] = new_depth
            
        extrinsics[idx] = torch.from_numpy(c2w)
        # intrinsics[idx] = intrinsic
        near_fars[idx] = torch.Tensor([near, far])

    return extrinsics, intrinsics, near_fars, depths, scale_mat


def load_K_Rt_from_P(filename, P=None):
    if P is None:
        lines = open(filename).read().splitlines()
        if len(lines) == 4:
            lines = lines[1:]
        lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines)]
        P = np.asarray(lines).astype(np.float32).squeeze()

    out = cv2.decomposeProjectionMatrix(P)
    K = out[0]
    R = out[1]
    t = out[2]

    K = K / K[2, 2]
    intrinsics = np.eye(4)
    intrinsics[:3, :3] = K

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()
    pose[:3, 3] = (t[:3] / t[3])[:, 0]

    return intrinsics, pose


def calculate_scale_matrix(
    img_hw: Tuple[int, int],
    intrinsics: Tensor,
    extrinsics: Tensor,
    near_fars: Tensor,
    factor: float = 1.1
): 
    center, radius, _ = get_boundingbox(img_hw, intrinsics, extrinsics, near_fars)

    radius = radius * factor
    scale_mat: np.ndarray = np.diag([radius, radius, radius, 1.0])
    scale_mat[:3, 3] = center.cpu().numpy()
    scale_mat = scale_mat.astype(np.float32)

    return scale_mat, 1. / radius.cpu().numpy()


def get_boundingbox(
    img_hw: Tuple[int, int], 
    intrinsics: Tensor | list[np.ndarray], 
    extrinsics: Tensor | list[np.ndarray], 
    near_fars: Tensor | list[list[float]]
):
    """
    # get the minimum bounding box of all visual hulls`
    :param img_hw:
    :param intrinsics:
    :param extrinsics:
    :param near_fars:

    :return:
    ------------------
        center of 8 points (axis-wise)
        radius: half length of max length
        bnds: x,y,z bounding box
    """

    bnds = torch.zeros((3, 2))
    bnds[:, 0] = np.inf
    bnds[:, 1] = -np.inf

    if isinstance(intrinsics, list):
        num = len(intrinsics)
    else:
        num = intrinsics.shape[0]

    for i in range(num):
        if not isinstance(intrinsics[i], torch.Tensor):
            cam_intr = torch.tensor(intrinsics[i])
            w2c = torch.tensor(extrinsics[i])
            c2w = torch.inverse(w2c)
        else:
            cam_intr = intrinsics[i]
            w2c = extrinsics[i]
            c2w = torch.inverse(w2c)
        min_depth, max_depth = near_fars[i][0], near_fars[i][1]
        view_frust_pts = get_view_frustum(min_depth, max_depth, img_hw, cam_intr, c2w)
        bnds[:, 0] = torch.min(bnds[:, 0], torch.min(view_frust_pts, dim=1)[0])
        bnds[:, 1] = torch.max(bnds[:, 1], torch.max(view_frust_pts, dim=1)[0])

    center = torch.tensor(((bnds[0, 1] + bnds[0, 0]) / 2, (bnds[1, 1] + bnds[1, 0]) / 2,
                           (bnds[2, 1] + bnds[2, 0]) / 2))

    lengths = bnds[:, 1] - bnds[:, 0]

    max_length, _ = torch.max(lengths, dim=0)
    radius = max_length / 2

    return center, radius, bnds


def get_view_frustum(min_depth, max_depth, size, cam_intr, c2w):
    """Get corners of 3D camera view frustum of depth image
    -----------------------------
    Params:
        min_depth, max_depth in mm, i.e., 425.0, 905.0
        size: image size, i.e., 512, 640
        cam_intr: camera intrinsics
        c2w: extrinsics
    
    Return:
        8 corner point in the camera frustum in the world space
    """
    device = cam_intr.device
    im_h, im_w = size
    im_h = int(im_h)
    im_w = int(im_w)
    
    # get point 3D coordinate in the camera coordinate
    # pixel (0~im_w, 0~im_h) -> camera
    view_frust_pts = torch.stack([
        (torch.tensor([0, 0, im_w, im_w, 0, 0, im_w, im_w]).to(device) - cam_intr[0, 2]) * torch.tensor(
            [min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(device) /
        cam_intr[0, 0],
        (torch.tensor([0, im_h, 0, im_h, 0, im_h, 0, im_h]).to(device) - cam_intr[1, 2]) * torch.tensor(
            [min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(device) /
        cam_intr[1, 1],
        torch.tensor([min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(
            device)
    ])

    view_frust_pts = view_frust_pts.type(torch.float32)
    view_frust_pts = rigid_transform(view_frust_pts.T, c2w).T
    return view_frust_pts


def rigid_transform(xyz, transform):
    """Applies a rigid transform (c2w) to an (N, 3) pointcloud.
    """
    device = xyz.device
    xyz_h = torch.cat([xyz, torch.ones((len(xyz), 1)).to(device)], dim=1)  # (N, 4)
    xyz_t_h = (transform @ xyz_h.T).T  # * checked: the same with the below

    return xyz_t_h[:, :3]


def read_pfm(filename):
    file = open(filename, 'rb')
    color = None
    width = None
    height = None
    scale = None
    endian = None

    header = file.readline().decode('utf-8').rstrip()
    if header == 'PF':
        color = True
    elif header == 'Pf':
        color = False
    else:
        raise Exception('Not a PFM file.')

    dim_match = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode('utf-8'))
    if dim_match:
        width, height = map(int, dim_match.groups())
    else:
        raise Exception('Malformed PFM header.')

    scale = float(file.readline().rstrip())
    if scale < 0:  # little-endian
        endian = '<'
        scale = -scale
    else:
        endian = '>'  # big-endian

    data = np.fromfile(file, endian + 'f')
    shape = (height, width, 3) if color else (height, width)

    data = np.reshape(data, shape)
    data = np.flipud(data)
    file.close()
    return data, scale

