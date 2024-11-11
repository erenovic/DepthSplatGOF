import open3d as o3d
import numpy as np
import multiprocessing as mp
import sklearn.neighbors as skln
from pathlib import Path
from argparse import ArgumentParser
import glob
import json

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from src.logging import cyan
from src.dataset.camera_dataset_scannet import CameraDatasetScannet

def sample_single_tri(input_: list[np.ndarray]):
    """
    Given a set of trinagles with vertices, sample points from them.
    """
    n1, n2, v1, v2, tri_vert = input_
    c = np.mgrid[:n1+1, :n2+1]
    c += 0.5
    c[0] /= max(n1, 1e-7)
    c[1] /= max(n2, 1e-7)
    c = np.transpose(c, (1,2,0))
    k = c[c.sum(axis=-1) < 1]  # m2
    q = v1 * k[:,:1] + v2 * k[:,1:] + tri_vert
    return q


def write_vis_pcd(file: Path, points: np.ndarray, colors: np.ndarray):
    """
    Write a point cloud to a file.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(file), pcd)


def set_estimated_mesh_points(data_path: Path, thresh: float) -> np.ndarray:
    data_mesh = o3d.io.read_triangle_mesh(str(data_path))

    # Get the vertices and triangles
    vertices = np.asarray(data_mesh.vertices)
    triangles = np.asarray(data_mesh.triangles)
    tri_vert = vertices[triangles]

    # Compute the area of each triangle
    v1 = tri_vert[:,1] - tri_vert[:,0]
    v2 = tri_vert[:,2] - tri_vert[:,0]
    l1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    l2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    area2 = np.linalg.norm(np.cross(v1, v2), axis=-1, keepdims=True)

    # print(vertices.shape)
    # print(triangles.shape)
    # print(tri_vert.shape)
    # print(v1.shape, v2.shape)
    # print(area2.shape)

    # Get attributes for non-zero area triangles
    # attributes: edge lengths, area, edges, triangle vertices
    non_zero_area = (area2 > 0)[:,0]
    l1, l2, area2, v1, v2, tri_vert = [
        arr[non_zero_area] for arr in [l1, l2, area2, v1, v2, tri_vert]
    ]
    # Compute the number of points to sample from each triangle
    thr = thresh * np.sqrt(l1 * l2 / area2)
    n1 = np.floor(l1 / thr)
    n2 = np.floor(l2 / thr)

    # Sample points from each triangle (based on n1 and n2)
    with mp.Pool() as mp_pool:
        new_pts = mp_pool.map(
            sample_single_tri, 
            (
                (n1[i,0], n2[i,0], v1[i:i+1], v2[i:i+1], tri_vert[i:i+1,0]) 
                for i in range(len(n1))
            ), 
            chunksize=1024
        )

    # Add new sampled points to the original point cloud
    new_pts = np.concatenate(new_pts, axis=0)
    data_pcd = np.concatenate([vertices, new_pts], axis=0)

    print(f"New points number: {new_pts.shape[0]}")
    print(f"Total points number: {data_pcd.shape[0]}")
    
    return data_pcd


def downsample_point_cloud(data_pcd: np.ndarray, thresh: float) -> np.ndarray:
    # Shuffle the point order
    shuffle_rng = np.random.default_rng()
    shuffle_rng.shuffle(data_pcd, axis=0)

    # Fit nearest neighbors engine and downsample the points
    nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)
    nn_engine.fit(data_pcd)
    rnn_idxs = nn_engine.radius_neighbors(data_pcd, radius=thresh, return_distance=False)
    mask = np.ones(data_pcd.shape[0], dtype=np.bool_)

    for curr, idxs in enumerate(rnn_idxs):
        if mask[curr]:
            mask[idxs] = 0
            mask[curr] = 1
            
    data_down = data_pcd[mask]

    print(f"Downsampled points shape: {data_down.shape}")
    
    return data_down


def get_observed_points(data: np.ndarray, bounding_box: np.ndarray, patch_size: int, Res: float = 1.0):
    # Resolution fixed to 1.0 for now, we don't have observation mask

    # I use the prediction bounding box instead of the original bounding box for now
    # Prediction bounding box is smaller than the original bounding box
    inbound_mask = (
        (data >= bounding_box[:1]-patch_size) & (data < bounding_box[1:]+patch_size*2)
    ).sum(axis=-1) == 3
    data_inbound = data[inbound_mask]

    # Removed observation mask use for now, we don't have it
    data_grid = np.around((data_inbound - bounding_box[:1]) / Res).astype(np.int32)
    # grid_inbound = ((data_grid >= 0) & (data_grid < np.expand_dims(ObsMask.shape, 0))).sum(axis=-1) ==3
    grid_inbound = np.ones(data_grid.shape[0], dtype=np.bool_)
    # data_grid_in = data_grid[grid_inbound]
    # in_obs = ObsMask[data_grid_in[:,0], data_grid_in[:,1], data_grid_in[:,2]].astype(np.bool_)
    observation_mask = np.ones(data_inbound[grid_inbound].shape[0], dtype=np.bool_)
    data_in_observation_mask = data_inbound[grid_inbound][observation_mask]
    print(f"Data in obs shape: {data_in_observation_mask.shape}")

    return data_in_observation_mask, data_inbound, inbound_mask, observation_mask, grid_inbound

def calculate_chamfer_distance(
    estimated_pcd: np.ndarray, 
    estimated_pcd_inbound: np.ndarray, 
    stl_pcd: np.ndarray, 
    thresh: float,
    max_dist: float
):
    nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)
    nn_engine.fit(stl_pcd)

    dist_d2s, idx_d2s = nn_engine.kneighbors(estimated_pcd, n_neighbors=1, return_distance=True)

    print(f"Maximum d2s distance: {dist_d2s.max()}")

    mean_d2s = dist_d2s[dist_d2s < max_dist].mean()

    # TODO: No ground plane mask for now
    # ground_plane = loadmat(f'{args.dataset_dir}/ObsMask/Plane{args.scan}.mat')['P']

    # stl_hom = np.concatenate([stl, np.ones_like(stl[:,:1])], -1)
    # above = (ground_plane.reshape((1,4)) * stl_hom).sum(-1) > 0
    above_mask = np.ones(stl_pcd.shape[0], dtype=np.bool_)
    stl_above = stl_pcd[above_mask]

    nn_engine.fit(estimated_pcd_inbound)
    dist_s2d, idx_s2d = nn_engine.kneighbors(stl_above, n_neighbors=1, return_distance=True)

    print(f"Maximum s2d distance: {dist_s2d.max()}")
    print(f"Maximum distance: {max_dist}")

    mean_s2d = dist_s2d[dist_s2d < max_dist].mean()

    print(f"Mean d2s distance: {mean_d2s}")
    print(f"Mean s2d distance: {mean_s2d}")

    return mean_d2s, mean_s2d, dist_d2s, dist_s2d, above_mask


def filter_points_with_frustum(points: np.ndarray, intrinsics: np.ndarray, c2w: np.ndarray):
    w2c = np.linalg.inv(c2w)

    breakpoint()

    ones = np.ones_like(points[:, 0]).reshape(-1, 1)
    
    breakpoint()
    
    homo_points = np.concatenate([points, ones], dim=1).reshape(-1, 4, 1)
    
    breakpoint()
    
    cam_cord_homo = w2c @ homo_points

    breakpoint()

    cam_coord = cam_cord_homo[:, :3, :]  # [N, 3, 1]

    breakpoint()

    uv = intrinsics @ cam_coord

    breakpoint()
    
    z = uv[:, -1:] + 1e-8
    uv = uv[:, :2] / z  # [N, 2, 1]
    u, v = uv[:, 0, 0].float(), uv[:, 1, 0].float()
    z = z[:, 0, 0].float()

    in_frustum = (u >= 0) & (u <= W-1) & (v >= 0) & (v <= H-1) & (z > 0)


def main(
    estimation_path: Path, 
    gt_path: Path,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    thresh: float,
    patch_size: int,
    vis_dist: float,
    max_dist: float
):
    """
    Compute the chamfer distance between two point clouds.
    Args:
        estimation_path: Path to the estimated point cloud.
        gt_path: Path to the ground truth point cloud
        thresh (float): Threshold for downsampling the point cloud.
        patch_size (int): Patch size for the bounding box.
        Res (float): Resolution for the grid.
    """
    
    # Load the estimated point cloud
    estimated_pcd = set_estimated_mesh_points(estimation_path, thresh)
    down_estimated_pcd = downsample_point_cloud(estimated_pcd, thresh)

    # TODO: Replace this bounding box with the camera frustum bounding box
    estimated_bounding_box = np.array(
        [down_estimated_pcd.min(axis=0).tolist(), down_estimated_pcd.max(axis=0).tolist()]
    )

    # Load the ground truth point cloud
    stl_pcd = o3d.io.read_point_cloud(str(gt_path))
    stl = np.asarray(stl_pcd.points)
    print(f"STL points shape: {stl.shape}")

    # Get the observed points
    (
        stl_in_observation_mask, 
        stl_inbound, 
        stl_inbound_mask, 
        stl_observation_mask, 
        stl_grid_inbound
    ) = get_observed_points(
        stl, estimated_bounding_box, patch_size, Res=1.0
    )
    print(f"STL points in observation shape: {stl_in_observation_mask.shape}")

    # Calculate the ground truth bounding box
    BB_stl = np.array(
        [stl.min(axis=0).tolist(), stl.max(axis=0).tolist()]
    )
    # print(BB_stl)

    # I added, calculate bounding box after observation
    BB_observed_stl = np.array(
        [stl_in_observation_mask.min(axis=0).tolist(), stl_in_observation_mask.max(axis=0).tolist()]
    )
    # print(BB_observed_stl)

    print(f"Down sampled points shape: {down_estimated_pcd.shape}")

    data_in_observation_mask, data_inbound, data_inbound_mask, data_observation_mask, data_grid_inbound = get_observed_points(
        down_estimated_pcd, estimated_bounding_box, patch_size, Res=1.0
    )

    print(f"Data points in observation shape: {data_in_observation_mask.shape}")

    # Calculate the chamfer distance
    mean_d2s, mean_s2d, dist_d2s, dist_s2d, above_mask = calculate_chamfer_distance(
        data_in_observation_mask, 
        data_inbound, 
        stl_in_observation_mask, 
        thresh,
        max_dist
    )

    parent_dir = estimation_path.parent

    R = np.array([[1,0,0]], dtype=np.float64)
    G = np.array([[0,1,0]], dtype=np.float64)
    B = np.array([[0,0,1]], dtype=np.float64)
    W = np.array([[1,1,1]], dtype=np.float64)

    data_color = np.tile(B, (down_estimated_pcd.shape[0], 1))
    
    vis_dist = max(dist_d2s.max(), dist_s2d.max())
    print(cyan(f"Maximum distance for visualization: {vis_dist}"))

    data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist

    data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask] ] = R * data_alpha + W * (1-data_alpha)
    data_color[ np.where(data_inbound_mask)[0][data_grid_inbound][data_observation_mask][dist_d2s[:,0] >= max_dist] ] = G
    
    write_vis_pcd(parent_dir / 'vis_d2s.ply', down_estimated_pcd, data_color)
    
    stl_color = np.tile(B, (stl_in_observation_mask.shape[0], 1))
    stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
    stl_color[ np.where(above_mask)[0] ] = R * stl_alpha + W * (1-stl_alpha)
    stl_color[ np.where(above_mask)[0][dist_s2d[:,0] >= max_dist] ] = G

    write_vis_pcd(parent_dir / 'vis_s2d.ply', stl_in_observation_mask, stl_color)

    over_all = (mean_d2s + mean_s2d) / 2
    print(f"Mean distance from data to scene: {mean_d2s}")

    return parent_dir

    
if __name__ == "__main__":
    # Parse the arguments with helpers
    parser = ArgumentParser()
    parser.add_argument(
        "--scene_parent_dir", type=str, 
        help="Path to the scenes directory."
    )
    parser.add_argument(
        "--dataset_dir", type=str,
        help="Path to the dataset directory."
    )
    parser.add_argument(
        "--index_path", type=str,
        help="Path to the index file for camera view choices."
    )
    parser.add_argument(
        "--thresh", type=float, default=0.005, 
        help="Threshold for downsampling the point cloud."
    )
    parser.add_argument(
        "--patch_size", type=float, default=0.0, 
        help="Patch size for the bounding box."
    )
    parser.add_argument(
        "--vis_dist", type=float, default=10.0, 
        help="Maximum distance for visualization alpha."
    )
    parser.add_argument(
        "--max_dist", type=float, default=10.0, 
        help="Maximum distance for outlier filtering."
    )
    args = parser.parse_args()

    # Iterate over scenes in the args.scene_parent_dir
    scene_dirs = [Path(p) for p in sorted(glob.glob(f"{args.scene_parent_dir}/*"))]
    gt_scene_dirs = [Path(p) for p in sorted(glob.glob(f"{args.dataset_dir}/*"))]

    # Load index json file
    with open(args.index_path, 'r') as f:
        index = json.load(f)

    
    for scene_dir in scene_dirs:
        scene_id = scene_dir.name

        # Find the context and target view ids, there might be a slight mismatch in ids
        # e.g., scene0707 and scene0707_00
        for index_scene_id in index.keys():
            if scene_id in index_scene_id:
                context_view_ids = index[index_scene_id]["context"]
                target_view_ids = index[index_scene_id]["target"]
                break

        # Find the estimated mesh path
        estimated_mesh_path = scene_dir / "mesh_binary_search_7.ply"

        #####################################################
        # Find the GT scene directory and mesh path
        gt_scene_candidate_dirs = [
            gt_scene_dir 
            for gt_scene_dir in gt_scene_dirs 
            if scene_id in gt_scene_dir.name
        ]

        assert len(gt_scene_candidate_dirs) == 1, \
            f"Multiple or no GT scene directories found for {scene_dir}"
        
        gt_scene_dir = gt_scene_candidate_dirs[0]
        gt_mesh_path = glob.glob(str(gt_scene_dir / "*_clean_2.ply"))
        
        assert len(gt_mesh_path) == 1, \
            f"Multiple or no clean mesh paths found for {gt_scene_dir}"
        
        gt_mesh_path = Path(gt_mesh_path[0])
        #####################################################

        # Find the camera view parameters
        intrinsics, _, extrinsics = CameraDatasetScannet.convert_poses(gt_scene_dir)
        intrinsics = intrinsics[context_view_ids].numpy()
        extrinsics = extrinsics[context_view_ids].numpy()

        print(cyan(f"Calculating chamfer distance for {scene_dir}"))

        parent_dir = main(
            estimated_mesh_path, 
            gt_mesh_path, 
            extrinsics,
            intrinsics,
            args.thresh, 
            args.patch_size,
            args.vis_dist,
            args.max_dist
        )

        print(cyan(f"Completed chamfer distance calculation for Scene `{scene_id}`"))
        print(cyan(f"Results saved in {parent_dir}"))