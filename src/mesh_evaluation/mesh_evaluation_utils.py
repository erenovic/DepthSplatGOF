import numpy as np
import open3d as o3d
from pathlib import Path
import multiprocessing as mp
import sklearn.neighbors as skln


def best_fit_transform(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Taken from:
    https://github.com/autonomousvision/gaussian-opacity-fields/blob/main/evaluate_dtu_mesh.py
    
    Calculates the least-squares best-fit transform that maps corresponding points 
    A to B in m spatial dimensions.
    Args:
      A: Nxm numpy array of corresponding points
      B: Nxm numpy array of corresponding points
    Returns:
      T: (m+1)x(m+1) homogeneous transformation matrix that maps A on to B
      R: mxm rotation matrix
      t: mx1 translation vector
    '''

    assert A.shape == B.shape

    # get number of dimensions
    m = A.shape[1]

    # translate points to their centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B

    # rotation matrix
    H = np.dot(AA.T, BB)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)

    # special reflection case
    if np.linalg.det(R) < 0:
       Vt[m-1,:] *= -1
       R = np.dot(Vt.T, U.T)

    # translation
    t = centroid_B.T - np.dot(R,centroid_A.T)

    # homogeneous transformation
    T = np.identity(m+1)
    T[:m, :m] = R
    T[:m, m] = t

    return T, R, t


def transform_cameras(extrinsics, intrinsics, scale, r, t):
    """
    Transform the camera parameters based on the scale, rotation, and translation applied
    to the point cloud.
    Args:
        extrinsics (np.ndarray): Camera extrinsics.
        intrinsics (np.ndarray): Camera intrinsics.
        scale (float): Scale applied to the point cloud.
        r (np.ndarray): Rotation applied to the point cloud.
        t (np.ndarray): Translation applied to the point cloud.
    """
    # Move cameras according to scale, rotation and translation
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]

    new_translation = translation * scale
    new_translation = new_translation @ r.T + t
    
    new_rotation = r[np.newaxis, :, :] @ rotation

    transformed_extrinsics = np.eye(4).reshape(1, 4, 4).repeat(len(extrinsics), axis=0)
    transformed_extrinsics[:, :3, :3] = new_rotation
    transformed_extrinsics[:, :3, 3] = new_translation

    transformed_intrinsics = intrinsics * scale

    return transformed_extrinsics, transformed_intrinsics


def sample_single_tri(
    input_: tuple[float, float, np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    """
    Given a set of triangles with vertices, sample points from them.
    Args:
        n1 (float): Number of points to sample along the first edge.
        n2 (float): Number of points to sample along the second edge.
        v1 (np.ndarray): First edge of the triangle.
        v2 (np.ndarray): Second edge of the triangle.
        tri_vert (np.ndarray): Vertex of the triangle.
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


def get_downsample_mask(data_pcd: np.ndarray, thresh: float) -> np.ndarray:
    # Fit nearest neighbors engine and downsample the points
    nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)
    nn_engine.fit(data_pcd)
    rnn_idxs = nn_engine.radius_neighbors(data_pcd, radius=thresh, return_distance=False)
    mask = np.ones(data_pcd.shape[0], dtype=np.bool_)

    for curr, idxs in enumerate(rnn_idxs):
        if mask[curr]:
            mask[idxs] = 0
            mask[curr] = 1
            
    # data_down = data_pcd[mask]
    return mask


def get_estimated_mesh_points(data_mesh: o3d.geometry.TriangleMesh, thresh: float) -> np.ndarray:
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

    print(f"Original points number: {vertices.shape[0]}")
    print(f"New points number: {new_pts.shape[0]}")
    print(f"Total points number: {data_pcd.shape[0]}")
    
    return data_pcd


def get_frustum_mask(
    points: np.ndarray, 
    intrinsics: np.ndarray, 
    c2w: np.ndarray, 
    image_shape: tuple[int, int]
):
    H, W = image_shape

    w2c = np.linalg.inv(c2w)
    ones = np.ones_like(points[:, 0]).reshape(-1, 1)
    homo_points = np.concatenate([points, ones], axis=1)[None, :, :]
    
    # (B, 4, 4) @ (1, 4, N) -> (B, 4, N)
    cam_coord_homo = w2c @ homo_points.transpose(0, 2, 1)
    cam_coord = cam_coord_homo[:, :3, :]  # [B, 3, N]

    # (B, 3, 3) @ (B, 3, N) -> (B, 3, N)
    uv = intrinsics @ cam_coord

    z = uv[:, -1:] + 1e-8
    uv = uv[:, :2] / z  # [N, 2, 1]
    u, v = uv[:, 0, :], uv[:, 1, :]
    z = z[:, 0, :]

    masks = (u >= 0) & (u <= W-1) & (v >= 0) & (v <= H-1) & (z > 0)
    return np.any(masks, axis=0)


def get_observed_points(
    data: np.ndarray, 
    bounding_box: np.ndarray,
    intrinsics: np.ndarray, 
    extrinsics: np.ndarray, 
    image_shape: tuple[int, int],
    patch_size: float, 
    Res: float = 1.0
):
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

    # TODO: Shift the camera centers as much as bounding_box[:1]

    observation_mask = get_frustum_mask(
        data_inbound[grid_inbound], intrinsics, extrinsics, image_shape
    )
    data_in_observation_mask = data_inbound[grid_inbound][observation_mask]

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


def write_vis_pcd(file: Path, points: np.ndarray, colors: np.ndarray):
    """
    Write a point cloud to a file.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(file), pcd)