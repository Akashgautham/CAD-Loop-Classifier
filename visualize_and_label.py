import open3d as o3d
import trimesh
import numpy as np
import os
import glob

stl_folder = "synthetic_parts"
os.makedirs("labeled_pointclouds", exist_ok=True)

# Only first 3 for quick test
stl_files = sorted(glob.glob(os.path.join(stl_folder, "*.stl")))

for idx, stl_path in enumerate(stl_files):
    print(f"\nProcessing {idx+1}/{len(stl_files)}: {stl_path}")

    mesh = trimesh.load(stl_path)
    points = mesh.sample(4096)  # fewer points = faster

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30)
    )

    normals = np.asarray(pcd.normals)

    # Faster curvature proxy (vectorized approximate)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    curv_proxy = np.zeros(len(points))

    # Sample every 4th point to speed up (still good coverage)
    for i in range(0, len(points), 4):
        [k, idxs, _] = kdtree.search_radius_vector_3d(points[i], radius=2.0)
        if k > 10:
            n_local = normals[idxs[1:]]
            if len(n_local) > 0:
                avg_n = n_local.mean(axis=0)
                avg_n /= np.linalg.norm(avg_n) + 1e-8
                agreement = np.abs(np.dot(n_local, avg_n)).mean()
                curv_proxy[i] = 1.0 - agreement

    # Interpolate to all points (simple nearest)
    for i in range(len(points)):
        if curv_proxy[i] == 0:
            [_, closest_idx, _] = kdtree.search_knn_vector_3d(points[i], 1)
            curv_proxy[i] = curv_proxy[closest_idx[0]]

    boundary_mask = curv_proxy > 0.10  # or 0.08 if still too few red  # slightly lower for better edge detection

    down_mask = normals[:, 2] < -0.70  # stricter
    hole_mask = down_mask & (~boundary_mask)

    colors = np.full((len(points), 3), [0.0, 0.9, 0.0])  # green body
    colors[boundary_mask] = [1.0, 0.0, 0.0]              # red boundary
    colors[hole_mask]     = [0.0, 0.0, 1.0]              # blue hole

    pcd.colors = o3d.utility.Vector3dVector(colors)

    ply_path = os.path.join("labeled_pointclouds", f"part_{idx:03d}.ply")
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Saved: {ply_path}")

    o3d.visualization.draw_geometries([pcd], window_name=f"Part {idx:03d}")