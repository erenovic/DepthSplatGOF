
            # Generate a 3D grid of points between (-1, -1, -1) and (1, 1, 1)
            import matplotlib.pyplot as plt

            resolution = 50  # Number of points along each axis
            x = torch.linspace(-1, 1, resolution)
            y = torch.linspace(-1, 1, resolution)
            z = torch.linspace(-1, 1, resolution)
            X, Y, Z = torch.meshgrid(x, y, z)
            grid_points = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)  # [num_points, 3]

            # Convert to homogeneous coordinates
            grid_points_hom = torch.cat([grid_points, torch.ones(grid_points.shape[0], 1)], dim=1).T  # [4, num_points]

            # Project the grid points using proj_batch
            proj_grid = proj_batch.detach().cpu() @ grid_points_hom  # [n_views, 3, num_points]
            proj_x, proj_y, proj_z = proj_grid[:, 0], proj_grid[:, 1], proj_grid[:, 2]
            proj_x = proj_x / proj_z
            proj_y = proj_y / proj_z

            # Filter visible points
            mask = (proj_x.abs() <= 1) & (proj_y.abs() <= 1) & (proj_z > 0)  # [n_views, num_points]
            visible_points = grid_points[mask.any(dim=0)]  # Keep points visible in any view

            # Extract camera positions from extrinsics
            camera_positions = extrinsics[:, :, :3, 3]  # Extract translation vectors
            camera_positions = camera_positions.view(-1, 3).detach().cpu()  # Reshape to [n_cameras, 3]

            # Plot the 3D volume with Matplotlib
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(visible_points[:, 0], visible_points[:, 1], visible_points[:, 2], s=1, c='blue', label='Visible')
            ax.scatter(grid_points[:, 0], grid_points[:, 1], grid_points[:, 2], s=1, c='gray', alpha=0.1, label='Full Volume')
            ax.scatter(camera_positions[:, 0], camera_positions[:, 1], camera_positions[:, 2], c='red', s=50, label='Camera Positions')  # Add camera positions
            ax.set_title("Visible vs Full 3D Volume")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.legend()
            plt.savefig("3d_volume.png")

            breakpoint()