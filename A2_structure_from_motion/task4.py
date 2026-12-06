import numpy as np
import cv2
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares

class BundleAdjuster:

    def build_ba_problem(self, reconstructor, K):

        num_cameras = len(reconstructor.camera_matrices)
        camera_params = np.empty((num_cameras, 6))

        K_inv = np.linalg.inv(K)

        for frame_id, cam_idx in reconstructor.frame_cam_map.items():

            P = reconstructor.camera_matrices[frame_id]
            Rt = K_inv @ P

            rvec, _ = cv2.Rodrigues(Rt[:, :3])
            tvec = Rt[:, 3]

            camera_params[cam_idx] = np.hstack((rvec.ravel(), tvec.ravel()))

        points_3d = reconstructor.structure.copy()

        camera_indices = np.array(reconstructor.obs_cam_idx, dtype=int)
        point_indices = np.array(reconstructor.obs_pt_idx, dtype=int)
        points_2d = np.array(reconstructor.obs_points2d, dtype=np.float64)

        return camera_params, points_3d, camera_indices, point_indices, points_2d


    def _bundle_adjustment_sparsity(self, num_cameras, num_points, camera_indices, point_indices):

        m = camera_indices.size * 2
        n = num_cameras * 6 + num_points * 3

        A = lil_matrix((m, n), dtype=int)

        i = np.arange(camera_indices.size)

        for s in range(6):
            A[2 * i, camera_indices * 6 + s] = 1
            A[2 * i + 1, camera_indices * 6 + s] = 1

        for s in range(3):
            A[2 * i, num_cameras * 6 + point_indices * 3 + s] = 1
            A[2 * i + 1, num_cameras * 6 + point_indices * 3 + s] = 1

        return A


    def _ba_residuals(self, params, num_cameras, num_points,
                      camera_indices, point_indices, points_2d, K):

        camera_params = params[:num_cameras * 6].reshape((num_cameras, 6))
        points_3d = params[num_cameras * 6:].reshape((num_points, 3))

        residuals = np.zeros_like(points_2d)

        for cam_id in range(num_cameras):

            mask = (camera_indices == cam_id)
            if not np.any(mask):
                continue

            pts3d_idx = point_indices[mask]
            pts3d = points_3d[pts3d_idx]

            rvec = camera_params[cam_id, :3]
            tvec = camera_params[cam_id, 3:]

            proj, _ = cv2.projectPoints(pts3d, rvec, tvec, K, None)
            proj = proj.reshape(-1, 2)

            residuals[mask] = proj - points_2d[mask]

        return residuals.ravel()


    def optimize(self, reconstructor, K, verbose=2):

        camera_params, points_3d, camera_indices, point_indices, points_2d = \
            self.build_ba_problem(reconstructor, K)

        num_cameras = camera_params.shape[0]
        num_points = points_3d.shape[0]

        initial_residuals = self._ba_residuals(
            np.hstack((camera_params.ravel(), points_3d.ravel())),
            num_cameras, num_points,
            camera_indices, point_indices,
            points_2d, K
        )

        initial_error = np.mean(
            np.linalg.norm(initial_residuals.reshape(-1, 2), axis=1)
        )

        A = self._bundle_adjustment_sparsity(
            num_cameras, num_points, camera_indices, point_indices
        )

        x0 = np.hstack((camera_params.ravel(), points_3d.ravel()))

        res = least_squares(
            self._ba_residuals,
            x0,
            jac_sparsity=A,
            verbose=verbose,
            x_scale='jac',
            method='trf',
            ftol=1e-4,
            xtol=1e-4,
            gtol=1e-4,
            args=(num_cameras, num_points,
                  camera_indices, point_indices,
                  points_2d, K)
        )

        final_error = np.mean(
            np.linalg.norm(res.fun.reshape(-1, 2), axis=1)
        )

        opt_camera_params = res.x[:num_cameras * 6].reshape((num_cameras, 6))
        opt_points_3d = res.x[num_cameras * 6:].reshape((num_points, 3))

        reconstructor.structure = opt_points_3d

        for frame_id, cam_idx in reconstructor.frame_cam_map.items():

            rvec = opt_camera_params[cam_idx, :3]
            tvec = opt_camera_params[cam_idx, 3:].reshape(3, 1)

            R, _ = cv2.Rodrigues(rvec)

            reconstructor.camera_matrices[frame_id] = K @ np.hstack((R, tvec))

        return initial_error, final_error