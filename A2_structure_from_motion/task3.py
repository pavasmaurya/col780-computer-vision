import numpy as np
import cv2
from scipy.optimize import least_squares

class IncrementalReconstructor:
    def __init__(self):
        self.camera_matrices = {}
        self.structure = np.empty((0, 3))
        self.structure_des = np.empty((0, 128), dtype=np.float32)
        
        self.obs_cam_idx = []
        self.obs_pt_idx = []
        self.obs_points2d = []
        self.frame_cam_map = {}

    def bootstrap_map(self, frame_a, frame_b, P_a, P_b, X_init, desc_init, pts_a, pts_b):
        self.camera_matrices[frame_a] = P_a
        self.camera_matrices[frame_b] = P_b

        self.structure = X_init
        self.structure_des = desc_init

        self.frame_cam_map[frame_a] = 0
        self.frame_cam_map[frame_b] = 1

        n_pts = len(X_init)
        self.obs_cam_idx.extend([0, 1] * n_pts)
        self.obs_pt_idx.extend(np.repeat(np.arange(n_pts), 2))
        
        pts_combined = np.empty((n_pts * 2, 2))
        pts_combined[0::2] = pts_a
        pts_combined[1::2] = pts_b
        self.obs_points2d.extend(pts_combined)

    def localize_frame(self, frame_id, keypoints, descriptors, K):
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        if len(self.structure_des) < 2:
            return False, []
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        descriptors = np.float32(descriptors)
        self.structure_des = np.float32(self.structure_des)

        knn = flann.knnMatch(descriptors, self.structure_des, k=2)

        matches = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]

        if len(matches) < 6:
            return False, None

        pts2d = np.float32([keypoints[m.queryIdx].pt for m in matches])
        pts3d = np.float32([self.structure[m.trainIdx] for m in matches])

        used_2d = {m.queryIdx for m in matches}

        ok, rvec0, tvec0, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, K, None,
            flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=8.0,
            iterationsCount=1000
        )

        if not ok or inliers is None or len(inliers) < 6:
            return False, None
            
        if rvec0 is None or tvec0 is None or np.isnan(rvec0).any() or np.isnan(tvec0).any():
            return False, None

        pts3d_in = pts3d[inliers.ravel()]
        pts2d_in = pts2d[inliers.ravel()]

        def pose_residual(x):
            r, t = x[:3], x[3:]
            proj, _ = cv2.projectPoints(pts3d_in, r, t, K, None)
            return (proj.reshape(-1, 2) - pts2d_in).ravel()

        x0 = np.hstack((rvec0.ravel(), tvec0.ravel()))
        sol = least_squares(pose_residual, x0, method='lm', max_nfev=100)

        r_opt, t_opt = sol.x[:3], sol.x[3:].reshape(3, 1)
        R_opt, _ = cv2.Rodrigues(r_opt)

        self.camera_matrices[frame_id] = K @ np.hstack((R_opt, t_opt))
        
        cam_idx = len(self.frame_cam_map)
        self.frame_cam_map[frame_id] = cam_idx

        inlier_indices = inliers.ravel()
        n_inliers = len(inlier_indices)
        
        self.obs_cam_idx.extend([cam_idx] * n_inliers)
        self.obs_pt_idx.extend([matches[i].trainIdx for i in inlier_indices])
        self.obs_points2d.extend([keypoints[matches[i].queryIdx].pt for i in inlier_indices])

        return True, used_2d

    def grow_map(self, prev_frame, new_frame, K, feature_module, pose_module, used_2d, max_err=5.0):
        pts_a, pts_b, des_a, des_b, matches = feature_module.match_pair(prev_frame, new_frame)

        new_ids = [i for i, m in enumerate(matches) if m.trainIdx not in used_2d]
        if not new_ids: return 0

        pts_a_new = pts_a[new_ids]
        pts_b_new = pts_b[new_ids]
        des_new = des_b[new_ids]

        P_a = self.camera_matrices[prev_frame]
        P_b = self.camera_matrices[new_frame]

        X_new = pose_module.triangulate_points(P_a, P_b, pts_a_new, pts_b_new)

        if hasattr(pose_module, 'optimize_points'):
            X_new = pose_module.optimize_points(X_new, P_a, P_b, pts_a_new, pts_b_new, iters=10)

        K_inv = np.linalg.inv(K)
        R_a, t_a = K_inv @ P_a[:, :3], K_inv @ P_a[:, 3:]
        R_b, t_b = K_inv @ P_b[:, :3], K_inv @ P_b[:, 3:]

        Z_a = (R_a @ X_new.T + t_a)[2, :]
        Z_b = (R_b @ X_new.T + t_b)[2, :]
        mask = (Z_a > 0) & (Z_b > 0)

        X_new = X_new[mask]
        pts_a_new = pts_a_new[mask]
        pts_b_new = pts_b_new[mask]
        des_new = des_new[mask]

        if len(X_new) == 0: return 0

        proj_a, _ = cv2.projectPoints(X_new, R_a, t_a, K, None)
        err_a = np.linalg.norm(proj_a.reshape(-1, 2) - pts_a_new, axis=1)

        proj_b, _ = cv2.projectPoints(X_new, R_b, t_b, K, None)
        err_b = np.linalg.norm(proj_b.reshape(-1, 2) - pts_b_new, axis=1)

        err_mask = ((err_a + err_b) / 2.0) < max_err

        valid_X = X_new[err_mask]
        valid_des = des_new[err_mask]
        valid_pts_a = pts_a_new[err_mask]
        valid_pts_b = pts_b_new[err_mask]

        n_valid = len(valid_X)
        if n_valid == 0: return 0

        start_idx = len(self.structure)
        cam_prev = self.frame_cam_map[prev_frame]
        cam_new = self.frame_cam_map[new_frame]

        self.obs_cam_idx.extend([cam_prev, cam_new] * n_valid)
        self.obs_pt_idx.extend(np.repeat(np.arange(start_idx, start_idx + n_valid), 2))
        
        pts_combined = np.empty((n_valid * 2, 2))
        pts_combined[0::2] = valid_pts_a
        pts_combined[1::2] = valid_pts_b
        self.obs_points2d.extend(pts_combined)

        self.structure = np.vstack((self.structure, valid_X))
        self.structure_des = np.vstack((self.structure_des, valid_des))

        return n_valid