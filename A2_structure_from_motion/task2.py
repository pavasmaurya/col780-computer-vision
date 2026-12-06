import numpy as np
import cv2
from scipy.optimize import least_squares

class CameraPoseSolver:
    def __init__(self):
        pass

    def split_essential(self, E):
        U, S, Vt = np.linalg.svd(E)

        if np.linalg.det(U) < 0:
            U = -U
        if np.linalg.det(Vt) < 0:
            Vt = -Vt

        W = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1]
        ])

        R_a = U @ W @ Vt
        R_b = U @ W.T @ Vt

        t_a = U[:, 2].reshape(3, 1)
        t_b = -U[:, 2].reshape(3, 1)

        pose_set = [
            (R_a, t_a),
            (R_a, t_b),
            (R_b, t_a),
            (R_b, t_b)
        ]

        return pose_set

    def triangulate_points(self, P_a, P_b, pts_a, pts_b):
        X4 = cv2.triangulatePoints(P_a, P_b, pts_a.T, pts_b.T)
        X3 = X4[:3, :] / X4[3, :]
        return X3.T

    def choose_valid_pose(self, pose_set, pts_a, pts_b, K):
        P_a = K @ np.hstack((np.eye(3), np.zeros((3, 1))))

        best_R = None
        best_t = None
        best_pts = None
        best_mask = None
        best_count = -1

        pose_statistics = []

        for idx, (R, t) in enumerate(pose_set):
            P_b = K @ np.hstack((R, t))

            X = self.triangulate_points(P_a, P_b, pts_a, pts_b)

            depth_a = X[:, 2]
            X_camB = (R @ X.T + t).T
            depth_b = X_camB[:, 2]

            mask = (depth_a > 0) & (depth_b > 0)
            count = np.sum(mask)

            pose_statistics.append({
                "candidate_id": idx + 1,
                "R": R,
                "t": t,
                "positive_depth_count": int(count)
            })

            if count > best_count:
                best_count = count
                best_R = R
                best_t = t
                best_pts = X[mask]
                best_mask = mask

        return best_R, best_t, best_pts, best_mask, pose_statistics

    def reprojection_error(self, X, P_a, P_b, pts_a, pts_b):
        Xh = np.hstack((X, np.ones((X.shape[0], 1)))).T

        proj1 = P_a @ Xh
        pts1_hat = (proj1[:2] / proj1[2]).T
        err1 = np.linalg.norm(pts1_hat - pts_a, axis=1)

        proj2 = P_b @ Xh
        pts2_hat = (proj2[:2] / proj2[2]).T
        err2 = np.linalg.norm(pts2_hat - pts_b, axis=1)

        return np.mean(err1 + err2) / 2.0

    def _point_residual(self, X_i, P_a, P_b, pt_a, pt_b):
        Xh = np.append(X_i, 1.0)

        y1 = P_a @ Xh
        p1 = y1[:2] / y1[2]

        y2 = P_b @ Xh
        p2 = y2[:2] / y2[2]

        return np.hstack((p1 - pt_a, p2 - pt_b))

    def optimize_points(self, X_init, P_a, P_b, pts_a, pts_b, iters=10):
        X_opt = np.zeros_like(X_init)

        for i in range(len(X_init)):
            result = least_squares(
                self._point_residual,
                X_init[i],
                args=(P_a, P_b, pts_a[i], pts_b[i]),
                method='lm',
                max_nfev=iters,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12
            )

            X_opt[i] = result.x

        return X_opt