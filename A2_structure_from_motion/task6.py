import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import csv
import sqlite3
import tempfile
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import KDTree
from plyfile import PlyData
from tqdm.notebook import tqdm
import pickle
import pycolmap
from PIL import Image as PILImage
from task1 import *
from task2 import *
from task3 import *
from task4 import *


def opencv_sift_to_rootsift(des):

    des = np.float32(des).copy()
    l1_norms = np.sum(np.abs(des), axis=1, keepdims=True)
    des /= (l1_norms + 1e-7)
    des = np.sqrt(des)
    l2_norms = np.linalg.norm(des, axis=1, keepdims=True)
    des /= (l2_norms + 1e-7)
    return np.ascontiguousarray(des, dtype=np.float32)

def extract_colmap_features(img_bgr, K):
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        PILImage.fromarray(
            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ).save(str(tmpdir / "query.jpg"))

        db_path = str(tmpdir / "tmp.db")

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model  = "PINHOLE"
        reader_opts.camera_params = f"{fx},{fy},{cx},{cy}"

        extract_opts = pycolmap.FeatureExtractionOptions()
        extract_opts.sift.max_num_features = 8192
        extract_opts.use_gpu = False

        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        old_stdout = os.dup(1)
        os.dup2(devnull_fd, 2)
        os.dup2(devnull_fd, 1)
        try:
            pycolmap.extract_features(
                database_path=db_path,
                image_path=str(tmpdir),
                image_names=["query.jpg"],
                camera_mode=pycolmap.CameraMode.SINGLE,
                reader_options=reader_opts,
                extraction_options=extract_opts,
            )
        finally:
            os.dup2(old_stderr, 2)
            os.dup2(old_stdout, 1)
            os.close(old_stderr)
            os.close(old_stdout)
            os.close(devnull_fd)

        conn   = sqlite3.connect(db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=1")
        row = cursor.fetchone()
        if row is None or row[2] is None:
            conn.close()
            return None, None
        pts2d = np.frombuffer(
            row[2], dtype=np.float32
        ).reshape(row[0], row[1])[:, :2].copy()

        cursor.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=1")
        row = cursor.fetchone()
        if row is None or row[2] is None:
            conn.close()
            return None, None
        desc_raw = np.frombuffer(
            row[2], dtype=np.uint8
        ).reshape(row[0], 128)
        conn.close()

    descs  = desc_raw.astype(np.float32)
    descs /= (np.linalg.norm(descs, axis=1, keepdims=True) + 1e-7)
    return pts2d, np.ascontiguousarray(descs, dtype=np.float32)

class CameraLocalizer:
    def __init__(self, K):
        self.K = K
        self.sift = cv2.SIFT_create(nfeatures=2000)

    def localize_custom_map(self, img, mapper):
        kp, des = self.sift.detectAndCompute(img, None)
        if des is None or len(kp) < 2: 
            return False, None, 0.0, 0, 0
            
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        map_descriptors = np.ascontiguousarray(mapper.structure_des, dtype=np.float32)
        query_descriptors = np.ascontiguousarray(des, dtype=np.float32)
        
        knn_matches = matcher.knnMatch(query_descriptors, map_descriptors, k=2)

        good_matches = []
        for m, n in knn_matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        total_matches = len(good_matches)
        if total_matches < 6:
            return False, None, 0.0, 0, total_matches

        pts2d = np.float32([kp[m.queryIdx].pt for m in good_matches])
        
        pts3d = np.float32([mapper.structure[m.trainIdx] for m in good_matches]) 
        
        success, rvec_init, tvec_init, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, self.K, None, flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=8.0, iterationsCount=1000
        )

        if not success or inliers is None or len(inliers) < 6:
            return False, None, 0.0, 0, total_matches

        inlier_pts3d = pts3d[inliers.ravel()]
        inlier_pts2d = pts2d[inliers.ravel()]
        num_inliers = len(inliers)
        
        def _pose_residuals(params):
            r = params[:3]
            t = params[3:]
            proj_2d, _ = cv2.projectPoints(inlier_pts3d, r, t, self.K, None)
            return (proj_2d.reshape(-1, 2) - inlier_pts2d).ravel()

        initial_params = np.hstack((rvec_init.ravel(), tvec_init.ravel()))
        res = least_squares(_pose_residuals, initial_params, method='lm', max_nfev=100)

        rvec_opt = res.x[:3]
        tvec_opt = res.x[3:].reshape(3, 1)
        R_opt, _ = cv2.Rodrigues(rvec_opt)
        
        P_new = self.K @ np.hstack((R_opt, tvec_opt))

        final_residuals = _pose_residuals(res.x).reshape(-1, 2)
        mean_error = np.mean(np.linalg.norm(final_residuals, axis=1))

        return True, P_new, mean_error, num_inliers, total_matches

    def localize_colmap_map(self, img, map_data, K):
        map_descriptors, points_3d = map_data
        pts2d_raw, query_descs = extract_colmap_features(img, K)
        if query_descs is None or len(pts2d_raw) < 6:
            return False, None, 0.0, 0, 0

        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5),
            dict(checks=128)
        )
        knn_matches = matcher.knnMatch(query_descs, map_descriptors, k=2)

        pts2d, pts3d = [], []
        for m, n in knn_matches:
            if m.distance < 0.75 * n.distance:
                pts2d.append(pts2d_raw[m.queryIdx])
                pts3d.append(points_3d[m.trainIdx])

        total_matches = len(pts2d)
        if total_matches < 6:
            return False, None, 0.0, 0, total_matches

        pts2d = np.float32(pts2d)
        pts3d = np.float32(pts3d)

        success, rvec_init, tvec_init, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, K, None,
            flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=4.0,
            iterationsCount=2000
        )

        if not success or inliers is None or len(inliers) < 6:
            return False, None, 0.0, 0, total_matches

        inlier_pts3d = pts3d[inliers.ravel()]
        inlier_pts2d = pts2d[inliers.ravel()]
        num_inliers  = len(inliers)

        def _pose_residuals(params):
            proj, _ = cv2.projectPoints(
                inlier_pts3d, params[:3], params[3:], K, None
            )
            return (proj.reshape(-1, 2) - inlier_pts2d).ravel()

        res = least_squares(
            _pose_residuals,
            np.hstack((rvec_init.ravel(), tvec_init.ravel())),
            method='lm', max_nfev=100
        )

        R_opt, _ = cv2.Rodrigues(res.x[:3])
        P_new = K @ np.hstack((R_opt, res.x[3:].reshape(3, 1)))
        mean_error = np.mean(np.linalg.norm(
            _pose_residuals(res.x).reshape(-1, 2), axis=1
        ))

        return True, P_new, mean_error, num_inliers, total_matches