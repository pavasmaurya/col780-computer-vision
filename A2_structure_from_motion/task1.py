import cv2
import numpy as np

class SIFTFeatureManager:
    def __init__(self, ratio=0.75,nfeatures=None):
        if nfeatures is not None:
            self.sift = cv2.SIFT_create(nfeatures=int(nfeatures))
        else:
            self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.frames = {}
        self.ratio = ratio

    def process_frame(self, frame_key, img):
        if img.ndim == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img

        keypoints, descriptors = self.sift.detectAndCompute(gray_img, None)
        self.frames[frame_key] = {"kp": keypoints, "desc": descriptors}

        return keypoints, descriptors

    def match_pair(self, key_a, key_b):
        if key_a not in self.frames or key_b not in self.frames:
            raise ValueError("Frames must be processed first.")

        kp_a = self.frames[key_a]["kp"]
        kp_b = self.frames[key_b]["kp"]
        desc_a = self.frames[key_a]["desc"]
        desc_b = self.frames[key_b]["desc"]

        raw_matches = self.bf.knnMatch(desc_a, desc_b, k=2)

        filtered = []
        for first, second in raw_matches:
            if first.distance < self.ratio * second.distance:
                filtered.append(first)

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in filtered])
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in filtered])

        desc_a_sel = np.float32([desc_a[m.queryIdx] for m in filtered])
        desc_b_sel = np.float32([desc_b[m.trainIdx] for m in filtered])

        return pts_a, pts_b, desc_a_sel, desc_b_sel, filtered

    def refine_essential(self, E):
        U, S, Vt = np.linalg.svd(E)

        s = (S[0] + S[1]) / 2.0
        S_fixed = np.diag([s, s, 0.0])

        return U @ S_fixed @ Vt

    def estimate_essential(self, pts_a, pts_b, K):
        F_full, _ = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_8POINT)

        E1_raw = K.T @ F_full @ K
        E1 = self.refine_essential(E1_raw)

        E2_raw, mask = cv2.findEssentialMat(
            pts_a, pts_b, K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )

        E2 = self.refine_essential(E2_raw)

        valid = mask.ravel() == 1
        pts_a_in = pts_a[valid]
        pts_b_in = pts_b[valid]

        return E1, E2, pts_a_in, pts_b_in, valid

    def draw_epipolar(self, img_a, img_b, pts_a, pts_b, E, K):
        K_inv = np.linalg.inv(K)
        F = K_inv.T @ E @ K_inv

        sample_ids = np.linspace(0, len(pts_a) - 1, 10, dtype=int)
        pts_a_sub = np.int32(pts_a[sample_ids])
        pts_b_sub = np.int32(pts_b[sample_ids])

        epilines = cv2.computeCorrespondEpilines(
            pts_a_sub.reshape(-1, 1, 2), 1, F
        ).reshape(-1, 3)

        if img_a.ndim == 2:
            img_a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
        if img_b.ndim == 2:
            img_b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)

        vis_a = img_a.copy()
        vis_b = img_b.copy()

        _, width = vis_b.shape[:2]

        for line, p1, p2 in zip(epilines, pts_a_sub, pts_b_sub):
            color = tuple(np.random.randint(0, 255, 3).tolist())

            x0, y0 = map(int, [0, -line[2] / line[1]])
            x1, y1 = map(int, [width, -(line[2] + line[0] * width) / line[1]])

            vis_b = cv2.line(vis_b, (x0, y0), (x1, y1), color, 20)
            vis_b = cv2.circle(vis_b, tuple(p2), 50, color, -1)
            vis_a = cv2.circle(vis_a, tuple(p1), 50, color, -1)

        return vis_a, vis_b