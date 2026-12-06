import os
import cv2
import sqlite3
import numpy as np
import pycolmap
from scipy.spatial import KDTree


class ColmapSfMRunner:

    def __init__(self, workspace_root):

        self.workspace_root = workspace_root
        self.frames_dir = os.path.join(workspace_root, "images")
        self.database_file = os.path.join(workspace_root, "database.db")
        self.sparse_model_dir = os.path.join(workspace_root, "sparse")

        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.sparse_model_dir, exist_ok=True)


    def sample_video_frames(self, video_path, step=15):

        cap = cv2.VideoCapture(video_path)

        frame_idx = 0
        saved_idx = 0
        width = 0
        height = 0

        while True:

            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx == 0:
                height, width = frame.shape[:2]

            if frame_idx % step == 0:
                out_path = os.path.join(self.frames_dir, f"{saved_idx:04d}.jpg")
                cv2.imwrite(out_path, frame)
                saved_idx += 1

            frame_idx += 1

        cap.release()

        return width, height


    def run_colmap_sfm(self, width, height):

        focal = 0.7 * width

        if not os.path.exists(self.database_file):

            print("Database missing. Running feature extraction...")

            reader_opts = pycolmap.ImageReaderOptions()
            reader_opts.camera_model = "PINHOLE"
            reader_opts.camera_params = f"{focal},{focal},{width/2},{height/2}"

            extract_opts = pycolmap.FeatureExtractionOptions()
            extract_opts.num_threads = 2

            pycolmap.extract_features(
                database_path=self.database_file,
                image_path=self.frames_dir,
                camera_mode=pycolmap.CameraMode.SINGLE,
                camera_model="PINHOLE",
                reader_options=reader_opts,
                extraction_options=extract_opts
            )

        else:
            print("Existing database detected. Skipping extraction.")

        print("Running sequential feature matching...")
        pycolmap.match_sequential(self.database_file)

        print("Running incremental SfM reconstruction...")

        reconstructions = pycolmap.incremental_mapping(
            database_path=self.database_file,
            image_path=self.frames_dir,
            output_path=self.sparse_model_dir
        )

        return reconstructions[0] if reconstructions else None


    def construct_descriptor_tree(self, reconstruction):

        connection = sqlite3.connect(self.database_file)
        cursor = connection.cursor()

        cursor.execute("SELECT image_id, data FROM descriptors")

        descriptor_store = {}

        for img_id, blob in cursor.fetchall():
            desc = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 128)
            descriptor_store[img_id] = desc

        connection.close()

        map_points = []
        map_descriptors = []

        for pid, p3d in reconstruction.points3D.items():

            if len(p3d.track.elements) == 0:
                continue

            elem = p3d.track.elements[0]

            desc = descriptor_store[elem.image_id][elem.point2D_idx]

            map_points.append(p3d.xyz)
            map_descriptors.append(desc)

        map_points = np.asarray(map_points)
        map_descriptors = np.asarray(map_descriptors, dtype=np.float32)

        descriptor_tree = KDTree(map_descriptors)

        return map_points, map_descriptors, descriptor_tree