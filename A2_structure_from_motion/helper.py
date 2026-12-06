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

def render_incremental_structure(reconstructor, K, save_path=None):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    pts3d = reconstructor.structure
    ax.scatter(pts3d[:,0], pts3d[:,1], pts3d[:,2], c='g', s=1, alpha=0.5)

    K_inv = np.linalg.inv(K)
    cam_centers = []

    for fid, P in reconstructor.camera_matrices.items():
        Rt = K_inv @ P
        R = Rt[:, :3]
        t = Rt[:, 3]
        C = -R.T @ t
        cam_centers.append(C)

        forward = R.T @ np.array([0,0,1])

        ax.scatter(C[0],C[1],C[2],c='r',s=100,marker='^')
        ax.text(C[0],C[1],C[2],f'Cam {fid}')
        ax.quiver(C[0],C[1],C[2],forward[0],forward[1],forward[2],
                  length=10.0,color='r',arrow_length_ratio=0.2)

    all_coords = np.vstack((pts3d, np.array(cam_centers)))
    p_low, p_high = np.percentile(all_coords,(2,98),axis=0)
    span = p_high - p_low
    bounds_min = p_low - 0.1 * span
    bounds_max = p_high + 0.1 * span

    ax.set_xlim(bounds_min[0],bounds_max[0])
    ax.set_ylim(bounds_min[1],bounds_max[1])
    ax.set_zlim(bounds_min[2],bounds_max[2])

    ax.set_title(f"Incremental SfM Map\n{len(pts3d)} Points | {len(reconstructor.camera_matrices)} Cameras")
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=-70, azim=-90)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path,dpi=300)

    plt.show()


def run_custom_pipeline_and_log(sequence_name, video_path, gt_path,
                                output_dir, K,
                                feature_manager,
                                pose_solver,
                                frame_skip=30,
                                init_frame=0):          

    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, f"{sequence_name}_custom_map.pkl")
    if os.path.exists(cache_path):
        print(f"Found saved Custom Map for {sequence_name}! Loading instantly from disk...")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    csv_path = os.path.join(output_dir,"pipeline_metrics.csv")

    if not os.path.exists(csv_path):
        with open(csv_path,'w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Sequence","Pipeline","Total_Cameras",
                             "Map_Density_Pts","Reproj_Error_px","Chamfer_Distance"])

    print(f"\nStarting Custom Pipeline: {sequence_name} (init_frame={init_frame})")

    reconstructor = IncrementalReconstructor()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)         
    _,img1 = cap.read()
    kp1,des1 = feature_manager.process_frame(init_frame, img1)  

    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame + frame_skip)  
    _,img2 = cap.read()
    kp2,des2 = feature_manager.process_frame(init_frame + frame_skip, img2) 

    pts1,pts2,des1_valid,des2_valid,_ = feature_manager.match_pair(
        init_frame, init_frame + frame_skip              
    )
    F,mask = cv2.findFundamentalMat(pts1,pts2,cv2.FM_RANSAC,1.0,0.99)

    pts1_in = pts1[mask.ravel()==1]
    pts2_in = pts2[mask.ravel()==1]
    des1_in = des1_valid[mask.ravel()==1]

    E = K.T @ F @ K
    _,R,t,mask_pose = cv2.recoverPose(E,pts1_in,pts2_in,K)

    P1 = K @ np.hstack((np.eye(3),np.zeros((3,1))))
    P2 = K @ np.hstack((R,t))

    pts1_rec = pts1_in[mask_pose.ravel()==255]
    pts2_rec = pts2_in[mask_pose.ravel()==255]
    des1_rec = des1_in[mask_pose.ravel()==255]

    print(f"Init: {len(pts1_rec)} points after cheirality")

    X_init = pose_solver.triangulate_points(P1,P2,pts1_rec,pts2_rec)
    X_refined = pose_solver.optimize_points(X_init,P1,P2,pts1_rec,pts2_rec)

    reconstructor.bootstrap_map(
        init_frame, init_frame + frame_skip,             
        P1, P2, X_refined, des1_rec, pts1_rec, pts2_rec
    )
    frames_to_evict = [f for f in list(feature_manager.frames.keys())
                       if f != init_frame + frame_skip]
    for f in frames_to_evict:
        feature_manager.frames.pop(f, None)
        
    prev_frame = init_frame + frame_skip               
    frames_to_process = list(range(
        init_frame + frame_skip*2, total_frames, frame_skip  
    ))

    for curr_frame in tqdm(frames_to_process,desc="Registering Frames"):
        cap.set(cv2.CAP_PROP_POS_FRAMES,curr_frame)
        ret,img = cap.read()
        if not ret: break

        kp,des = feature_manager.process_frame(curr_frame,img)
        success,used_indices = reconstructor.localize_frame(curr_frame,kp,des,K)

        if success:
            reconstructor.grow_map(prev_frame,curr_frame,K,
                                   feature_manager,pose_solver,used_indices)
            prev_frame = curr_frame
        frames_to_evict = [f for f in list(feature_manager.frames.keys())
                           if f != prev_frame and f != curr_frame]
        for f in frames_to_evict:
            feature_manager.frames.pop(f, None)

    cap.release()

    ba = BundleAdjuster()
    _,final_error = ba.optimize(reconstructor,K,verbose=0)

    plydata = PlyData.read(gt_path)
    gt_points = np.vstack((plydata['vertex']['x'],
                           plydata['vertex']['y'],
                           plydata['vertex']['z'])).T
    gt_sub = gt_points[::10]

    def normalize_cloud(cloud):
        centered = cloud - np.median(cloud, axis=0)
        scale = np.percentile(np.linalg.norm(centered, axis=1), 98)
        return centered / (scale + 1e-8)

    recon_points = reconstructor.structure.copy()
    median_center = np.median(recon_points,axis=0)
    distances = np.linalg.norm(recon_points-median_center,axis=1)
    recon_clean = recon_points[distances < np.percentile(distances,95)]

    gt_norm = normalize_cloud(gt_sub)
    recon_norm = normalize_cloud(recon_clean)

    tree_gt = KDTree(gt_norm)
    tree_recon = KDTree(recon_norm)

    dist_r2g,_ = tree_gt.query(recon_norm,workers=-1)
    dist_g2r,_ = tree_recon.query(gt_norm,workers=-1)

    chamfer_dist = np.mean(dist_r2g) + np.mean(dist_g2r)

    num_cameras = len(reconstructor.camera_matrices)
    map_density = len(reconstructor.structure)

    with open(csv_path,'a',newline='') as f:
        writer = csv.writer(f)
        writer.writerow([sequence_name,"Custom",num_cameras,
                         map_density,round(final_error,4),round(chamfer_dist,4)])

    fig = plt.figure(figsize=(15,7))
    ax1 = fig.add_subplot(121,projection='3d')
    ax1.scatter(gt_norm[:,0],gt_norm[:,1],gt_norm[:,2],c='gray',s=0.5,alpha=0.5)
    ax1.set_title(f"{sequence_name} Ground Truth")
    ax1.view_init(elev=-70,azim=-90)

    ax2 = fig.add_subplot(122,projection='3d')
    ax2.scatter(recon_norm[:,0],recon_norm[:,1],recon_norm[:,2],c='g',s=0.5,alpha=0.5)
    ax2.set_title(f"{sequence_name} Custom Map (Chamfer: {chamfer_dist:.4f})")
    ax2.view_init(elev=-70,azim=-90)

    plot_path = os.path.join(output_dir,f"{sequence_name}_custom_plot.png")
    plt.savefig(plot_path)
    plt.close()

    print("Saving Custom Map to disk...")
    if hasattr(reconstructor, 'flann'):
        reconstructor.flann = None

    with open(cache_path, 'wb') as f:
        pickle.dump(reconstructor, f)

    print(f"\nSuccessfully finished Custom Pipeline for {sequence_name}!")
    return reconstructor


def plot_trajectory_comparison(custom_reconstructor,colmap_recon,K,sequence_name,output_dir):

    custom_centers=[]
    K_inv=np.linalg.inv(K)

    for fid in sorted(custom_reconstructor.camera_matrices.keys()):
        P=custom_reconstructor.camera_matrices[fid]
        Rt=K_inv@P
        R=Rt[:,:3]
        t=Rt[:,3]
        C=-R.T@t
        custom_centers.append(C)

    custom_centers=np.array(custom_centers)

    colmap_centers=[]
    sorted_images=sorted(colmap_recon.images.values(),key=lambda img:img.name)

    for img in sorted_images:
        C=img.projection_center()
        colmap_centers.append(C)

    colmap_centers=np.array(colmap_centers)

    def normalize_traj(centers):
        if len(centers)==0:return centers
        centered=centers-np.mean(centers,axis=0)
        scale=np.max(np.linalg.norm(centered,axis=1))
        return centered/scale

    custom_norm=normalize_traj(custom_centers)
    colmap_norm=normalize_traj(colmap_centers)

    fig=plt.figure(figsize=(10,8))
    ax=fig.add_subplot(111,projection='3d')

    if len(custom_norm)>0:
        ax.plot(custom_norm[:,0],custom_norm[:,1],custom_norm[:,2],
                label='Custom',color='green',marker='o',markersize=4,linewidth=2)

    if len(colmap_norm)>0:
        ax.plot(colmap_norm[:,0],colmap_norm[:,1],colmap_norm[:,2],
                label='COLMAP',color='blue',marker='s',markersize=4,linewidth=2)

    ax.set_title(f'{sequence_name} Camera Trajectory')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.view_init(elev=20,azim=45)

    plot_path=os.path.join(output_dir,f"{sequence_name}_trajectory_comparison.png")
    plt.savefig(plot_path)
    plt.show()


def run_task6_localization(sequence_name,video_path,mode,localizer,map_data,K,frame_skip=15):

    cap=cv2.VideoCapture(video_path)
    total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process=list(range(0,total_frames,frame_skip))

    tracked_poses={}
    errors=[]
    inlier_ratios=[]
    failure_count=0

    for curr_frame in tqdm(frames_to_process,desc=f"Localizing {mode}"):

        cap.set(cv2.CAP_PROP_POS_FRAMES,curr_frame)
        ret,img=cap.read()
        if not ret: break

        if mode=='custom':
                success,P,err,inliers,matches=localizer.localize_custom_map(img,map_data)
        else:
            success,P,err,inliers,matches=localizer.localize_colmap_map(img,map_data,K)

        if success:
            tracked_poses[curr_frame]=P
            errors.append(err)
            ratio=inliers/matches if matches>0 else 0
            inlier_ratios.append(ratio)
        else:
            failure_count+=1

    cap.release()

    total_processed=len(tracked_poses)+failure_count
    fail_rate=(failure_count/total_processed*100) if total_processed>0 else 0
    mean_err,std_err=(np.mean(errors),np.std(errors)) if errors else (0,0)
    mean_ratio=np.mean(inlier_ratios) if inlier_ratios else 0

    print(f"{len(tracked_poses)} tracked, {failure_count} failed ({fail_rate:.1f}%)")
    print(f"Mean Reprojection Error: {mean_err:.4f} ± {std_err:.4f}")
    print(f"Mean Inlier Ratio: {mean_ratio:.4f}")

    return tracked_poses,errors,inlier_ratios,fail_rate,mean_err,std_err




def get_colmap_map_data(db_path, recon, min_tracks=3, max_error=2.0):
    print("Extracting descriptors from COLMAP database...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT image_id, rows, cols, data FROM descriptors")
    db_descriptors = {}
    for row in cursor.fetchall():
        img_id, rows, cols, data = row
        if data is not None:
            raw = np.frombuffer(data, dtype=np.uint8).reshape(rows, 128)
            desc_f = raw.astype(np.float32)
            desc_f /= (np.linalg.norm(desc_f, axis=1, keepdims=True) + 1e-7)
            db_descriptors[img_id] = desc_f

    conn.close()

    points_3d  = []
    descriptors = []

    for pt3d in recon.points3D.values():
        if len(pt3d.track.elements) < min_tracks or pt3d.error >= max_error:
            continue

        pt_descs = []
        for track_el in pt3d.track.elements:
            img_id = track_el.image_id
            kp_idx = track_el.point2D_idx
            if (img_id in db_descriptors and
                    kp_idx < db_descriptors[img_id].shape[0]):
                pt_descs.append(db_descriptors[img_id][kp_idx])

        if len(pt_descs) == 0:
            continue

        pt_descs  = np.array(pt_descs, dtype=np.float32)
        mean_desc = pt_descs.mean(axis=0)
        dists     = np.linalg.norm(pt_descs - mean_desc, axis=1)
        best_desc = pt_descs[np.argmin(dists)]

        descriptors.append(best_desc)
        points_3d.append(pt3d.xyz)

    points_3d   = np.array(points_3d,   dtype=np.float32)
    descriptors = np.ascontiguousarray(
        np.array(descriptors, dtype=np.float32)
    )

    print(f"Map: {len(points_3d)} points kept "
          f"(total={len(recon.points3D)}, "
          f"min_tracks>={min_tracks}, max_error<{max_error})")
    return descriptors, points_3d


def plot_task6_deliverables(errors, ratios, map_poses_A, track_poses_B, pts3d, K, mode, sequence_name, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(errors, color='red')
    ax1.axhline(np.mean(errors), color='black', linestyle='--')
    ax1.set_title(f'{sequence_name} ({mode}) Error')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('px')
    ax1.grid(True)

    ax2.plot(ratios, color='blue')
    ax2.axhline(np.mean(ratios), color='black', linestyle='--')
    ax2.set_title(f'{sequence_name} ({mode}) Inlier Ratio')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Ratio')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{sequence_name}_{mode}_task6_metrics.png"))
    plt.show()

 
    K_inv = np.linalg.inv(K)

    def extract_centers(poses):
        centers = []
        for P in poses.values():
            Rt = K_inv @ P
            R  = Rt[:, :3]
            t  = Rt[:, 3]
            C  = -R.T @ t
            centers.append(C)
        return np.array(centers)

    centers_A = extract_centers(map_poses_A)
    centers_B = extract_centers(track_poses_B)

    def filter_outliers(centers, pct=95):
        """Remove outlier camera centers beyond percentile distance from median."""
        if len(centers) == 0:
            return centers
        dists = np.linalg.norm(centers - np.median(centers, axis=0), axis=1)
        return centers[dists < np.percentile(dists, pct)]

    centers_A_clean = filter_outliers(centers_A, pct=95)
    centers_B_clean = filter_outliers(centers_B, pct=95)

    all_centers = np.vstack([centers_A_clean, centers_B_clean])
    center_origin = np.median(centers_A_clean, axis=0)
    scale = np.percentile(
        np.linalg.norm(centers_A_clean - center_origin, axis=1), 90
    )
    scale = max(scale, 1e-6)

    A_norm = (centers_A_clean - center_origin) / scale
    B_norm = (centers_B_clean - center_origin) / scale

    pts_centered = pts3d - center_origin
    pts_scaled   = pts_centered / scale
    pt_dists     = np.linalg.norm(pts_scaled, axis=1)

    pts_inrange  = pts_scaled[pt_dists < 3.0]
    pts_sub      = pts_inrange[::10] if len(pts_inrange) > 1000 else pts_inrange

    fig = plt.figure(figsize=(12, 8))
    ax  = fig.add_subplot(111, projection='3d')


    if len(pts_sub) > 0:
        ax.scatter(pts_sub[:, 0], pts_sub[:, 1], pts_sub[:, 2],
                   c='gray', s=0.3, alpha=0.1, zorder=1)


    ax.plot(A_norm[:, 0], A_norm[:, 1], A_norm[:, 2],
            c='blue', linewidth=1.5, label='Split A', zorder=3)
    ax.scatter(A_norm[0, 0], A_norm[0, 1], A_norm[0, 2],
               c='blue', s=60, marker='o', zorder=4) 

    ax.plot(B_norm[:, 0], B_norm[:, 1], B_norm[:, 2],
            c='red', linewidth=1.5, label='Split B', zorder=3)
    ax.scatter(B_norm[0, 0], B_norm[0, 1], B_norm[0, 2],
               c='red', s=60, marker='o', zorder=4)  

    all_traj = np.vstack([A_norm, B_norm])
    pad = 0.3
    ax.set_xlim(all_traj[:, 0].min() - pad, all_traj[:, 0].max() + pad)
    ax.set_ylim(all_traj[:, 1].min() - pad, all_traj[:, 1].max() + pad)
    ax.set_zlim(all_traj[:, 2].min() - pad, all_traj[:, 2].max() + pad)

    ax.set_title(f'{sequence_name} ({mode}) Trajectory')
    ax.set_xlabel('X (normalized)')
    ax.set_ylabel('Y (normalized)')
    ax.set_zlabel('Z (normalized)')
    ax.legend()
    ax.view_init(elev=-70, azim=-90)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{sequence_name}_{mode}_task6_trajectory.png"),
                dpi=150)
    plt.show()