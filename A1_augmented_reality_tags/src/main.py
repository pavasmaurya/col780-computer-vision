import cv2 # OpenCV - Only for video capture and display
import argparse
from task3 import *
import numpy as np 
from detection_helper import *
import cv2
import matplotlib.pyplot as plt
from quad_detection import *
from tracker import *
from task1 import *
from task2 import *
import os


def draw_tracking_info(frame, objects):
    """
    Visualizes tracking info: Green Box (Fresh), Yellow Box (Coasting).
    """
    vis = frame.copy()
    for obj in objects:
        corners = obj['corners'].astype(np.int32)
        is_missing = obj.get('missing', False)
        color = (0, 255, 255) if is_missing else (0, 255, 0)
        
        cv2.polylines(vis, [corners], True, color, 3)
        cv2.circle(vis, tuple(corners[0]), 8, (0, 0, 255), -1)
        
        tid = obj.get('track_id', '?')
        tag_id = obj.get('id', '?')
        rot = obj.get('orientation', 0)
        
        text = f"TID:{tid} | ID:{tag_id} | Rot:{rot}"
        cx, cy = int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1]))
        
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(vis, (cx - w//2 - 5, cy - h//2 - 5), 
                           (cx + w//2 + 5, cy + h//2 + 5), (0,0,0), -1)
        cv2.putText(vis, text, (cx - w//2, cy + h//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return vis


def load_intrinsics(file_path):
    try:
        if file_path.endswith('.npz') or file_path.endswith('.npy'):
            data = np.load(file_path)
            if hasattr(data, 'files'): 
                keys = ['mtx', 'K', 'camera_matrix', 'matrix', 'arr_0']
                for k in keys:
                    if k in data:
                        K = data[k]
                        if K.shape == (3, 3): return K
                return None
            else:
                return data if data.shape == (3, 3) else None
        else:
            with open(file_path, 'r') as f:
                content = f.read()
            clean_content = content.replace('[', ' ').replace(']', ' ').replace(',', ' ')
            clean_content = clean_content.replace('np.array', ' ').replace('K =', ' ')
            vals = np.fromstring(clean_content, sep=' ')
            if vals.size == 9: return vals.reshape((3, 3))
    except Exception as e:
        print(f"Error parsing intrinsics file: {e}")
        return None
    return None

def main():
    parser = argparse.ArgumentParser(description="AR Tag Pipeline (Headless)")
    parser.add_argument("--video", type=str, help="Path to video file", default=None)
    parser.add_argument("--template", type=str, help="Path to template image (Task 2)", default=None)
    parser.add_argument("--model", type=str, help="Path to .obj model (Task 3)", default=None)
    parser.add_argument("--intrinsics", type=str, help="Path to intrinsics (.txt or .npz)", default=None)
    parser.add_argument("--output", type=str, help="Path to save output video", default=None)
    
    args = parser.parse_args()

    # --- SETUP ---
    video_source = args.video if args.video else 0
    detector = MultiScaleQuadDetector(scales=[1.0, 0.5], k=1.8, min_component_size=85, nms_dist=30)
    tracker = KalmanTagTracker(max_missing_frames=15, dist_thresh=60)
    
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error opening source: {video_source}")
        return

    ret, frame = cap.read()
    if not ret: return
    h, w = frame.shape[:2]
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # --- LOAD INTRINSICS ---
    K = None
    if args.intrinsics:
        print(f"Loading intrinsics from {args.intrinsics}...")
        K = load_intrinsics(args.intrinsics)
    if K is None:
        print("Using estimated K matrix (FOV 60).")
        K = MathUtils.estimate_K(w, h, fov_deg=60.0)

    # --- CONFIGURE MODE ---
    mode = "Task 1"
    renderer = None
    template_img = None
    default_out_name = "output_default.mp4"
    
    if args.model:
        mode = "Task 3 (3D AR)"
        renderer = ARRenderer(args.model, K, tag_size=8.0)
        default_out_name = "task3_kalman_output.mp4"
    elif args.template:
        mode = "Task 2 (2D Overlay)"
        template_img = cv2.imread(args.template)
        if template_img is None: return print("Error: Template not found.")
        default_out_name = "task2_kalman_output.mp4"
    else:
        mode = "Task 1 (Detection + Tracking)"
        default_out_name = "task1_kalman_output.mp4"

    # --- VIDEO WRITER ---
    save_path = args.output if args.output else f"../output/{default_out_name}"
    out_dir = os.path.dirname(save_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, 30.0, (w, h))
    
    print(f"Running {mode} [HEADLESS MODE].")
    print(f"Saving to {save_path}...")

    frame_count = 0
    curr_frame = frame
    
    while True:
        # 1. RAW DETECTION
        raw_detections = process_frame(curr_frame, detector)
        
        # 2. KALMAN SMOOTHING
        smoothed_objects = tracker.update(raw_detections)
        
        output_frame = curr_frame.copy()

        # 3. RENDER BASED ON MODE
        if args.model:
            for obj in smoothed_objects:
                try:
                    output_frame = renderer.render(output_frame, obj['corners'], obj['orientation'])
                except Exception: pass
        elif args.template:
            for obj in smoothed_objects:
                try:
                    output_frame = overlay_template(output_frame, obj['corners'], template_img, obj['orientation'])
                except Exception: pass
        else:
            output_frame = draw_tracking_info(output_frame, smoothed_objects)

        # 4. SAVE
        out.write(output_frame)
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processing frame {frame_count}/{total_frames}...", end='\r')

        ret, curr_frame = cap.read()
        if not ret: break

    cap.release()
    out.release()
    print(f"\nExecution finished. Video saved to {save_path}")

if __name__ == "__main__":
    main()