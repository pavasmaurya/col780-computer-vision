import cv2 # OpenCV
import argparse
from task3 import *
import numpy as np 
from detection_helper import *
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
    parser = argparse.ArgumentParser(description="AR Tag Pipeline (Live Demo Mode)")
    parser.add_argument("--video", type=int, help="Webcam device index", default=0)
    parser.add_argument("--template", type=str, help="Path to template image (Task 2)", default=None)
    
    parser.add_argument("--model", type=str, help="Path to .obj model", default="../assets/model3.obj")
    parser.add_argument("--intrinsics", type=str, help="Path to intrinsics", default="../output/camera_intrinsics_low.npz")
    
    args = parser.parse_args()

    # --- SETUP ---
    video_source = args.video
    # Detector scales remain untouched as requested
    detector = MultiScaleQuadDetector(scales=[1.0, 0.5], k=1.8, min_component_size=85, nms_dist=30)
    tracker = KalmanTagTracker(max_missing_frames=15, dist_thresh=60)
    
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error opening webcam source: {video_source}")
        return

    # 1. Read the initial frame to get original capture resolution
    ret, frame = cap.read()
    if not ret: return
    orig_h, orig_w = frame.shape[:2]
    
    # 2. Force lower resolution to eliminate latency
    target_w, target_h = 640, 480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
    
    # 3. Read again to get the actual resolution granted by the hardware
    ret, frame = cap.read()
    new_h, new_w = frame.shape[:2]
    
    # 4. Compute dynamic scale factors
    scale_x = new_w / orig_w
    scale_y = new_h / orig_h
    
    print(f"Original Resolution: {orig_w}x{orig_h}")
    print(f"Live Demo Resolution: {new_w}x{new_h}")
    
    # --- LOAD & RECOMPUTE INTRINSICS ---
    K = None
    if args.intrinsics:
        print(f"Loading natively calibrated intrinsics from {args.intrinsics}...")
        K = load_intrinsics(args.intrinsics)

    if K is None:
        print("Using estimated K matrix (FOV 60).")
        K = MathUtils.estimate_K(new_w, new_h, fov_deg=60.0)

    # --- CONFIGURE MODE ---
    mode = "Task 1"
    renderer = None
    template_img = None
    
    if args.model:
        mode = "Task 3 (3D AR)"
        renderer = ARRenderer(args.model, K, tag_size=8.0)
    elif args.template:
        mode = "Task 2 (2D Overlay)"
        template_img = cv2.imread(args.template)
        if template_img is None: return print("Error: Template not found.")
    else:
        mode = "Task 1 (Detection + Tracking)"

    print(f"\n--- RUNNING {mode.upper()} ---")
    print("Press 'q' in the video window to quit.\n")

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

        # 4. LIVE DISPLAY (VideoWriter removed for speed)
        cv2.imshow("Live AR Demo", output_frame)
        
        # Break loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        ret, curr_frame = cap.read()
        if not ret: break

    # CLEANUP
    cap.release()
    cv2.destroyAllWindows()
    print("Live demo finished. Windows closed.")

if __name__ == "__main__":
    main()