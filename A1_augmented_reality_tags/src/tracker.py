import cv2
import numpy as np
from task1 import *
from quad_detection import *
from detection_helper import *
from kalman import *


class KalmanTagTracker:
    def __init__(self, max_missing_frames=15, dist_thresh=60):
        self.tracks = {} 
        self.next_track_id = 1
        self.max_missing_frames = max_missing_frames
        self.dist_thresh = dist_thresh 

    def calculate_grid_confidence(self, grid):
        """ Checks for solid black border """
        outer_sum = (np.sum(grid[0, :]) + np.sum(grid[7, :]) + 
                     np.sum(grid[:, 0]) + np.sum(grid[:, 7]))
        inner_sum = (np.sum(grid[1, :]) + np.sum(grid[6, :]) + 
                     np.sum(grid[:, 1]) + np.sum(grid[:, 6]))
        noise = outer_sum + inner_sum
        if noise <= 2: return 1.0 # High confidence
        if noise <= 5: return 0.5 # Low confidence
        return 0.0 

    def update(self, current_detections):
        # --- 1. PREDICT PHASE (Physics) ---
        for tid in self.tracks:
            filters = self.tracks[tid]['filters']
            predicted_corners = []
            for kf in filters:
                pred_pt = kf.predict() # x = Fx
                predicted_corners.append(pred_pt)
            
            # Update the track's corners to the PREDICTION
            self.tracks[tid]['corners'] = np.array(predicted_corners, dtype=np.float32)

        # --- 2. MATCHING PHASE ---
        current_centroids = [np.mean(d['corners'], axis=0) for d in current_detections]
        matched_track_ids = set()
        matched_det_indices = set()
        
        if len(self.tracks) > 0 and len(current_detections) > 0:
            track_ids = list(self.tracks.keys())
            track_cents = [np.mean(self.tracks[tid]['corners'], axis=0) for tid in track_ids]
            
            for t_idx, t_cent in enumerate(track_cents):
                best_dist = self.dist_thresh
                best_d_idx = -1
                
                for d_idx, d_cent in enumerate(current_centroids):
                    if d_idx in matched_det_indices: continue
                    dist = np.linalg.norm(t_cent - d_cent)
                    if dist < best_dist:
                        best_dist = dist
                        best_d_idx = d_idx
                
                if best_d_idx != -1:
                    tid = track_ids[t_idx]
                    det = current_detections[best_d_idx]
                    
                    # --- 3. UPDATE PHASE (Correction) ---
                    filters = self.tracks[tid]['filters']
                    meas_corners = det['corners']
                    smoothed_corners = []
                    
                    for i in range(4):
                        # Update each corner filter independently
                        mx, my = meas_corners[i]
                        sx, sy = filters[i].update(mx, my)
                        smoothed_corners.append([sx, sy])
                    
                    self.tracks[tid]['corners'] = np.array(smoothed_corners, dtype=np.float32)
                    self.tracks[tid]['missing_count'] = 0
                    
                    # Update ID info if high confidence
                    conf = self.calculate_grid_confidence(det['grid'])
                    if conf > 0.8:
                        self.tracks[tid]['id'] = det['id']
                        self.tracks[tid]['orientation'] = det['orientation']
                    
                    matched_track_ids.add(tid)
                    matched_det_indices.add(best_d_idx)

        # --- 4. NEW TRACKS ---
        for d_idx, det in enumerate(current_detections):
            if d_idx not in matched_det_indices:
                if self.calculate_grid_confidence(det['grid']) > 0.5:
                    new_id = self.next_track_id
                    self.next_track_id += 1
                    
                    # Initialize 4 Kalman Filters (one per corner)
                    corners = det['corners']
                    filters = [KalmanFilter(c[0], c[1]) for c in corners]
                    
                    self.tracks[new_id] = {
                        'id': det['id'],
                        'orientation': det['orientation'],
                        'corners': corners,
                        'filters': filters, # Store filters in state
                        'missing_count': 0
                    }

        # --- 5. PRUNING ---
        output_list = []
        ids_to_remove = []
        
        for tid in self.tracks:
            if tid not in matched_track_ids:
                self.tracks[tid]['missing_count'] += 1
            
            if self.tracks[tid]['missing_count'] > self.max_missing_frames:
                ids_to_remove.append(tid)
            else:
                t = self.tracks[tid]
                output_list.append({
                    "corners": t['corners'],
                    "id": t['id'],
                    "orientation": t['orientation'],
                    "track_id": tid,
                    "missing": t['missing_count'] > 0
                })
                
        for tid in ids_to_remove:
            del self.tracks[tid]
            
        return output_list