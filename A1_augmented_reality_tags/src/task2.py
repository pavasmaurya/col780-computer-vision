import numpy as np
import cv2
from task1 import compute_homography  # Importing from your Task 1 script



def get_template_corners(h, w):
    """
    Returns standard corners of the template image: TL, TR, BR, BL.
    """
    return np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)


def rotate_corners(corners, n):

    return np.roll(corners, -n, axis=0)


def bilinear_sample_vectorized(img, x, y):
    """
    Vectorized bilinear sampling that handles both 2D grids (Task 1) and 1D arrays (Task 2).
    """
    h, w = img.shape[:2]
    
    # Clip coordinates to be inside image
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    
    # Calculate weights
    dx = x - x0
    dy = y - y0

    if img.ndim == 3:

        dx = dx[..., np.newaxis]
        dy = dy[..., np.newaxis]
        
    w00 = (1 - dx) * (1 - dy)
    w10 = dx * (1 - dy)
    w01 = (1 - dx) * dy
    w11 = dx * dy
    
    # Sample
    p00 = img[y0, x0]
    p10 = img[y0, x1]
    p01 = img[y1, x0]
    p11 = img[y1, x1]

    return (w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11).astype(np.uint8)

def fill_convex_poly(shape, corners):

    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    

    min_y = max(0, int(np.min(corners[:, 1])))
    max_y = min(h, int(np.max(corners[:, 1])) + 1)
    
    start_x = np.full(h, np.inf)
    end_x = np.full(h, -np.inf)
    
    num_pts = len(corners)

    for i in range(num_pts):

        p1 = corners[i]
        p2 = corners[(i + 1) % num_pts]
        
        x1, y1 = p1
        x2, y2 = p2

        if int(y1) == int(y2):
            continue
            

        if y1 > y2:
            x1, x2 = x2, x1
            y1, y2 = y2, y1

        inv_slope = (x2 - x1) / (y2 - y1)
        

        y_start_edge = max(0, int(np.ceil(y1)))
        y_end_edge = min(h, int(np.ceil(y2)))
        
        for y in range(y_start_edge, y_end_edge):
            # Line equation: x = x1 + (y - y1) * m
            x_intersect = x1 + (y - y1) * inv_slope
            
            # Update scanline buffers
            start_x[y] = min(start_x[y], x_intersect)
            end_x[y] = max(end_x[y], x_intersect)

    for y in range(min_y, max_y):
        if start_x[y] == np.inf: continue
        
        sx = max(0, int(np.ceil(start_x[y])))
        ex = min(w, int(np.ceil(end_x[y])))
        
        if ex > sx:
            mask[y, sx:ex] = True
            
    return mask


def overlay_template(frame, tag_corners, template, orientation):
    th, tw = template.shape[:2]
    fh, fw = frame.shape[:2]
    
    # --- 1. Setup Source & Destination ---
    src_corners = get_template_corners(th, tw)
    src_corners = rotate_corners(src_corners, orientation)
    dst_corners = tag_corners.astype(np.float32)

    # --- 2. Compute Homography ---
    H = compute_homography(src_corners, dst_corners)
    
    # --- 3. ROI Optimization ---
    x_min, y_min = np.floor(np.min(dst_corners, axis=0)).astype(int)
    x_max, y_max = np.ceil(np.max(dst_corners, axis=0)).astype(int)
    
    x_min = max(0, x_min); y_min = max(0, y_min)
    x_max = min(fw, x_max); y_max = min(fh, y_max)
    
    roi_w = x_max - x_min
    roi_h = y_max - y_min
    
    if roi_w <= 0 or roi_h <= 0: return frame

    # --- 4. Custom Mask Generation ---

    local_corners = dst_corners - np.array([x_min, y_min])
    
    # CALL CUSTOM FUNCTION HERE
    poly_mask_roi = fill_convex_poly((roi_h, roi_w), local_corners)

    # --- 5. Inverse Homography Mapping ---
    y_idxs, x_idxs = np.where(poly_mask_roi)
    
    if len(y_idxs) == 0: return frame


    global_x = x_idxs + x_min
    global_y = y_idxs + y_min

    ones = np.ones_like(global_x)
    coords = np.stack([global_x, global_y, ones])
    
    Hinv = np.linalg.inv(H)
    src_homo = Hinv @ coords
    
    # Normalize homogeneous coords
    w_vec = src_homo[2, :]
    w_vec[w_vec == 0] = 1e-6
    src_x = src_homo[0, :] / w_vec
    src_y = src_homo[1, :] / w_vec
    
    # --- 6. Sampling & Blending ---
    valid_sample = (src_x >= 0) & (src_x < tw - 1) & (src_y >= 0) & (src_y < th - 1)
    
    if not np.any(valid_sample): return frame
    
    # Filter valid pixels
    final_y = y_idxs[valid_sample]
    final_x = x_idxs[valid_sample]
    sx = src_x[valid_sample]
    sy = src_y[valid_sample]
    
    # Bilinear Sample from Template
    sampled_pixels = bilinear_sample_vectorized(template, sx, sy)
    
    # --- 7. Write to Frame ---
    
    # Get the ROI view
    roi_view = frame[y_min:y_max, x_min:x_max]
    
    # Assign pixels
    roi_view[final_y, final_x] = sampled_pixels
    
    return frame