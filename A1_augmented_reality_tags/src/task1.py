import numpy as np
import cv2

def bgr_to_gray(frame):
    if frame.ndim == 2:
        return frame
    b = frame[..., 0].astype(np.float32)
    g = frame[..., 1].astype(np.float32)
    r = frame[..., 2].astype(np.float32)
    return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.uint8)

def compute_homography(src, dst):
    A = []
    for (x, y), (xp, yp) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -xp * x, -xp * y, -xp])
        A.append([0, 0, 0, x, y, 1, -yp * x, -yp * y, -yp])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]

def order_corners_clockwise(pts):
    pts = np.asarray(pts, dtype=np.float64)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:,1] - center[1], pts[:,0] - center[0])
    order = np.argsort(angles)
    pts = pts[order]
    
    s = pts[:,0] + pts[:,1]
    start = np.argmin(s)
    return np.roll(pts, -start, axis=0)

def warp_image(gray, quad, size):
    # 1. Define Source and Destination
    quad = order_corners_clockwise(quad)
    
    # Destination points: (0,0), (size-1,0), (size-1,size-1), (0,size-1)
    dst = np.array([
        [0, 0], 
        [size - 1, 0], 
        [size - 1, size - 1], 
        [0, size - 1]
    ], dtype=np.float64)
    
    # 2. Compute Homography & Inverse
    H = compute_homography(quad, dst)
    Hinv = np.linalg.inv(H)
    
    # 3. Create Grid of Destination Pixels (Vectorized)
    # Generate grid of coordinates (x, y) for the destination image
    x_range = np.arange(size)
    y_range = np.arange(size)
    xv, yv = np.meshgrid(x_range, y_range) 
    
    # Stack into (3, N) matrix for matrix multiplication: [x, y, 1]
    # Flattening allows us to process all pixels at once
    coords = np.stack([xv.flatten(), yv.flatten(), np.ones(size*size)])
    
    # 4. Inverse Map Coordinates: Src = Hinv @ Dst
    src_homo = Hinv @ coords
    
    # Normalize homogeneous coordinates: x' = x/w, y' = y/w
    w_vec = src_homo[2, :]
    w_vec[w_vec == 0] = 1e-6 # Avoid division by zero
    
    src_x = src_homo[0, :] / w_vec
    src_y = src_homo[1, :] / w_vec
    
    # 5. Vectorized Bilinear Interpolation
    h_img, w_img = gray.shape
    
    # Get integer coordinates for the 4 neighbors
    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    
    # Clip coordinates to be inside image bounds [0, W-1]
    x0 = np.clip(x0, 0, w_img - 1)
    x1 = np.clip(x1, 0, w_img - 1)
    y0 = np.clip(y0, 0, h_img - 1)
    y1 = np.clip(y1, 0, h_img - 1)
    
    # Calculate weights based on distance
    dx = src_x - x0
    dy = src_y - y0
    
    w00 = (1 - dx) * (1 - dy)
    w10 = dx * (1 - dy)
    w01 = (1 - dx) * dy
    w11 = dx * dy
    
    # Lookup pixel values (Advanced Indexing)
    # This retrieves all required pixels at once
    p00 = gray[y0, x0]
    p10 = gray[y0, x1]
    p01 = gray[y1, x0]
    p11 = gray[y1, x1]
    
    # Compute weighted sum
    warped_flat = p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11
    
    # Reshape back to (size, size)
    warped = warped_flat.reshape(size, size).astype(np.uint8)
    
    return warped, H

def otsu_threshold(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    
    sum_bg, w_bg, var_max, thresh = 0, 0, 0, 0
    
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0: continue
        w_fg = total - w_bg
        if w_fg == 0: break
        
        sum_bg += t * hist[t]
        mu_bg = sum_bg / w_bg
        mu_fg = (sum_total - sum_bg) / w_fg
        var = w_bg * w_fg * (mu_bg - mu_fg) ** 2
        
        if var > var_max:
            var_max = var
            thresh = t
    return thresh

def project_tag_corners_back(H, tag_bbox):
    Hinv = np.linalg.inv(H)
    corners_img = []
    for x, y in tag_bbox:
        pt = Hinv @ np.array([x, y, 1.0])
        pt /= pt[2]
        corners_img.append(pt[:2])
    return np.array(corners_img)

# CORE LOGIC: PROJECTION & DECODING

def get_projection_profile_ranges(img_thresh, axis):
    profile = np.sum(img_thresh, axis=axis)
    profile_norm = profile / (profile.max() + 1e-6)
    indices = np.where(profile_norm < 0.7)[0] 
    
    if len(indices) < 5:
        return 0, img_thresh.shape[1-axis]
    return indices[0], indices[-1]

def extract_tag_region_rough(upright):
    """
    Finds the black tag in the center, ignoring outer paper margins.
    """
    img = upright.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    img = (img * 255).astype(np.uint8)
    
    thresh = otsu_threshold(img)
    bw = img < thresh 
    
    h, w = bw.shape
    
    # Mask out borders (15%) to ignore warping artifacts
    mask = np.zeros_like(bw)
    margin_y = int(h * 0.15)
    margin_x = int(w * 0.15)
    mask[margin_y:h-margin_y, margin_x:w-margin_x] = 1
    
    bw_clean = bw & (mask == 1)
    
    rows, cols = np.where(bw_clean)
    if len(rows) == 0: return None
    
    y1, y2 = np.min(rows), np.max(rows)
    x1, x2 = np.min(cols), np.max(cols)
    
    # Add padding for edge detection
    pad = 10
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    
    if (x2 - x1) < 20 or (y2 - y1) < 20: 
        return None
        
    return (x1, y1, x2, y2)

def tag_to_grid_robust(warped_paper, bbox):
    x1, y1, x2, y2 = bbox
    tag_crop = warped_paper[y1:y2, x1:x2]
    
    thresh_global = otsu_threshold(tag_crop)
    binary = (tag_crop > thresh_global).astype(np.float32)
    
    # (np.sum is already vectorized and fast)
    row_sum = np.sum(binary, axis=1)
    col_sum = np.sum(binary, axis=0)
    
    # Find ranges
    y_indices = np.where(row_sum < (tag_crop.shape[1] * 0.9))[0]
    if len(y_indices) < 5: return None, None
    y_start, y_end = y_indices[0], y_indices[-1]

    x_indices = np.where(col_sum < (tag_crop.shape[0] * 0.9))[0]
    if len(x_indices) < 5: return None, None
    x_start, x_end = x_indices[0], x_indices[-1]
    
    precise_tag = tag_crop[y_start:y_end+1, x_start:x_end+1]
    ph, pw = precise_tag.shape
    if ph < 8 or pw < 8: return None, None

    # Slice using integer fractions
    roi_y1, roi_y2 = ph // 4, (ph * 3) // 4
    roi_x1, roi_x2 = pw // 4, (pw * 3) // 4
    thresh_local = otsu_threshold(precise_tag[roi_y1:roi_y2, roi_x1:roi_x2])

    # Create 8x8 coordinate grids (0..7)
    cell_h = ph / 8.0
    cell_w = pw / 8.0
    
    # Generate center coordinates (float) for all 64 cells at once
    r_idx = np.arange(8)
    c_idx = np.arange(8)
    yy, xx = np.meshgrid(r_idx, c_idx, indexing='ij') # 8x8 grids
    
    cy = ((yy + 0.5) * cell_h).astype(int)
    cx = ((xx + 0.5) * cell_w).astype(int)
    
    # Clamp to ensure 3x3 patch stays within image bounds
    cy = np.clip(cy, 1, ph - 2)
    cx = np.clip(cx, 1, pw - 2)
    
    # Vectorized 3x3 Mean:
    patch_sum = (
        precise_tag[cy-1, cx-1].astype(int) + precise_tag[cy-1, cx].astype(int) + precise_tag[cy-1, cx+1].astype(int) +
        precise_tag[cy,   cx-1].astype(int) + precise_tag[cy,   cx].astype(int) + precise_tag[cy,   cx+1].astype(int) +
        precise_tag[cy+1, cx-1].astype(int) + precise_tag[cy+1, cx].astype(int) + precise_tag[cy+1, cx+1].astype(int)
    )
    
    grid_vals = patch_sum / 9.0
    
    # Compare with threshold
    grid = (grid_vals > thresh_local).astype(np.uint8)
    
    return grid, precise_tag


def decode_grid(grid):
    for rot in range(4):
        g = np.rot90(grid, rot)
        
        # Check Orientation Marker (Inner bottom-right must be white)
        if g[5, 5] == 1:
            if g[0, 0] == 0: # Sanity check outer border
                b1 = g[3, 3]
                b2 = g[3, 4]
                b3 = g[4, 4]
                b4 = g[4, 3]
                
                tag_id = (b1 << 3) | (b2 << 2) | (b3 << 1) | b4
                return tag_id, rot
    return -1, -1


# MAIN WRAPPER
def process_frame(frame, detector, paper_warp_size=400):
    gray = bgr_to_gray(frame)
    papers = detector.detect(frame)
    
    detections = []
    
    for quad in papers:
        paper_warp, H = warp_image(gray, quad, paper_warp_size)
        
        bbox = extract_tag_region_rough(paper_warp)
        if bbox is None: continue
            
        x1, y1, x2, y2 = bbox
        
        grid, tag_crop = tag_to_grid_robust(paper_warp, bbox)
        if grid is None: continue
            
        tag_id, orientation = decode_grid(grid)
        
        tag_bbox_pts = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.float32)
        
        tag_corners_img = project_tag_corners_back(H, tag_bbox_pts)
        
        detections.append({
            "corners": tag_corners_img,
            "id": tag_id,
            "orientation": orientation,
            "grid": grid,
            "paper_warp": paper_warp,
            "tag_crop": tag_crop
        })
        
    return detections