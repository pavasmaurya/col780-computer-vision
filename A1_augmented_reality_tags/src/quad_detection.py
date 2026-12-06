from detection_helper import *
import numpy as np

# ==========================================
# 1. SINGLE SCALE DETECTOR
# ==========================================
class SingleScaleQuadDetector:

    def __init__(
        self,
        # ---- edge support ----
        k=1.8,
        alpha=0.15,
        min_thresh=0.05,
        min_component_size=85,
        cc_angle_thresh=np.deg2rad(18),
        elongation_ratio=15.0,

        # ---- PCA / merging ----
        min_line_length=30,
        merge_angle_thresh=np.deg2rad(8),
        merge_dist_thresh=3.0,
        merge_gap_thresh=10.0,

        # ---- clustering----
        beta=0.9,

        # ---- quad detection ----
        quad_angle_thresh=np.deg2rad(15),
        min_offset_gap=20,
        nms_dist=30,
        area_scale=0.25,
        
        # ---- Geometric Filtering----
        min_edge_len=10.0,
        max_edge_ratio=6.0,
        min_angle_deg=20.0,
        max_angle_deg=160.0
    ):
        # Edge support
        self.k = k
        self.alpha = alpha
        self.min_thresh = min_thresh
        self.min_component_size = min_component_size
        self.cc_angle_thresh = cc_angle_thresh
        self.elongation_ratio = elongation_ratio

        # PCA / merging
        self.min_line_length = min_line_length
        self.merge_angle_thresh = merge_angle_thresh
        self.merge_dist_thresh = merge_dist_thresh
        self.merge_gap_thresh = merge_gap_thresh

        # Clustering
        self.beta = beta

        # Quad detection
        self.quad_angle_thresh = quad_angle_thresh
        self.min_offset_gap = min_offset_gap
        self.nms_dist = nms_dist
        self.area_scale = area_scale
        
        # Geometry Parameters
        self.min_edge_len = min_edge_len
        self.max_edge_ratio = max_edge_ratio
        self.min_angle_deg = min_angle_deg
        self.max_angle_deg = max_angle_deg

    def detect(self, image_rgb):
        # 1 Grayscale + normalize
        gray = grayscale_and_normalize(image_rgb)

        # 2 Sobel gradients
        sobel_x, sobel_y = get_sobel_kernels()
        gx, gy, mag, theta = sobel_gradients(gray, sobel_x, sobel_y)

        # 3 Edge support extraction
        components = extract_edge_support(
            mag, theta,
            k=self.k, alpha=self.alpha, min_thresh=self.min_thresh,
            min_component_size=self.min_component_size,
            ratio_thresh=self.elongation_ratio,
            angle_thresh=self.cc_angle_thresh,
            neighbors=get_neighbors_8()
        )

        # 4 PCA line fitting
        lines = fit_lines_from_components(components, min_length=self.min_line_length)
        if len(lines) == 0: return []

        # 5 Merge collinear lines
        lines = merge_lines(
            lines,
            angle_thresh=self.merge_angle_thresh,
            dist_thresh=self.merge_dist_thresh,
            gap_thresh=self.merge_gap_thresh
        )

        # 6 Adaptive clustering 
        clusters, _ = cluster_lines_adaptive(
            lines,
            beta=self.beta
        )

        # 7 Quad detection
        quads = detect_quads_from_clusters(
            clusters, gray.shape,
            area_scale=self.area_scale
        )
        if len(quads) == 0: return []

        # 8 Post-processing
        quads = postprocess_quads(
            quads,
            dist_thresh=self.nms_dist,
            min_edge_len=self.min_edge_len,
            max_edge_ratio=self.max_edge_ratio,
            min_angle_deg=self.min_angle_deg,
            max_angle_deg=self.max_angle_deg
        )

        return quads


def resize(image, scale):
    if scale == 1.0:
        return image
        
    h, w = image.shape[:2]
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    r_grid = np.linspace(0, h - 1, new_h)
    c_grid = np.linspace(0, w - 1, new_w)
    
    gv, gu = np.meshgrid(r_grid, c_grid, indexing='ij')
    
    y0 = np.floor(gv).astype(int)
    x0 = np.floor(gu).astype(int)
    
    y0 = np.clip(y0, 0, h - 2)
    x0 = np.clip(x0, 0, w - 2)
    
    y1 = y0 + 1
    x1 = x0 + 1
    
    dy = gv - y0
    dx = gu - x0
    
    if image.ndim == 3:
        dy = dy[:, :, None]
        dx = dx[:, :, None]
        
    p00 = image[y0, x0]
    p01 = image[y0, x1]
    p10 = image[y1, x0]
    p11 = image[y1, x1]

    top = p00 * (1 - dx) + p01 * dx
    bottom = p10 * (1 - dx) + p11 * dx
    resized = top * (1 - dy) + bottom * dy
    
    return resized.astype(np.uint8)


# 3. MULTI-SCALE DETECTOR
class MultiScaleQuadDetector:
    def __init__(self, scales=[1.0, 0.5], **kwargs):
        self.scales = sorted(scales, reverse=True) 
        self.base_detector = SingleScaleQuadDetector(**kwargs)
        
        # Store NMS & Geometric parameters for the final merge
        self.nms_dist = kwargs.get('nms_dist', 30)
        self.min_edge_len = kwargs.get('min_edge_len', 10.0)
        self.max_edge_ratio = kwargs.get('max_edge_ratio', 6.0)
        self.min_angle_deg = kwargs.get('min_angle_deg', 20.0)
        self.max_angle_deg = kwargs.get('max_angle_deg', 160.0)

    def detect(self, image_rgb):
        all_quads = []
        
        for scale in self.scales:
            if scale == 1.0:
                scaled_img = image_rgb
            else:
                scaled_img = resize(image_rgb, scale)
                
            quads = self.base_detector.detect(scaled_img)
            
            if len(quads) > 0:
                inv_scale = 1.0 / scale
                for i in range(len(quads)):
                    quads[i] = quads[i] * inv_scale
            
            all_quads.extend(quads)

        if not all_quads:
            return []

        # 4. Final Merge (Geometric Filter + NMS)
        final_quads = postprocess_quads(
            all_quads,
            dist_thresh=self.nms_dist,
            min_edge_len=self.min_edge_len,
            max_edge_ratio=self.max_edge_ratio,
            min_angle_deg=self.min_angle_deg,
            max_angle_deg=self.max_angle_deg
        )
        
        return final_quads