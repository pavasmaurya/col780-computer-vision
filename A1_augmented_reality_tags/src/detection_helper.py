import numpy as np
from collections import deque


# -----------------------------
# Kernels / Neighborhood config
# -----------------------------

def get_sobel_kernels():
    sobel_x = np.array([
        [-1,  0,  1],
        [-2,  0,  2],
        [-1,  0,  1]
    ], dtype=np.float64)

    sobel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)

    return sobel_x, sobel_y


def get_neighbors_8():
    return [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]


# -----------------------------
# Grayscale pipeline
# -----------------------------

def to_grayscale(img_rgb, weights=(0.299, 0.587, 0.114)):
    img_rgb = img_rgb.astype(np.float64)

    R = img_rgb[..., 0]
    G = img_rgb[..., 1]
    B = img_rgb[..., 2]

    wR, wG, wB = weights
    return wR * R + wG * G + wB * B


def normalize_gray(gray, eps=1e-8):
    max_val = gray.max()
    if max_val < eps:
        return gray
    return gray / max_val


def gamma_compress(gray, gamma):
    return np.power(gray, gamma)


def grayscale_and_normalize(
    img_rgb,
    weights=(0.299, 0.587, 0.114),
    use_gamma=True,
    gamma=0.8,
    eps=1e-8
):
    gray = to_grayscale(img_rgb, weights=weights)
    gray = normalize_gray(gray, eps=eps)

    if use_gamma:
        gray = gamma_compress(gray, gamma=gamma)

    return gray


# -----------------------------
# Convolution
# -----------------------------

def conv2d_valid(image, kernel):
    kH, kW = kernel.shape
    H, W = image.shape

    kernel = np.flipud(np.fliplr(kernel))

    shape = (H - kH + 1, W - kW + 1, kH, kW)
    strides = image.strides * 2

    windows = np.lib.stride_tricks.as_strided(
        image, shape=shape, strides=strides
    )

    return np.einsum('ijkl,kl->ij', windows, kernel)


# -----------------------------
# Gaussian blur
# -----------------------------

def gaussian_kernel(ksize, sigma):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)

    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= kernel.sum()

    return kernel


def gaussian_blur(gray, ksize, sigma, padding_mode="reflect"):
    kernel = gaussian_kernel(ksize, sigma)

    pad = ksize // 2
    padded = np.pad(gray, pad_width=pad, mode=padding_mode)

    return conv2d_valid(padded, kernel)


# -----------------------------
# Sobel gradients
# -----------------------------

def sobel_gradients(
    gray,
    sobel_x,
    sobel_y,
    blur_ksize=5,
    blur_sigma=1.0,
    padding_mode="reflect"
):
    gray_blur = gaussian_blur(
        gray,
        ksize=blur_ksize,
        sigma=blur_sigma,
        padding_mode=padding_mode
    )

    padded = np.pad(gray_blur, pad_width=1, mode=padding_mode)

    gx = conv2d_valid(padded, sobel_x)
    gy = conv2d_valid(padded, sobel_y)

    mag = np.hypot(gx, gy)
    theta = np.arctan2(gy, gx)

    return gx, gy, mag, theta


# -----------------------------
# Angle utilities
# -----------------------------

def angle_diff(a, b):
    d = np.abs(a - b)
    return np.minimum(d, 2 * np.pi - d)


# -----------------------------
# Gradient threshold
# -----------------------------

def gradient_threshold(
    mag,
    k,
    alpha,
    min_thresh
):
    mean = mag.mean()
    std = mag.std()
    max_val = mag.max()

    T1 = mean + k * std
    T2 = alpha * max_val

    thresh = min(T1, T2)
    thresh = max(thresh, min_thresh)

    return mag >= thresh


# -----------------------------
# Elongation check
# -----------------------------

def is_elongated(points, ratio_thresh, eps=1e-6):
    pts = points - points.mean(axis=0)

    if pts.shape[0] < 3:
        return False

    cov = np.cov(pts.T)
    eigvals = np.linalg.eigvalsh(cov)

    minor, major = eigvals

    if minor < eps:
        return True

    return (major / minor) >= ratio_thresh


# -----------------------------
# Connected components
# -----------------------------

def connected_components_8_oriented(
    mask,
    theta,
    neighbors,
    min_size,
    angle_thresh,
    ratio_thresh
):
    H, W = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    for y in range(H):
        for x in range(W):
            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque()
            queue.append((x, y))
            visited[y, x] = True

            pixels = []
            ref_theta = theta[y, x]

            while queue:
                cx, cy = queue.popleft()
                pixels.append((cx, cy))

                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if (
                        0 <= nx < W and
                        0 <= ny < H and
                        mask[ny, nx] and
                        not visited[ny, nx] and
                        angle_diff(theta[ny, nx], ref_theta) < angle_thresh
                    ):
                        visited[ny, nx] = True
                        queue.append((nx, ny))

            if len(pixels) >= min_size:
                pts = np.array(pixels, dtype=np.float64)
                if is_elongated(pts, ratio_thresh=ratio_thresh):
                    components.append({
                        "pixels": pts,
                        "size": len(pts)
                    })

    return components


# -----------------------------
# Edge support extraction
# -----------------------------

def extract_edge_support(
    mag,
    theta,
    k=1.8,
    alpha=0.15,
    min_thresh=0.05,
    min_component_size=85,
    ratio_thresh=15.0,
    angle_thresh=np.deg2rad(18),
    neighbors=None
):
    if neighbors is None:
        neighbors = get_neighbors_8()

    mask = gradient_threshold(
        mag,
        k=k,
        alpha=alpha,
        min_thresh=min_thresh
    )

    components = connected_components_8_oriented(
        mask=mask,
        theta=theta,
        neighbors=neighbors,
        min_size=min_component_size,
        angle_thresh=angle_thresh,
        ratio_thresh=ratio_thresh
    )

    return components




def fit_line_pca(points, eps=1e-12):
    """
    points: Nx2 array (x, y)
    """
    pts = points.astype(np.float64)
    centroid = pts.mean(axis=0)

    centered = pts - centroid
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)

    direction = Vt[0]
    norm = np.linalg.norm(direction)
    if norm > eps:
        direction = direction / norm

    normal = np.array([-direction[1], direction[0]])

    projections = centered @ direction
    t_min = projections.min()
    t_max = projections.max()

    return {
        "point": centroid,
        "direction": direction,
        "normal": normal,
        "t_min": t_min,
        "t_max": t_max,
        "length": t_max - t_min
    }


def fit_lines_from_components(
    components,
    min_length=30,
    fit_fn=fit_line_pca
):
    lines = []

    for comp in components:
        line = fit_fn(comp["pixels"])

        if line["length"] >= min_length:
            lines.append(line)

    return lines


def point_line_distance(point, line):
    return abs(np.dot(point - line["point"], line["normal"]))


def same_direction(d1, d2, angle_thresh):
    return abs(np.dot(d1, d2)) > np.cos(angle_thresh)


def intervals_close(a_min, a_max, b_min, b_max, gap):
    return not (a_max + gap < b_min or b_max + gap < a_min)


def merge_two_lines(l1, l2, fit_fn=fit_line_pca):
    pts = []

    for ln in (l1, l2):
        p = ln["point"]
        d = ln["direction"]
        pts.append(p + ln["t_min"] * d)
        pts.append(p + ln["t_max"] * d)

    pts = np.array(pts)
    return fit_fn(pts)


def merge_lines(
    lines,
    angle_thresh=np.deg2rad(8),
    dist_thresh=3.0,
    gap_thresh=10.0,
    direction_check_fn=same_direction,
    distance_fn=point_line_distance,
    interval_check_fn=intervals_close,
    merge_fn=merge_two_lines
):
    merged = True
    lines = lines.copy()

    while merged:
        merged = False
        new_lines = []
        used = [False] * len(lines)

        for i in range(len(lines)):
            if used[i]:
                continue

            curr = lines[i]

            for j in range(i + 1, len(lines)):
                if used[j]:
                    continue

                lj = lines[j]

                if not direction_check_fn(
                    curr["direction"],
                    lj["direction"],
                    angle_thresh
                ):
                    continue

                if distance_fn(lj["point"], curr) > dist_thresh:
                    continue

                if not interval_check_fn(
                    curr["t_min"], curr["t_max"],
                    lj["t_min"], lj["t_max"],
                    gap_thresh
                ):
                    continue

                curr = merge_fn(curr, lj)
                used[j] = True
                merged = True

            used[i] = True
            new_lines.append(curr)

        lines = new_lines

    return lines


def line_distance(l1, l2):
    return np.linalg.norm(l1["point"] - l2["point"])


def compute_adaptive_cluster_thresh(
    lines,
    beta=0.9
):

    if len(lines) == 0:
        return 0

    lengths = sorted([ln["length"] for ln in lines])

    half_idx = len(lengths) // 2
    top_half = lengths[half_idx:]

    n = len(top_half)

    if n % 2 == 1:
        L_ref = top_half[n // 2]
    else:
        L_ref = 0.5 * (
            top_half[n // 2 - 1] +
            top_half[n // 2]
        )

    return beta * L_ref



def cluster_lines_spatially(
    lines,
    dist_thresh=120,
    distance_fn=line_distance
):
    N = len(lines)
    visited = [False] * N
    clusters = []

    for i in range(N):
        if visited[i]:
            continue

        stack = [i]
        visited[i] = True
        cluster = [lines[i]]

        while stack:
            u = stack.pop()

            for v in range(N):
                if visited[v]:
                    continue

                if distance_fn(lines[u], lines[v]) < dist_thresh:
                    visited[v] = True
                    stack.append(v)
                    cluster.append(lines[v])

        clusters.append(cluster)

    return clusters


def cluster_lines_adaptive(
    lines,
    beta=0.9,
    spatial_cluster_fn=cluster_lines_spatially,
    adaptive_thresh_fn=compute_adaptive_cluster_thresh
):

    dist_thresh = adaptive_thresh_fn(
        lines,
        beta=beta
    )

    clusters = spatial_cluster_fn(
        lines,
        dist_thresh=dist_thresh
    )

    return clusters, dist_thresh

def angle_of_line(ln):
    d = ln["direction"]
    return np.arctan2(d[1], d[0])


def line_offset(ln):
    return np.dot(ln["point"], ln["normal"])


def intersect_lines(l1, l2, eps=1e-6):
    p1, n1 = l1["point"], l1["normal"]
    p2, n2 = l2["point"], l2["normal"]

    A = np.stack([n1, n2])
    b = np.array([
        np.dot(n1, p1),
        np.dot(n2, p2)
    ])

    if abs(np.linalg.det(A)) < eps:
        return None

    return np.linalg.solve(A, b)


def split_lines_by_orientation(
    cluster,
    angle_thresh=np.deg2rad(15),
    angle_fn=angle_of_line
):
    groups = []

    for ln in cluster:
        a = angle_fn(ln)
        placed = False

        for g in groups:
            if abs(np.sin(a - g["angle"])) < np.sin(angle_thresh):
                g["lines"].append(ln)
                placed = True
                break

        if not placed:
            groups.append({
                "angle": a,
                "lines": [ln]
            })

    groups = sorted(groups, key=lambda g: len(g["lines"]), reverse=True)

    if len(groups) < 2:
        return None, None

    return groups[0]["lines"], groups[1]["lines"]


def compute_quad_corners(
    l1a, l1b, l2a, l2b,
    intersect_fn=intersect_lines
):
    corners = [
        intersect_fn(l1a, l2a),
        intersect_fn(l1a, l2b),
        intersect_fn(l1b, l2b),
        intersect_fn(l1b, l2a),
    ]

    if any(c is None for c in corners):
        return None

    return np.array(corners)


def is_convex_quad(pts):
    def cross(o, a, b):
        return np.cross(a - o, b - o)

    signs = []
    for i in range(4):
        o = pts[i]
        a = pts[(i + 1) % 4]
        b = pts[(i + 2) % 4]
        signs.append(np.sign(cross(o, a, b)))

    return abs(sum(signs)) == 4


def quad_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]

    return 0.5 * abs(
        np.dot(x, np.roll(y, 1)) -
        np.dot(y, np.roll(x, 1))
    )


def generate_opposite_pairs(
    lines,
    min_offset_gap=20,
    offset_fn=line_offset
):
    if len(lines) < 2:
        return []

    lines_sorted = sorted(lines, key=offset_fn)

    pairs = []
    n = len(lines_sorted)

    for i in range(n):
        for j in range(i + 1, n):
            gap = abs(
                offset_fn(lines_sorted[j]) -
                offset_fn(lines_sorted[i])
            )

            if gap > min_offset_gap:
                pairs.append((lines_sorted[i], lines_sorted[j]))

    return pairs


def quad_from_cluster(
    cluster,
    image_shape,
    angle_thresh=np.deg2rad(15),
    area_scale=0.25,
    min_offset_gap=20,
    orientation_split_fn=split_lines_by_orientation,
    pair_fn=generate_opposite_pairs,
    corner_fn=compute_quad_corners,
    convex_fn=is_convex_quad,
    area_fn=quad_area,
    offset_fn=line_offset
):
    group1, group2 = orientation_split_fn(
        cluster,
        angle_thresh=angle_thresh
    )

    if group1 is None:
        return None

    pairs1 = pair_fn(group1, min_offset_gap=min_offset_gap)
    pairs2 = pair_fn(group2, min_offset_gap=min_offset_gap)

    if len(pairs1) == 0 or len(pairs2) == 0:
        return None

    best_quad = None
    best_area = 0
    H, W = image_shape

    for l1a, l1b in pairs1:
        for l2a, l2b in pairs2:

            quad = corner_fn(l1a, l1b, l2a, l2b)
            if quad is None:
                continue

            if not convex_fn(quad):
                continue

            area = area_fn(quad)

            gap1 = abs(offset_fn(l1b) - offset_fn(l1a))
            gap2 = abs(offset_fn(l2b) - offset_fn(l2a))
            adaptive_min_area = area_scale * gap1 * gap2

            if area < adaptive_min_area:
                continue

            if area > 0.9 * H * W:
                continue

            if area > best_area:
                best_area = area
                best_quad = quad

    return best_quad


def detect_quads_from_clusters(
    clusters,
    image_shape,
    area_scale=0.25,
    quad_fn=quad_from_cluster
):
    quads = []

    for cluster in clusters:
        quad = quad_fn(
            cluster,
            image_shape,
            area_scale=area_scale
        )
        if quad is not None:
            quads.append(quad)

    return quads


def quad_centroid(quad):
    return quad.mean(axis=0)


def suppress_duplicate_quads(
    quads,
    dist_thresh=30,
    centroid_fn=quad_centroid,
    area_fn=quad_area
):
    kept = []

    quads = sorted(quads, key=area_fn, reverse=True)

    for q in quads:
        c = centroid_fn(q)
        keep = True

        for qk in kept:
            ck = centroid_fn(qk)
            if np.linalg.norm(c - ck) < dist_thresh:
                keep = False
                break

        if keep:
            kept.append(q)

    return kept


def point_in_quad(pt, quad):
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - \
               (p2[0] - p3[0]) * (p1[1] - p3[1])

    b1 = sign(pt, quad[0], quad[1]) < 0.0
    b2 = sign(pt, quad[1], quad[2]) < 0.0
    b3 = sign(pt, quad[2], quad[3]) < 0.0
    b4 = sign(pt, quad[3], quad[0]) < 0.0

    return ((b1 == b2) and (b2 == b3) and (b3 == b4))


def suppress_inner_quads(
    quads,
    centroid_fn=quad_centroid,
    area_fn=quad_area,
    inside_fn=point_in_quad
):
    kept = []

    for i, qi in enumerate(quads):
        ci = centroid_fn(qi)
        inside = False

        for j, qj in enumerate(quads):
            if i == j:
                continue

            if area_fn(qj) > area_fn(qi):
                if inside_fn(ci, qj):
                    inside = True
                    break

        if not inside:
            kept.append(qi)

    return kept


import numpy as np


def check_quad_geometry(
    quad, 
    min_edge_len=10.0, 
    max_edge_ratio=6.0, 
    min_angle_deg=20.0,
    max_angle_deg=160.0
):
    """
    Validates a quad based on geometric properties.
    """
    edges = [
        quad[1] - quad[0],
        quad[2] - quad[1],
        quad[3] - quad[2],
        quad[0] - quad[3]
    ]
    
    lengths = [np.linalg.norm(e) for e in edges]

    if min(lengths) < min_edge_len:
        return False
    if max(lengths) / min(lengths) > max_edge_ratio:
        return False
    vecs = [e / l for e, l in zip(edges, lengths)]

    cos_angles = [
        np.dot(vecs[0], -vecs[3]), # Corner 0
        np.dot(vecs[1], -vecs[0]), # Corner 1
        np.dot(vecs[2], -vecs[1]), # Corner 2
        np.dot(vecs[3], -vecs[2])  # Corner 3
    ]
    
    # Convert to degrees
    angles = np.degrees(np.arccos(np.clip(cos_angles, -1.0, 1.0)))

    if np.any(angles < min_angle_deg) or np.any(angles > max_angle_deg):
        return False
        
    return True

def filter_bad_geometries(
    quads, 
    check_fn=check_quad_geometry,
    **kwargs
):
    return [q for q in quads if check_fn(q, **kwargs)]

def postprocess_quads(
    quads,
    dist_thresh=30,
    # Geometric Constraints
    min_edge_len=10.0,
    max_edge_ratio=6.0, # Max allowed ratio between longest and shortest edge
    min_angle_deg=20.0, # Minimum allowed corner angle
    max_angle_deg=160.0,
    # Functions
    duplicate_fn=suppress_duplicate_quads,
    inner_fn=suppress_inner_quads,
    geometry_fn=filter_bad_geometries
):
    """
    Full pipeline: Geometric Filter -> NMS -> Inner Suppression
    """
    if not quads:
        return []

    # 1. Geometric Filtering (Remove degenerate shapes FIRST to save time)
    quads = geometry_fn(
        quads, 
        min_edge_len=min_edge_len,
        max_edge_ratio=max_edge_ratio,
        min_angle_deg=min_angle_deg,
        max_angle_deg=max_angle_deg
    )

    if not quads:
        return []

    # 2. NMS (Remove duplicates)
    quads = duplicate_fn(quads, dist_thresh=dist_thresh)

    # 3. Inner Suppression
    quads = inner_fn(quads)

    return quads


