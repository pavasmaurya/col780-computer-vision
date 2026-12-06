import numpy as np
import cv2

class MathUtils:
    @staticmethod
    def compute_homography(src_pts, dst_pts):
        if len(src_pts) < 4 or len(dst_pts) < 4: return np.eye(3)
        A = []
        for i in range(len(src_pts)):
            X, Y = src_pts[i][0], src_pts[i][1]
            u, v = dst_pts[i][0], dst_pts[i][1]
            A.append([-X, -Y, -1, 0, 0, 0, X*u, Y*u, u])
            A.append([0, 0, 0, -X, -Y, -1, X*v, Y*v, v])
        U, S, Vh = np.linalg.svd(np.array(A))
        L = Vh[-1, :] 
        H = L.reshape(3, 3)
        if H[2, 2] != 0: H = H / H[2, 2]
        return H

    @staticmethod
    def get_projection_matrix(H, K):
        K_inv = np.linalg.inv(K)
        B = np.dot(K_inv, H)
        b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
        
        norm1 = np.linalg.norm(b1)
        norm2 = np.linalg.norm(b2)
        if norm1 == 0 or norm2 == 0: return None, None
        ratio = norm1 / norm2
        # Allow a bit more flexibility (0.5 to 2.0) but reject extremes
        if ratio < 0.5 or ratio > 2.0: return None, None 

        scale = (norm1 + norm2) / 2.0
        r1 = b1 / scale
        r2 = b2 / scale
        t  = b3 / scale
        
        r3 = np.cross(r1, r2) 
        Q = np.column_stack((r1, r2, r3))
        u, s, vt = np.linalg.svd(Q)
        R = np.dot(u, vt)
        if np.linalg.det(R) < 0: R = -R 


        if t[2] < 0: t *= -1; R *= -1


        min_depth = 2.0 
        if t[2] < min_depth: 

            t[2] = max(t[2], min_depth)

        Extrinsics = np.column_stack((R, t))
        P = np.dot(K, Extrinsics)
        return P, Extrinsics

    @staticmethod
    def estimate_K(width, height, fov_deg=60.0):
        fov_rad = np.deg2rad(fov_deg)
        f = (width / 2) / np.tan(fov_rad / 2)

        K = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1]], dtype=np.float32)
        return K
    
class OBJLoader:
    def __init__(self, filename):
        self.vertices = []
        self.faces = []
        self.load_model(filename)

    def load_model(self, filename):
        with open(filename, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                if parts[0] == 'v':
                    self.vertices.append([float(x) for x in parts[1:4]])
                elif parts[0] == 'f':
                    face = []
                    for item in parts[1:]:
                        idx = int(item.split('/')[0]) - 1
                        face.append(idx)
                    self.faces.append(face)
        self.vertices = np.array(self.vertices)

class ModelTransformer:
    @staticmethod
    def transform_for_ar_tag(vertices, target_size=1.0, rotation_offset_deg=0):
        if len(vertices) == 0: return vertices
        

        verts = vertices.copy()

        R_x = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) 
        verts = np.dot(verts, R_x.T)

        theta = np.deg2rad(rotation_offset_deg)
        c, s = np.cos(theta), np.sin(theta)
        R_z = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])
        verts = np.dot(verts, R_z.T)

        # 3. Scale
        min_v = np.min(verts, axis=0)
        max_v = np.max(verts, axis=0)
        current_max_dim = max(max_v[0] - min_v[0], max_v[1] - min_v[1])
        if current_max_dim == 0: current_max_dim = 1.0
        scale = target_size / current_max_dim
        verts *= scale

        # 4. Center & Ground
        min_v = np.min(verts, axis=0)
        max_v = np.max(verts, axis=0)
        center_x = (min_v[0] + max_v[0]) / 2.0
        center_y = (min_v[1] + max_v[1]) / 2.0
        min_z = min_v[2]
        
        shift = np.array([center_x, center_y, min_z])
        verts -= shift
        
        # 5. Invert Z (Since our projection math defines Z-axis pointing DOWN)
        verts[:, 2] *= -1 
        
        return verts
    
class ManualRasterizer:
    @staticmethod
    def fill_polygon(img, vertices, color):
        if len(vertices) < 3: return img
        min_y = max(0, int(np.min(vertices[:, 1])))
        max_y = min(img.shape[0] - 1, int(np.max(vertices[:, 1])))
        if min_y >= max_y: return img

        edges = []
        for i in range(len(vertices)):
            p1 = vertices[i]
            p2 = vertices[(i + 1) % len(vertices)]
            if p1[1] != p2[1]:
                edges.append((p1, p2))

        for y in range(min_y, max_y + 1):
            intersects = []
            for p1, p2 in edges:
                if (p1[1] <= y < p2[1]) or (p2[1] <= y < p1[1]):
                    x = p1[0] + (y - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                    intersects.append(int(x))
            intersects.sort()
            for i in range(0, len(intersects), 2):
                if i + 1 < len(intersects):
                    x1 = max(0, intersects[i])
                    x2 = min(img.shape[1], intersects[i+1])
                    if x2 > x1:
                        img[y, x1:x2] = color
        return img

class ARRenderer:
    def __init__(self, obj_path, K, tag_size=4.0):
        raw_loader = OBJLoader(obj_path)
        self.raw_vertices = raw_loader.vertices
        self.faces = raw_loader.faces
        self.K = K
        self.tag_size = tag_size
        
 
        self.base_rotation = -90 
        
        self.vertices = ModelTransformer.transform_for_ar_tag(
            self.raw_vertices, 
            target_size=self.tag_size, 
            rotation_offset_deg=self.base_rotation
        )

    def is_detection_safe(self, corners, img_shape):
        """1. Input Check: Reject tags touching the image border"""
        h, w = img_shape[:2]
        margin = 15 # Increased safety margin
        for x, y in corners:
            if x < margin or x > w - margin or y < margin or y > h - margin:
                return False
        return True

    def is_projection_sane(self, screen_pts, tag_corners):
        """2. Output Check: Reject 'Giant Wolves'"""
        # Calculate Tag Diagonal (in pixels)
        tag_pts = np.array(tag_corners)
        tag_diag = np.linalg.norm(tag_pts[0] - tag_pts[2]) # TL to BR
        
        # Calculate Projected Wolf Diagonal (Bounding Box)
        min_x, max_x = np.min(screen_pts[:, 0]), np.max(screen_pts[:, 0])
        min_y, max_y = np.min(screen_pts[:, 1]), np.max(screen_pts[:, 1])
        wolf_diag = np.sqrt((max_x - min_x)**2 + (max_y - min_y)**2)
        
        if wolf_diag > 2.5 * tag_diag:
            return False
            
        return True

    def render(self, frame, tag_corners, tag_orientation):
        # 1. Edge Safety Check
        if not self.is_detection_safe(tag_corners, frame.shape):
            return frame 

        s = self.tag_size
        world_pts = np.array([[-s/2, -s/2, 0], [ s/2, -s/2, 0], [ s/2,  s/2, 0], [-s/2,  s/2, 0]], dtype=np.float32)

        # 2. Orientation
        shift = tag_orientation 
        world_pts = np.roll(world_pts, shift, axis=0)

        # 3. Compute P
        H = MathUtils.compute_homography(world_pts[:, :2], np.array(tag_corners, dtype=np.float32))
        P, Extrinsics = MathUtils.get_projection_matrix(H, self.K)
        
        if P is None: return frame 

        # 4. Project Vertices
        ones = np.ones((len(self.vertices), 1))
        verts_homo = np.hstack((self.vertices, ones))
        proj_homo = np.dot(P, verts_homo.T)
        
        Z = proj_homo[2, :]
        Z[Z == 0] = 0.001
        screen_pts = np.vstack((proj_homo[0, :]/Z, proj_homo[1, :]/Z)).T
        

        if not self.is_projection_sane(screen_pts, tag_corners):
            return frame # Skip this frame, it's a giant glitch

        # 5. Render (Painter's Algo)
        cam_verts = np.dot(Extrinsics, verts_homo.T).T
        face_depths = []
        light_dir = np.array([0.5, -1.0, -0.5]) 
        light_dir /= np.linalg.norm(light_dir)
        
        for face in self.faces:
            v0, v1, v2 = cam_verts[face[0]], cam_verts[face[1]], cam_verts[face[2]]
            z_avg = (v0[2] + v1[2] + v2[2]) / 3.0
            
            # Optimization: Skip faces behind the camera
            if z_avg < 0: continue

            edge1 = v1 - v0; edge2 = v2 - v0
            normal = np.cross(edge1, edge2)
            norm_len = np.linalg.norm(normal)
            
            intensity = 0.5
            if norm_len > 0:
                normal /= norm_len
                if np.dot(normal, [0,0,1]) > 0: normal = -normal
                intensity = 0.3 + 0.7 * max(0, abs(np.dot(normal, light_dir)))
            
            face_depths.append((z_avg, face, intensity))
            
        face_depths.sort(key=lambda x: x[0], reverse=True)
        
        for _, face, intensity in face_depths:
            pts = np.array([screen_pts[i] for i in face], dtype=np.int32)
            val = int(255 * intensity)
            ManualRasterizer.fill_polygon(frame, pts, (val, val, val))
            
        return frame
class DebugRenderer:
    def __init__(self, K, tag_size=4.0):
        self.K = K
        self.tag_size = tag_size

    def render_debug(self, frame, tag_corners, tag_orientation):
        s = self.tag_size
        # Tag in World Coords (Centered)
        world_pts = np.array([
            [-s/2, -s/2, 0], [ s/2, -s/2, 0],
            [ s/2,  s/2, 0], [-s/2,  s/2, 0]
        ], dtype=np.float32)
        
        # Orientation adjustment
        world_pts = np.roll(world_pts, -tag_orientation, axis=0)
        
        # Compute P
        H = MathUtils.compute_homography(world_pts[:, :2], np.array(tag_corners, dtype=np.float32))
        P, Extrinsics = MathUtils.get_projection_matrix(H, self.K)
        
 
        # Origin, X-end, Y-end, Z-end
        axis_len = s / 2.0
        axes_world = np.array([
            [0, 0, 0],          # Origin
            [axis_len, 0, 0],   # X axis (Red)
            [0, axis_len, 0],   # Y axis (Green)
            [0, 0, axis_len]    # Z axis (Blue - Should point UP)
        ])
        
        # Project Axes
        ones = np.ones((4, 1))
        axes_homo = np.dot(P, np.hstack((axes_world, ones)).T)
        Z_axes = axes_homo[2, :] + 1e-5
        X_axes = (axes_homo[0, :] / Z_axes).astype(int)
        Y_axes = (axes_homo[1, :] / Z_axes).astype(int)
        
        origin = (X_axes[0], Y_axes[0])
        pt_x   = (X_axes[1], Y_axes[1])
        pt_y   = (X_axes[2], Y_axes[2])
        pt_z   = (X_axes[3], Y_axes[3])
        
        # Draw Lines (Thick for visibility)
        cv2.line(frame, origin, pt_x, (0, 0, 255), 3) # Red = X
        cv2.line(frame, origin, pt_y, (0, 255, 0), 3) # Green = Y
        cv2.line(frame, origin, pt_z, (255, 0, 0), 3) # Blue = Z (UP)


        h_box = s 
        box_pts = np.array([
            [-s/2, -s/2, 0], [s/2, -s/2, 0], [s/2, s/2, 0], [-s/2, s/2, 0], # Base
            [-s/2, -s/2, h_box], [s/2, -s/2, h_box], [s/2, s/2, h_box], [-s/2, s/2, h_box] # Top
        ])
        
        box_homo = np.dot(P, np.hstack((box_pts, np.ones((8,1)))).T)
        Z_box = box_homo[2, :] + 1e-5
        screen_box = np.vstack((box_homo[0, :]/Z_box, box_homo[1, :]/Z_box)).T.astype(int)
        
        # Draw base
        for i in range(4):
            cv2.line(frame, tuple(screen_box[i]), tuple(screen_box[(i+1)%4]), (0, 255, 255), 2)
            cv2.line(frame, tuple(screen_box[i+4]), tuple(screen_box[(i+1)%4 + 4]), (0, 255, 255), 2) # Top
            cv2.line(frame, tuple(screen_box[i]), tuple(screen_box[i+4]), (0, 255, 255), 2) # Pillars

        return frame