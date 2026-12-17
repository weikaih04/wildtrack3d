"""Numpy-only geometry for HOT3D-Clips Aria RGB: Fisheye624 projection, pinhole rectification,
upright rotation and the model-AABB -> WildDet3D box mapping.

Prototype for ``convert_hot3d.py`` (phase 2); depends on numpy (+ cv2 only for ``remap``).
``check_hot3d.py`` validates it against the official implementations (hand_tracking_toolkit
``OVR624CameraModel`` / ``warp_image`` used by HOT3D ``clips/vis_clips.py``, and projectaria_tools
``FISHEYE624``); results are in ``WT3D_ROOT/raw/hot3d/_checks/consistency.json``.

Pixel conventions
-----------------
* official: HOT3D clips, hand_tracking_toolkit, projectaria_tools and ``cv2.remap`` put pixel
  centres on integer coordinates (hand_tracking_toolkit ``camera.py`` module docstring).
* WT3D-Video: pixel edges on integers, centres at +0.5 (TRACK3D_EVAL_DESIGN.md section 1).
  ``K_wt3d = K_official + 0.5`` on the principal point; focal lengths are unchanged.

Camera frames are OpenCV (x right, y down, z forward). Fisheye and rectified pinhole cameras share
the same frame (official ``clip_util.convert_to_pinhole_camera`` keeps ``T_world_from_eye``).
The upright camera rotates the image 90 degrees clockwise, exactly like the official
``np.rot90(image, k=3)`` in ``vis_clips.py``; its frame is ``R_UP_FROM_RAW @ raw``.
"""
from __future__ import annotations

import numpy as np

# x_up = -y_raw, y_up = x_raw, z_up = z_raw: the camera frame of an image rotated 90 deg clockwise.
R_UP_FROM_RAW = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def se3_from_dict(d):
    """{'quaternion_wxyz', 'translation_xyz'} -> 4x4 float64 (same as clip_util.se3_from_dict)."""
    q = np.asarray(d['quaternion_wxyz'], np.float64)
    w, x, y, z = q/np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                 [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                 [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    T[:3, 3] = d['translation_xyz']
    return T


def inv_se3(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


class Fisheye624:
    """Aria FISHEYE624 (FisheyeRadTanThinPrism) with one focal length.

    ``projection_params`` = [f, cx, cy, k0..k5, p0, p1, s0..s3] (15 values; cameras.json).
    For a camera point (x, y, z): r = |(x, y)|, theta = atan2(r, z),
    (a, b) = (x, y) / r * theta * (1 + k0 theta^2 + ... + k5 theta^12), rr = a^2 + b^2,
    a' = a + p0 (rr + 2 a^2) + 2 p1 a b + s0 rr + s1 rr^2,
    b' = b + p1 (rr + 2 b^2) + 2 p0 a b + s2 rr + s3 rr^2,
    pixel (official, integer centres) = f (a', b') + (cx, cy).
    """

    def __init__(self, params, width, height):
        p = np.asarray(params, np.float64)
        if p.shape != (15,):
            raise ValueError(f'expected 15 FISHEYE624 parameters, got {p.shape}')
        self.params = p
        self.f, self.cx, self.cy = p[0], p[1], p[2]
        self.k, self.p, self.s = p[3:9], p[9:11], p[11:15]
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_calibration(cls, calib):
        if calib['projection_model_type'] != 'CameraModelType.FISHEYE624' or len(calib['projection_params']) != 15:
            raise ValueError(f'not an Aria FISHEYE624 calibration: {calib["projection_model_type"]}')
        return cls(calib['projection_params'], calib['image_width'], calib['image_height'])

    def project(self, X, eps=2.0**-128):
        """Camera points [..., 3] -> official pixel coordinates [..., 2] (no validity checks)."""
        X = np.asarray(X, np.float64)
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        r = np.sqrt(x*x + y*y)
        theta = np.arctan2(r, z)
        t2 = theta*theta
        poly = np.zeros_like(t2)
        for k in self.k[::-1]:          # Horner: k0 + t2 (k1 + t2 (... + t2 k5))
            poly = k + t2*poly
        radial = 1.0 + t2*poly
        scale = theta*radial/np.maximum(r, eps)
        a, b = x*scale, y*scale
        rr = a*a + b*b
        p0, p1 = self.p
        s0, s1, s2, s3 = self.s
        ad = a + p0*(rr + 2*a*a) + 2*p1*a*b + s0*rr + s1*rr*rr
        bd = b + p1*(rr + 2*b*b) + 2*p0*a*b + s2*rr + s3*rr*rr
        return np.stack([self.f*ad + self.cx, self.f*bd + self.cy], -1)


def pinhole_K_official(fisheye, focal_scale=1.0):
    """Official ``clip_util.convert_to_pinhole_camera``: same size, f*scale, same (cx, cy)."""
    f = fisheye.f*focal_scale
    return np.array([[f, 0., fisheye.cx], [0., f, fisheye.cy], [0., 0., 1.]])


def pinhole_K_centered(fisheye):
    """Official HOT3D ``AriaDataProvider.get_undistorted_image`` pinhole: projectaria
    ``get_linear_camera_calibration(W, H, f)`` = same size and focal, principal point at the image
    centre ((W - 1) / 2, (H - 1) / 2) in the official convention (= (W / 2, H / 2) in WT3D)."""
    f = fisheye.f
    return np.array([[f, 0., (fisheye.width-1)/2], [0., f, (fisheye.height-1)/2], [0., 0., 1.]])


def rectify_maps(fisheye, K_official, width, height):
    """cv2.remap maps (official convention) warping the fisheye image to a pinhole camera
    with intrinsics ``K_official`` and the same camera frame (= hand_tracking_toolkit warp_image)."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays = np.stack([(u - K_official[0, 2])/K_official[0, 0], (v - K_official[1, 2])/K_official[1, 1],
                     np.ones_like(u)], -1)
    uv = fisheye.project(rays)
    return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)


def remap(image, maps, nearest=False):
    import cv2
    return cv2.remap(image, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_wt3d_K(K_official):
    K = np.array(K_official, np.float64)
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


def upright_K(K_wt3d, height):
    """Pinhole K (WT3D convention) of the image rotated 90 deg clockwise (np.rot90(img, k=3)).
    Rotated pixel (u', v') = (H - v, u) for an H-row source image."""
    fx, fy, cx, cy = K_wt3d[0, 0], K_wt3d[1, 1], K_wt3d[0, 2], K_wt3d[1, 2]
    return np.array([[fy, 0., height - cy], [0., fx, cx], [0., 0., 1.]])


def upright_image(image):
    return np.ascontiguousarray(np.rot90(image, k=3))


def model_aabb(info_entry):
    """models_info.json entry (meters, model frame) -> (aabb_min [3], aabb_size [3])."""
    lo = np.array([info_entry['min_x'], info_entry['min_y'], info_entry['min_z']], np.float64)
    size = np.array([info_entry['size_x'], info_entry['size_y'], info_entry['size_z']], np.float64)
    return lo, size


def box_from_model_aabb(aabb_min, aabb_size, T_cam_from_model):
    """Model-frame AABB + pose -> WildDet3D (center_cam, dimensions [W, H, L], R_cam).

    The box keeps the model axes (R_cam = R_cam_from_model). WildDet3D local axes are
    x = L, y = H, z = W, hence dimensions = [size_z, size_y, size_x]."""
    R = np.asarray(T_cam_from_model, np.float64)[:3, :3]
    t = np.asarray(T_cam_from_model, np.float64)[:3, 3]
    center = R @ (aabb_min + aabb_size/2) + t
    dimensions = np.array([aabb_size[2], aabb_size[1], aabb_size[0]])
    return center, dimensions, R


def aabb_corners_model(aabb_min, aabb_size, signs):
    """Model-frame AABB corners in a given sign order [8, 3] (signs over model x, y, z)."""
    return aabb_min + aabb_size/2 + np.asarray(signs, np.float64)*aabb_size/2
