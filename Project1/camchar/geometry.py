"""
Intrinsics and lens distortion (Zhang's method via OpenCV), with uncertainties.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rawpy

DIAG_35MM = float(np.hypot(36.0, 24.0))       # 43.27 mm
SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
INTRINSIC_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]


def load_gray(path, cache_dir=None):
    if cache_dir is not None:
        cp = Path(cache_dir) / (Path(path).stem + "_gray.png")
        if cp.exists():
            return cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, output_bps=8, user_flip=0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cp), gray)
    return gray


def board_object_points(inner=(9, 6), square_mm=20.0):
    objp = np.zeros((inner[0] * inner[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:inner[0], 0:inner[1]].T.reshape(-1, 2) * square_mm
    return objp


def detect_corners(gray, inner=(9, 6)):
    ok, corners = cv2.findChessboardCornersSB(gray, inner, flags=SB_FLAGS)
    return corners.astype(np.float32) if ok else None


def calibrate(object_points, image_points, image_size, flags=cv2.CALIB_FIX_K3):
    out = cv2.calibrateCameraExtended(object_points, image_points, tuple(int(v) for v in image_size),
                                      None, None, flags=flags)
    rms, K, dist, rvecs, tvecs, std_int, _std_ext, per_view = out
    std_int = np.asarray(std_int).ravel()
    vals = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *np.asarray(dist).ravel()[:4]]
    return {"rms": float(rms), "K": K, "dist": np.asarray(dist).ravel(), "rvecs": rvecs, "tvecs": tvecs,
            "values": dict(zip(INTRINSIC_NAMES, map(float, vals))),
            "std": dict(zip(INTRINSIC_NAMES, map(float, std_int[:8]))),
            "per_view_rms": np.asarray(per_view).ravel()}


def jackknife(object_points, image_points, image_size, flags=cv2.CALIB_FIX_K3):
    n = len(image_points)
    rows = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        r = calibrate([object_points[j] for j in keep], [image_points[j] for j in keep], image_size, flags)
        rows.append([r["values"][k] for k in INTRINSIC_NAMES] + [r["rms"]])
    rows = np.array(rows)
    std = np.sqrt((n - 1) / n * ((rows - rows.mean(0)) ** 2).sum(0))
    return rows, dict(zip(INTRINSIC_NAMES + ["rms"], map(float, std)))


def residuals(cal, object_points, image_points):
    pos, res = [], []
    for objp, imgp, rv, tv in zip(object_points, image_points, cal["rvecs"], cal["tvecs"]):
        proj, _ = cv2.projectPoints(objp, rv, tv, cal["K"], cal["dist"])
        d, p = np.asarray(imgp).reshape(-1, 2), np.asarray(proj).reshape(-1, 2)
        pos.append(d)
        res.append(d - p)
    return np.concatenate(pos), np.concatenate(res)


def pitch_from_exif(f_mm, f35_mm, width, height):
    crop = f35_mm / f_mm
    return 1000 * (DIAG_35MM / crop) / np.hypot(width, height)


def line_rms(pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    c = p - p.mean(0)
    _, s, _ = np.linalg.svd(c, full_matrices=False)
    return float(s[-1] / np.sqrt(len(p)))


def undistort_points(pts, K, dist):
    return cv2.undistortPoints(np.asarray(pts, np.float32).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def straightness(image_points, K, dist, inner=(9, 6)):
    out = []
    for v, imgp in enumerate(image_points):
        grid = imgp.reshape(inner[1], inner[0], 2)
        for r in range(inner[1]):
            row = grid[r]
            und = undistort_points(row, K, dist)
            dist_pp = float(np.hypot(*(row.mean(0) - K[[0, 1], [2, 2]])))
            out.append((v, r, dist_pp, line_rms(row), line_rms(und)))
    return np.array(out, dtype=float)


def opencv_k_from_dng_warp(kr, f_px, max_corner_dist_px):
    s = f_px / max_corner_dist_px
    return kr[1] * s ** 2 / kr[0], kr[2] * s ** 4 / kr[0], kr[3] * s ** 6 / kr[0]
