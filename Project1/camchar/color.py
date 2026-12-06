"""
Color analyzer, using code written for Assignments in this project.
"""
from __future__ import annotations

import colour
import cv2
import numpy as np

REF = colour.CCS_COLOURCHECKERS["ColorChecker24 - After November 2014"]
NAMES = list(REF.data.keys())
XYZ_REF = colour.xyY_to_XYZ(np.array(list(REF.data.values())))   
WHITE_IDX, GRAY_IDX = 18, 21                                       
SRGB_TO_XYZ = colour.RGB_COLOURSPACES["sRGB"].matrix_RGB_to_XYZ


#  Lab and Delta E 
def lab(xyz, white_xyz):
    white_xyz = np.asarray(white_xyz, float)
    return colour.XYZ_to_Lab(np.asarray(xyz, float) / white_xyz[1], colour.XYZ_to_xy(white_xyz))


def delta_e00(xyz_meas, xyz_ref=XYZ_REF, white_idx=WHITE_IDX):
    xyz_meas = np.asarray(xyz_meas, float) * (xyz_ref[white_idx, 1] / xyz_meas[white_idx, 1])
    w = xyz_ref[white_idx]
    return colour.delta_E(lab(xyz_meas, w), lab(xyz_ref, w), method="CIE 2000")


# white balance and CCM 
def wb_gains(rgb, idx=GRAY_IDX):
    rgb = np.asarray(rgb, float)
    return rgb[idx, 1] / rgb[idx]


def fit_ccm(cam_rgb, xyz):
    M_T, *_ = np.linalg.lstsq(np.asarray(cam_rgb, float), np.asarray(xyz, float), rcond=None)
    return M_T.T


def column_angles_deg(Ma, Mb):
    ua, ub = Ma / np.linalg.norm(Ma, axis=0), Mb / np.linalg.norm(Mb, axis=0)
    return np.degrees(np.arccos(np.clip((ua * ub).sum(0), -1, 1)))


# finding the chart 
def detect_patches(img):
    Y = cv2.GaussianBlur(img.mean(2).astype(np.float32), (0, 0), 3)
    mask = (Y > np.percentile(Y, 20) * 1.8 + 0.002).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(mask)
    keep = [(cen[k], st[k, 4]) for k in range(1, n)
            if 1500 < st[k, 4] < 40000 and 0.7 < st[k, 2] / st[k, 3] < 1.4
            and st[k, 4] / (st[k, 2] * st[k, 3]) > 0.75]
    a_med = np.median([a for _, a in keep])
    pts = np.array([c for c, a in keep if 0.5 * a_med < a < 1.6 * a_med])
    d = pts[:, None] - pts[None]
    dist = np.hypot(d[..., 0], d[..., 1]); np.fill_diagonal(dist, np.inf)
    nn = d[np.arange(len(pts)), dist.argmin(1)]
    ang = np.median(np.arctan2(nn[:, 1], nn[:, 0]) % (np.pi / 2))
    ang = ang if ang < np.pi / 4 else ang - np.pi / 2
    rot = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    q = (pts - pts.mean(0)) @ rot.T
    step = np.median(dist.min(1))
    col = np.round((q[:, 0] - q[:, 0].min()) / step).astype(int)
    row = np.round((q[:, 1] - q[:, 1].min()) / step).astype(int)
    assert col.max() == 5 and row.max() == 3, f"grid not 6 x 4 (cols<= {col.max()}, rows<= {row.max()})"
    H, _ = cv2.findHomography(np.c_[col, row].astype(np.float32), pts.astype(np.float32), cv2.RANSAC, 5.0)
    gc, gr = np.meshgrid(np.arange(6), np.arange(4))
    c = cv2.perspectiveTransform(np.c_[gc.ravel(), gr.ravel()].astype(np.float32)[None], H)[0]
    return c.reshape(4, 6, 2), float(np.sqrt(a_med)), len(pts)


def patch_means(img, centres, size):
    half = int(size / 4)
    out = np.zeros((4, 6, 3)); boxes = np.zeros((4, 6, 4), int)
    for r in range(4):
        for c in range(6):
            x, y = np.round(centres[r, c]).astype(int)
            out[r, c] = img[y - half: y + half, x - half: x + half].mean(axis=(0, 1))
            boxes[r, c] = (x - half, y - half, 2 * half, 2 * half)
    return out, boxes


def to_reference_order(grid_vals, grid_boxes):
    best = None
    for k in (0, 2):
        v = np.rot90(grid_vals, k).reshape(24, 3); b = np.rot90(grid_boxes, k).reshape(24, 4)
        score = np.corrcoef(np.log(v.mean(1) + 1e-6), np.log(XYZ_REF[:, 1]))[0, 1]
        if best is None or score > best[0]:
            best = (score, 90 * k, v, b)
    return best


# the vendor's matrix, interpolated the way the DNG specification says
def dng_forward_matrix(meta, camera_neutral, iters=20):
    from .dng import ILLUMINANT_CCT
    t1, t2 = ILLUMINANT_CCT[meta["illuminant1"]], ILLUMINANT_CCT[meta["illuminant2"]]
    xy = np.array([0.3457, 0.3585])                         # start at D50
    g = 0.5
    for _ in range(iters):
        cct = float(colour.xy_to_CCT(xy, method="McCamy 1992"))
        g = float(np.clip((1 / cct - 1 / t2) / (1 / t1 - 1 / t2), 0, 1))
        CM = g * meta["color_matrix1"] + (1 - g) * meta["color_matrix2"]
        xyz = np.linalg.solve(CM, np.asarray(camera_neutral, float))
        xy = colour.XYZ_to_xy(xyz)
    FM = g * meta["forward_matrix1"] + (1 - g) * meta["forward_matrix2"]
    return FM, {"cct_K": cct, "weight_illuminant1": g, "white_xy": xy}
