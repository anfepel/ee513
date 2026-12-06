"""
Slanted edge MTF (ISO 12233 style) on one green plane of the raw mosaic.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import erfc


# Estimator
def edge_centroids(roi, window=8.0, smooth=1.5):
    roi = np.asarray(roi, float)
    smoothed = cv2.GaussianBlur(roi, (0, 0), sigmaX=smooth, sigmaY=0.01)
    coarse = np.argmax(np.abs(np.diff(smoothed, axis=1)), axis=1) + 0.5
    deriv = np.abs(np.diff(roi, axis=1))
    x = np.arange(deriv.shape[1]) + 0.5
    weight = np.where(np.abs(x[None, :] - coarse[:, None]) <= window, deriv, 0.0)
    total = weight.sum(axis=1)
    centers = np.full(roi.shape[0], np.nan)
    good = total > 1e-12
    centers[good] = (weight[good] * x).sum(axis=1) / total[good]
    return centers


def fit_edge_line(centers):
    rows = np.arange(len(centers))
    ok = np.isfinite(centers)
    slope, icpt = np.polyfit(rows[ok], centers[ok], 1)
    resid = centers - (slope * rows + icpt)
    ok &= np.abs(resid) < 3 * np.nanstd(resid[ok]) + 1e-9       
    slope, icpt = np.polyfit(rows[ok], centers[ok], 1)
    return slope, icpt


def slanted_edge_mtf(roi, bin_width=0.25, window=8.0):
    """MTF of a near-vertical slanted edge. Returns freq [cycles/input px], mtf, ESF, LSF, angle."""
    roi = np.asarray(roi, float)
    rows, cols = np.arange(roi.shape[0]), np.arange(roi.shape[1])
    slope, icpt = fit_edge_line(edge_centroids(roi, window=window))
    cos_t = 1 / np.sqrt(1 + slope ** 2)
    distance = ((cols[None, :] - (slope * rows + icpt)[:, None]) * cos_t).ravel() 
    values = roi.ravel()
    edges = np.arange(np.floor(distance.min()), np.ceil(distance.max()) + bin_width, bin_width)
    idx = np.clip(np.digitize(distance, edges) - 1, 0, len(edges) - 2)
    total = np.bincount(idx, weights=values, minlength=len(edges) - 1)
    count = np.bincount(idx, minlength=len(edges) - 1)
    esf_x = edges[:-1] + bin_width / 2
    keep = count > 0
    esf = np.interp(esf_x, esf_x[keep], total[keep] / count[keep])
    dense = count >= max(3, 0.2 * np.median(count[keep]))
    lo, hi = np.argmax(dense), len(dense) - np.argmax(dense[::-1])
    esf_x, esf = esf_x[lo:hi], esf[lo:hi]

    lsf = np.gradient(esf, esf_x)
    if esf[-1] < esf[0]:
        lsf = -lsf
    n_tail = max(5, len(lsf) // 20)
    lsf = lsf - np.median(np.concatenate([lsf[:n_tail], lsf[-n_tail:]]))
    near = np.abs(esf_x) <= window                   
    xc = esf_x[near][np.argmax(lsf[near])]
    half = min(xc - esf_x[0], esf_x[-1] - xc)
    win = np.where(np.abs(esf_x - xc) <= half, 0.5 * (1 + np.cos(np.pi * (esf_x - xc) / half)), 0.0)
    lsf_w = lsf * win
    spec = np.abs(np.fft.rfft(lsf_w))
    freq = np.fft.rfftfreq(len(lsf_w), d=bin_width)
    return {"freq": freq, "mtf": spec / spec[0], "esf_x": esf_x, "esf": esf, "lsf": lsf_w,
            "slope": slope, "angle_deg": float(np.degrees(np.arctan(slope)))}


def mtf50(freq, mtf):
    """Frequency of the first crossing of 0.5 (linear interpolation)."""
    below = np.where(np.asarray(mtf) < 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    return float(freq[i - 1] + (mtf[i - 1] - 0.5) * (freq[i] - freq[i - 1]) / (mtf[i - 1] - mtf[i]))


def mtf_at(freq, mtf, f0):
    return float(np.interp(f0, freq, mtf))


# Known answers for testing
def analytic_mtf50_gaussian(sigma):
    """MTF of a Gaussian PSF is exp(-2 pi^2 sigma^2 nu^2); it crosses 0.5 at sqrt(ln2 / (2 pi^2 sigma^2))."""
    return float(np.sqrt(np.log(2) / (2 * np.pi ** 2 * sigma ** 2)))


def synthetic_edge(h=256, w=128, angle_deg=5.0, sigma=1.0, lo=0.05, hi=0.30, noise=0.0, seed=0):
    """Near-vertical step edge blurred by a Gaussian PSF and point-sampled: an exact erfc profile."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    th = np.deg2rad(angle_deg)
    x_edge = (w - 1) / 2 + (y - (h - 1) / 2) * np.tan(th)
    d = (x - x_edge) * np.cos(th)
    img = lo + (hi - lo) * 0.5 * erfc(-d / (sigma * np.sqrt(2)))
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return img


def synthetic_square_target(h=600, w=800, side=220, angle_deg=5.0, sigma=1.0, center=None,
                            paper=0.3, ink=0.02):
    """Dark rotated square on bright paper, blurred by a Gaussian PSF: tests the square finder + ROIs."""
    cy, cx = (h / 2, w / 2) if center is None else center
    y, x = np.mgrid[0:h, 0:w].astype(float)
    th = np.deg2rad(angle_deg)
    u = (x - cx) * np.cos(th) + (y - cy) * np.sin(th)
    v = -(x - cx) * np.sin(th) + (y - cy) * np.cos(th)
    s = sigma * np.sqrt(2)
    inside_u = 0.5 * (erfc((u - side / 2) / s) - erfc((u + side / 2) / s))
    inside_v = 0.5 * (erfc((v - side / 2) / s) - erfc((v + side / 2) / s))
    return paper - (paper - ink) * inside_u * inside_v    


# Predicted MTF components
def mtf_diffraction(nu, nu_c):
    s = np.clip(np.asarray(nu, float) / nu_c, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(s) - s * np.sqrt(1 - s ** 2))


def mtf_pixel(nu, p_um):
    return np.abs(np.sinc(np.asarray(nu, float) * p_um))


# ROIS
def find_squares(plane, min_side=60, max_side=900):
    img = np.asarray(plane, np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    k = 2 * (max_side // 2) + 1
    bg = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 6)
    ratio = img / np.maximum(bg, 1e-6)
    mask = (ratio < 0.35).astype(np.uint8)
    n, labels, st, cen = cv2.connectedComponentsWithStats(mask)
    H, W = img.shape
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        if not (min_side ** 2 < area < max_side ** 2):
            continue
        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea) + np.array([x, y])
        rect = cv2.minAreaRect(c.astype(np.float32))
        (rw, rh) = rect[1]
        if min(rw, rh) <= 0 or not 0.8 < rw / rh < 1.25 or area / (rw * rh) < 0.9:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
        corners = approx if len(approx) == 4 else cv2.boxPoints(rect)
        out.append({"corners": np.asarray(corners, float), "center": np.asarray(cen[i], float),
                    "side": float(np.sqrt(area))})
    c0 = np.array([W / 2, H / 2])
    out.sort(key=lambda s: np.hypot(*(s["center"] - c0)))
    return out


def edge_rois(square, length_frac=0.64, max_width=130, width_frac=0.4):
    pts = square["corners"]
    side = square["side"]
    L = int(round(length_frac * side))
    Wd = int(round(min(max_width, width_frac * side)))
    centre = square["center"]
    rois = []
    for k in range(4):
        a, b = pts[k], pts[(k + 1) % 4]
        m = (a + b) / 2
        d = b - a
        vertical = abs(d[1]) > abs(d[0])
        rel = m - centre
        if vertical:
            label = "right" if rel[0] > 0 else "left"
            rois.append((int(m[1] - L / 2), int(m[0] - Wd / 2), L, Wd, False, label))
        else:
            label = "bottom" if rel[1] > 0 else "top"
            rois.append((int(m[1] - Wd / 2), int(m[0] - L / 2), Wd, L, True, label))
    return rois


def crop(plane, roi):
    r0, c0, h, w, transpose = roi[:5]
    sub = plane[r0:r0 + h, c0:c0 + w]
    return sub.T if transpose else sub


def name_square(square, shape):
    H, W = shape
    x, y = square["center"]
    if abs(x - W / 2) < 0.15 * W and abs(y - H / 2) < 0.15 * H:
        return "centre"
    return ("top" if y < H / 2 else "bottom") + "-" + ("left" if x < W / 2 else "right")
