"""
Poisson-Gaussian noise model by the photon transfer curve, dark current,
SNR, and dynamic range.
"""
from __future__ import annotations

import numpy as np


# Photon Transfer
def ptc_points(frame_pairs, black):
    m, vp, vs = [], [], []
    for a, b in frame_pairs:
        a = np.asarray(a, float); b = np.asarray(b, float)
        m.append((a.mean() + b.mean()) / 2 - black)
        vp.append(np.var(a - b) / 2)
        vs.append(a.var())
    return np.array(m), np.array(vp), np.array(vs)


def fit_ptc(mean, var, full_scale, frac=0.70, n_pix=128 * 128):
    mean, var = np.asarray(mean, float), np.asarray(var, float)
    ok = mean < frac * full_scale
    sig = np.maximum(var[ok], 1e-6) * np.sqrt(2 / (n_pix - 1))
    (K, c), cov = np.polyfit(mean[ok], var[ok], 1, w=1 / sig, cov="unscaled")
    resid = (var[ok] - (K * mean[ok] + c)) / sig
    dof = max(ok.sum() - 2, 1)
    chi2r = float((resid ** 2).sum() / dof)
    cov = cov * max(chi2r, 1.0)
    dK, dc = np.sqrt(np.diag(cov))
    cpos = max(c, 1e-12)
    read = np.sqrt(cpos) / K
    J = np.array([-np.sqrt(cpos) / K ** 2, 1 / (2 * np.sqrt(cpos) * K)])
    dread = float(np.sqrt(J @ cov @ J))
    return {"K": float(K), "dK": float(dK), "c": float(c), "dc": float(dc), "read": float(read),
            "dread": dread, "used": ok, "chi2r": chi2r, "cov": cov}


def apparent_gain(mean, var, c):
    """(var - intercept) / mean per point: constant if the chain is linear."""
    return (np.asarray(var) - c) / np.maximum(np.asarray(mean), 1e-9)


# Derived quantities
def snr_model(mu_e, read_e):
    mu_e = np.asarray(mu_e, float)
    return mu_e / np.sqrt(mu_e + read_e ** 2)


def dynamic_range(full_scale_dn, fit):
    K, read = fit["K"], fit["read"]
    nsat = full_scale_dn / K
    dnsat = nsat * fit["dK"] / K
    ratio = full_scale_dn / np.sqrt(fit["c"])
    dr = np.log2(ratio)
    ddr = 0.5 * fit["dc"] / fit["c"] / np.log(2)
    mu1 = (1 + np.sqrt(1 + 4 * read ** 2)) / 2        
    dr_snr1 = np.log2(nsat / mu1)
    return {"full_well_e": nsat, "dfull_well_e": dnsat, "dr_stops": float(dr), "ddr_stops": float(ddr),
            "dr_db": float(20 * np.log10(ratio)), "ddr_db": float(20 * np.log10(2) * ddr),
            "dr_snr1_stops": float(dr_snr1), "mu_snr1_e": float(mu1), "knee_e": read ** 2}


def dark_current(times_s, dark_dn_above_black, K, dK):
    """Slope of dark signal vs exposure time (DN/s) -> e-/s, with fit and gain uncertainty."""
    t = np.asarray(times_s, float); d = np.asarray(dark_dn_above_black, float)
    if len(np.unique(t)) < 2:
        return None
    if len(t) > 2:
        (slope, icpt), cov = np.polyfit(t, d, 1, cov=True)
        dslope = float(np.sqrt(cov[0, 0]))
    else:
        slope, icpt = np.polyfit(t, d, 1); dslope = np.nan
    e = slope / K
    de = abs(e) * np.sqrt((dslope / slope) ** 2 + (dK / K) ** 2)
    return {"slope_dn_s": float(slope), "dslope_dn_s": dslope, "intercept_dn": float(icpt),
            "dark_e_s": float(e), "ddark_e_s": float(de)}


# Simulated sensor for tests. Idea suggested from feedback by AI tool
def simulate_pair(mean_e, K=0.27, read_e=6.0, black=528.0, white=4095.0, prnu=0.01,
                  shape=(128, 128), seed=0):
    rng = np.random.default_rng(seed)
    pattern = 1 + prnu * np.random.default_rng(12345).standard_normal(shape)   
    frames = []
    for _ in range(2):
        e = rng.poisson(mean_e * pattern) + rng.normal(0, read_e, shape)
        dn = np.round(K * e + black)
        frames.append(np.clip(dn, 0, white))
    return frames[0], frames[1]
