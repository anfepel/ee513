"""

Datasheet can be obtained running

    python -m camchar.run --config config.json


Each stage can be run alone with --only geometry|mtf|noise|color.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import color as C
from . import dng, geometry as G, mtf as M, noise as N


COL, FULL = 3.4, 7.0
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.5, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.1, "lines.markersize": 3, "legend.frameon": False,
                     "axes.prop_cycle": plt.cycler(color=["#1f6fb2", "#e07b28", "#2e9e5b", "#c2373b", "#7b5ea7", "#6b7680"])})


def pm(v, u, nd=3):
    return [round(float(v), nd) if np.isfinite(v) else None, round(float(u), nd) if u is not None and np.isfinite(u) else None]


class Run:
    def __init__(self, cfg_path):
        self.cfg_path = Path(cfg_path).resolve()
        self.cfg = json.loads(self.cfg_path.read_text())
        base = self.cfg_path.parent
        self.p = lambda key: (base / self.cfg[key]).resolve()
        self.out = (base / self.cfg.get("out_dir", "results")).resolve()
        self.fig = self.out / "figures"; self.fig.mkdir(parents=True, exist_ok=True)
        self.cache = (base / self.cfg.get("cache_dir", "cache")).resolve(); self.cache.mkdir(exist_ok=True)
        self.res, self.log = {}, []

    def say(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); self.log.append(s)

    def files(self, key):
        return sorted(self.p(key).glob("*.dng")) + sorted(self.p(key).glob("*.DNG"))

    # Inventory
    def inventory(self):
        series = {k: self.files(k) for k in ("calibration_dir", "edge_dir", "flat_dir", "dark_dir", "color_dir")}
        inv, ids = {}, set()
        for k, fs in series.items():
            lid = dng.assert_one_camera(fs, k)
            ids.add(lid)
            ex = [dng.exif(f) for f in fs]
            inv[k] = {"n": len(fs), "lens_id": list(map(str, lid)),
                      "iso": sorted({e["iso"] for e in ex}), "exposure_s": sorted({round(e["exposure_s"], 5) for e in ex}),
                      "software": sorted({str(e["software"]) for e in ex})}
            self.say(f"[inventory] {k}: {len(fs)} files, lens_id OK, ISO {inv[k]['iso']}, t {inv[k]['exposure_s']}")
        assert len(ids) == 1, f"series come from different cameras: {ids}"
        e0 = dng.exif(series["edge_dir"][0])
        raw0 = dng.load_raw(series["edge_dir"][0])
        self.camera = {"make": e0["make"], "model": e0["model"], "lens_model": e0["lens_model"],
                       "f_mm": e0["f_mm"], "f35_mm": e0["f35_mm"], "N": e0["N"],
                       "width_px": raw0["bayer"].shape[1], "height_px": raw0["bayer"].shape[0],
                       "cfa": dng.cfa_layout(raw0), "black_dn": float(raw0["black"][0]), "white_dn": raw0["white"]}
        self.res["camera"] = {**self.camera, "lens_id": list(map(str, ids.pop())), "series": inv}
        self.say(f"[inventory] one camera across all series: {self.camera['lens_model']}, {self.camera['cfa']}, "
                 f"{self.camera['width_px']}x{self.camera['height_px']}")

    # 1 Geometry
    def geometry(self):
        inner = tuple(self.cfg["board_inner"]); sq = float(self.cfg["square_mm"])
        files = self.files("calibration_dir")
        objp = G.board_object_points(inner, sq)
        cdir = self.cache / f"corners_{inner[0]}x{inner[1]}"; cdir.mkdir(exist_ok=True)
        det = {}
        for f in files:                               
            cf = cdir / (f.stem + ".npy")
            if cf.exists():
                c = np.load(cf); c = None if c.size == 0 else c.astype(np.float32)
            else:
                t = time.time()
                c = G.detect_corners(G.load_gray(f, self.cache), inner)
                np.save(cf, np.zeros(0) if c is None else c)
                self.say(f"[geometry] {f.name}: {'found' if c is not None else 'NOT found'} ({time.time() - t:.0f} s)")
            if c is not None:
                det[f.name] = c
        used = [f for f in files if f.name in det]
        imgp = [det[f.name] for f in used]; objps = [objp] * len(imgp)
        W, H = self.camera["width_px"], self.camera["height_px"]
        cal = G.calibrate(objps, imgp, (W, H))
        jk_rows, jk_std = G.jackknife(objps, imgp, (W, H))
        unc = {k: max(cal["std"][k], jk_std[k]) for k in G.INTRINSIC_NAMES}
        pitch = G.pitch_from_exif(self.camera["f_mm"], self.camera["f35_mm"], W, H)
        pitch_rel = 0.5 / self.camera["f35_mm"]        
        st = G.straightness(imgp, cal["K"], cal["dist"], inner)
        far = st[:, 2] > np.percentile(st[:, 2], 75)
        pos, rres = G.residuals(cal, objps, imgp)
        meta = dng.vendor_metadata(files[0])
        vig = next((o for o in meta.get("opcodes3", []) if o["id"] == 3), None)
        v = cal["values"]
        self.say(f"[geometry] {len(used)}/{len(files)} views, RMS {cal['rms']:.3f} px; fx {v['fx']:.1f} ± {unc['fx']:.1f}, "
                 f"cx {v['cx']:.1f} ± {unc['cx']:.1f}, k1 {v['k1']:+.4f} ± {unc['k1']:.4f}, k2 {v['k2']:+.4f} ± {unc['k2']:.4f}")
        g = {"n_views_used": len(used), "n_views_total": len(files), "not_detected": [f.name for f in files if f.name not in det],
             "board_inner": list(inner), "square_mm": sq, "image_size_wh": [W, H],
             "rms_reprojection_px": round(cal["rms"], 4),
             "rms_reprojection_px_pm": pm(cal["rms"], jk_std["rms"], 4),
             "square_mm_measured": [sq, self.cfg.get("square_mm_uncertainty")],
             "per_view_rms_px": {f.name: round(float(r), 3) for f, r in zip(used, cal["per_view_rms"])},
             "std_opencv": cal["std"], "std_jackknife": jk_std,
             "pitch_um_exif_route": pm(pitch, pitch * pitch_rel, 4),
             "straightness_far_rows_px": {"before_median": float(np.median(st[far, 3])),
                                          "after_median": float(np.median(st[far, 4])),
                                          "before_all_median": float(np.median(st[:, 3])),
                                          "after_all_median": float(np.median(st[:, 4]))},
             "residual_rms_x_px": float(np.sqrt(np.mean(rres[:, 0] ** 2))),
             "residual_rms_y_px": float(np.sqrt(np.mean(rres[:, 1] ** 2)))}
        for k in G.INTRINSIC_NAMES:
            g[k] = pm(v[k], unc[k], 2 if k in ("fx", "fy", "cx", "cy") else 5)
        fx_mm = v["fx"] * pitch / 1000
        g["fx_mm"] = pm(fx_mm, fx_mm * np.hypot(pitch_rel, unc["fx"] / v["fx"]), 3)
        g["fy_mm"] = pm(v["fy"] * pitch / 1000, v["fy"] * pitch / 1000 * np.hypot(pitch_rel, unc["fy"] / v["fy"]), 3)
        g["f_mm_exif"] = self.camera["f_mm"]
        g["fx_over_fy"] = round(v["fx"] / v["fy"], 5)
        f0 = v["fx"]
        r_cov = float(np.max(np.hypot(pos[:, 0] - v["cx"], pos[:, 1] - v["cy"])))
        r_corner = float(np.hypot(max(v["cx"], W - v["cx"]), max(v["cy"], H - v["cy"])))
        def disp(k, r_px):                                 
            rn = r_px / f0
            return f0 * rn * (k[0] * rn ** 2 + k[1] * rn ** 4 + k[2] * rn ** 6)
        models = {}
        import cv2
        for name, flags in [("k1", cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3), ("k1,k2", cv2.CALIB_FIX_K3), ("k1,k2,k3", 0)]:
            cm = G.calibrate(objps, imgp, (W, H), flags=flags)
            d = cm["dist"]; k = (d[0], d[1], d[4] if len(d) > 4 else 0.0)
            models[name] = {"rms_px": round(cm["rms"], 4), "fx": round(cm["values"]["fx"], 1),
                            "k": [round(float(x), 4) for x in k],
                            "disp_at_covered_radius_px": round(float(disp(k, r_cov)), 1),
                            "disp_at_frame_corner_px": round(float(disp(k, r_corner)), 1)}
        g["coverage"] = {"max_corner_radius_px": round(r_cov, 0), "frame_corner_radius_px": round(r_corner, 0),
                         "covered_fraction_of_corner_radius": round(r_cov / r_corner, 3)}
        g["distortion_model_comparison"] = models
        dev = np.abs(jk_rows - jk_rows.mean(0))[:, 0]
        g["most_influential_view"] = {"file": used[int(np.argmax(dev))].name,
                                      "fx_without_it": round(float(jk_rows[int(np.argmax(dev)), 0]), 1)}
        self.say(f"[geometry] coverage {r_cov:.0f}/{r_corner:.0f} px; models " +
                 "; ".join(f"{n}: rms {m['rms_px']}, disp@cov {m['disp_at_covered_radius_px']} px, @corner {m['disp_at_frame_corner_px']} px" for n, m in models.items()))
        fig, ax = plt.subplots(figsize=(COL, 2.1))
        rr = np.linspace(0, r_corner, 200)
        for n, m in models.items():
            ax.plot(rr, disp(m["k"], rr), label=f"{n} (RMS {m['rms_px']:.3f} px)")
        ax.axvspan(r_cov, r_corner, color="0.85", lw=0, label="no corners detected")
        ax.axhline(0, c="k", lw=0.6)
        ax.set(xlabel="radius from principal point (px)", ylabel="radial displacement (px)", xlim=(0, r_corner))
        ax.legend(loc="lower left"); fig.savefig(self.fig / "geom_models.png"); plt.close(fig)
        if vig:
            g["vendor_vignette_center_px"] = [vig["center"][0] * W, vig["center"][1] * H]
            g["principal_point_minus_vendor_center_px"] = [v["cx"] - vig["center"][0] * W, v["cy"] - vig["center"][1] * H]
        self.res["geometry"] = g
        self._fig_geometry(files, used, imgp, cal, st, pos, rres, inner, jk_rows)

    def _fig_geometry(self, files, used, imgp, cal, st, pos, rres, inner, jk_rows):
        K, dist = cal["K"], cal["dist"]
        v_far = int(st[np.argmax(st[:, 2]), 0]); r_far = int(st[np.argmax(st[:, 2]), 1])
        f = used[v_far]
        gray = G.load_gray(f, self.cache)
        import cv2
        und = cv2.undistort(gray, K, dist)
        row = imgp[v_far].reshape(inner[1], inner[0], 2)[r_far]
        row_u = G.undistort_points(row, K, dist)
        def chord_dev(pts):                                 
            d = pts[-1] - pts[0]
            return np.cross(d, pts - pts[0]) / np.linalg.norm(d)
        board = imgp[v_far].reshape(-1, 2)
        x0, y0 = np.maximum(board.min(0) - 90, 0).astype(int)
        x1, y1 = np.minimum(board.max(0) + 90, gray.shape[::-1]).astype(int)
        fig = plt.figure(figsize=(COL, 2.8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.35, wspace=0.05)
        for k, (im, pts, t) in enumerate([(gray, row, "original"), (und, row_u, "undistorted")]):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(im[y0:y1, x0:x1], cmap="gray", extent=(x0, x1, y1, y0))
            ax.plot(pts[[0, -1], 0], pts[[0, -1], 1], "-", c="#00b7d8", lw=0.9)
            ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.2, c="#c2373b")
            ax.set_title(f"{t}\nmax {np.abs(chord_dev(pts)).max():.2f} px off the chord", fontsize=6.5); ax.axis("off")
        ax = fig.add_subplot(gs[1, :])
        ax.plot(chord_dev(row), "o-", c="#c2373b", label="original")
        ax.plot(chord_dev(row_u), "s-", c="#00a0c0", label="undistorted")
        ax.axhline(0, c="k", lw=0.6)
        ax.set(xlabel=f"corner along the row ({f.stem})", ylabel="distance from chord (px)")
        ax.legend(loc="best")
        fig.savefig(self.fig / "geom_undistort.png"); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
        sc = 150
        axes[0].quiver(pos[:, 0], pos[:, 1], rres[:, 0] * sc, rres[:, 1] * sc, angles="xy", scale_units="xy", scale=1, width=0.002)
        axes[0].set(xlim=(0, cal["K"][0, 2] * 2), ylim=(cal["K"][1, 2] * 2, 0), aspect="equal",
                    title=f"Reprojection residuals at their image positions (x{sc})", xlabel="x (px)", ylabel="y (px)")
        axes[0].plot(cal["K"][0, 2], cal["K"][1, 2], "+", c="tab:red", ms=12, mew=2, label="principal point")
        axes[0].legend(fontsize=7, loc="lower right")
        axes[1].bar(range(len(used)), cal["per_view_rms"])
        axes[1].axhline(cal["rms"], ls="--", c="k", lw=1, label=f"overall {cal['rms']:.3f} px")
        axes[1].set_xticks(range(len(used)), [u.stem[-3:] for u in used], fontsize=7)
        axes[1].set(xlabel="view", ylabel="RMS (px)", title="Per-view reprojection error"); axes[1].legend(fontsize=7)
        fig.savefig(self.fig / "geom_residuals.png"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(COL, 2.1))
        ax.plot(st[:, 2], st[:, 3], "o", ms=2.5, c="#c2373b", label="original")
        ax.plot(st[:, 2], st[:, 4], "s", ms=2.5, c="#00a0c0", label="undistorted")
        ax.set(xlabel="distance of board row from principal point (px)", ylabel="line-fit RMS (px)")
        ax.legend(loc="upper left")
        fig.savefig(self.fig / "geom_straightness.png"); plt.close(fig)

    # 2. MTF
    def mtf(self):
        files = self.files("edge_dir")
        lam = self.cfg.get("lambda_um", 0.55)
        p_um = self.res.get("geometry", {}).get("pitch_um_exif_route", [None])[0] or G.pitch_from_exif(
            self.camera["f_mm"], self.camera["f35_mm"], self.camera["width_px"], self.camera["height_px"])
        per = {}           
        frame0 = None
        for f in files:
            g = dng.green_plane(f)
            sqs = M.find_squares(g)
            assert len(sqs) >= 5, f"{f.name}: found {len(sqs)} squares"
            for s in sqs[:5]:
                name = M.name_square(s, g.shape)
                for roi in M.edge_rois(s):
                    r = M.slanted_edge_mtf(M.crop(g, roi))
                    rc = np.array([roi[1] + roi[3] / 2, roi[0] + roi[2] / 2]) 
                    per.setdefault(name, {}).setdefault(roi[5], []).append(
                        {"file": f.name, "res": r, "mtf50": M.mtf50(r["freq"], r["mtf"]),
                         "roi_xy": rc, "roi_r": float(np.hypot(*(rc - np.array(g.shape[::-1]) / 2)) / (np.hypot(*g.shape) / 2)),
                         "nyq": M.mtf_at(r["freq"], r["mtf"], 0.5), "angle": r["angle_deg"], "roi": roi,
                         "r_norm": float(np.hypot(*(s["center"] - np.array(g.shape[::-1]) / 2)) / (np.hypot(*g.shape) / 2))})
            if frame0 is None:
                frame0 = (f, g, sqs[:5])
        self.say(f"[mtf] {len(files)} captures, squares: {sorted(per)}")
        fgrid = np.linspace(0, 1.0, 401)
        out, curves = {}, {}
        for name, edges in per.items():
            ncap = min(len(v) for v in edges.values())
            m50 = np.mean([[e["mtf50"] for e in edges[k][:ncap]] for k in edges], axis=0)    
            nyq = np.mean([[e["nyq"] for e in edges[k][:ncap]] for k in edges], axis=0)
            curves[name] = np.mean([[np.interp(fgrid, e["res"]["freq"], e["res"]["mtf"]) for e in edges[k][:ncap]]
                                    for k in edges], axis=0)
            rn = float(np.mean([e["r_norm"] for k in edges for e in edges[k]]))
            out[name] = {"n_captures": int(ncap), "field_radius_norm": round(rn, 3),
                         "mtf50_cy_per_green_px": pm(m50.mean(), m50.std(ddof=1), 4),
                         "mtf50_cy_per_sensor_px": pm(m50.mean() / 2, m50.std(ddof=1) / 2, 4),
                         "mtf50_cy_per_mm": pm(1000 * m50.mean() / (2 * p_um), 1000 * m50.std(ddof=1) / (2 * p_um), 1),
                         "mtf50_over_green_nyquist": round(float(m50.mean() / 0.5), 3),
                         "mtf_at_green_nyquist": pm(nyq.mean(), nyq.std(ddof=1), 3),
                         "per_edge_mtf50_cy_per_green_px": {k: pm(np.mean([e["mtf50"] for e in v]), np.std([e["mtf50"] for e in v], ddof=1), 4)
                                                            for k, v in edges.items()},
                         "edge_angle_deg_range": [round(min(e["angle"] for v in edges.values() for e in v), 2),
                                                  round(max(e["angle"] for v in edges.values() for e in v), 2)],
                         "_m50": m50}
            self.say(f"[mtf] {name:13s} r={rn:.2f}  MTF50 {m50.mean():.3f} ± {m50.std(ddof=1):.3f} cy/green px, "
                     f"MTF@Nyq {nyq.mean():.3f}")
        c = out["centre"]["_m50"]
        corners = [k for k in out if k != "centre"]
        for k in corners:
            ratio = out[k]["_m50"] / c                             
            out[k]["mtf50_ratio_to_centre"] = pm(ratio.mean(), ratio.std(ddof=1), 3)
        allc = np.mean([out[k]["_m50"] for k in corners], axis=0)
        out_summary = {"corners_mean_mtf50_cy_per_green_px": pm(allc.mean(), allc.std(ddof=1), 4),
                       "corners_over_centre": pm((allc / c).mean(), (allc / c).std(ddof=1), 3)}
        nu_c = 1 / (lam * self.camera["N"])
        pred = {"lambda_um": lam, "pitch_um": round(p_um, 4), "nu_c_cy_per_um": round(nu_c, 4),
                "green_nyquist_cy_per_um": round(1 / (4 * p_um), 4),
                "pred_mtf_at_green_nyquist": round(float(M.mtf_diffraction(1 / (4 * p_um), nu_c) * M.mtf_pixel(1 / (4 * p_um), p_um)), 3)}
        for k in out:
            out[k].pop("_m50")
        edges_tbl = []
        for name, edges in per.items():
            for lab, lst in edges.items():
                v = np.array([e["mtf50"] for e in lst])
                edges_tbl.append({"square": name, "edge": lab, "r_norm": round(float(np.mean([e["roi_r"] for e in lst])), 3),
                                  "x_green_px": round(float(np.mean([e["roi_xy"][0] for e in lst])), 0),
                                  "mtf50": pm(v.mean(), v.std(ddof=1), 4)})
        rr = np.array([e["r_norm"] for e in edges_tbl]); mm = np.array([e["mtf50"][0] for e in edges_tbl])
        slope, icpt = np.polyfit(rr, mm, 1)
        xg = np.array([e["x_green_px"] for e in edges_tbl])
        left, right = mm[xg < 1008].mean(), mm[xg >= 1008].mean()
        out_summary["edges"] = edges_tbl
        out_summary["mtf50_vs_radius_linear_fit"] = {"slope_per_unit_r": round(float(slope), 3), "intercept": round(float(icpt), 3)}
        out_summary["left_half_vs_right_half_mean_mtf50"] = [round(float(left), 4), round(float(right), 4)]
        fig, ax = plt.subplots(figsize=(COL, 2.2))
        for e in edges_tbl:
            c = "#1f6fb2" if e["x_green_px"] < 1008 else "#e07b28"
            ax.errorbar(e["r_norm"], e["mtf50"][0], yerr=e["mtf50"][1], fmt="o", c=c, ms=3, capsize=1.5, elinewidth=0.7)
        ax.plot([0, 0.65], [icpt, icpt + 0.65 * slope], "k--", lw=0.8, label=f"fit, slope {slope:.2f} per unit r")
        ax.plot([], [], "o", c="#1f6fb2", label="left half of frame"); ax.plot([], [], "o", c="#e07b28", label="right half")
        ax.set(xlabel="field radius of the edge ROI (1 = frame corner)", ylabel="MTF50 (cy/px$_g$)", xlim=(0, 0.65))
        ax.legend(loc="upper right")
        fig.savefig(self.fig / "mtf_vs_radius.png"); plt.close(fig)
        self.res["mtf"] = {"units_note": "green plane G(0,1), sampled at 2p; Nyquist = 0.5 cy/green px = 1/(4p)",
                           "squares": out, **out_summary, "prediction_diffraction_x_pixel": pred}
        self._fig_mtf(frame0, per, curves, fgrid, out, p_um, nu_c)

    def _fig_mtf(self, frame0, per, curves, fgrid, out, p_um, nu_c):
        f, g, sqs = frame0
        pts = np.vstack([s["corners"] for s in sqs])
        x0, y0 = np.maximum(pts.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(pts.max(0) + 60, g.shape[::-1]).astype(int)
        fig, ax = plt.subplots(figsize=(COL, COL * (y1 - y0) / (x1 - x0)))
        ax.imshow(g[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=np.percentile(g, 99.5), extent=(x0, x1, y1, y0))
        for s in sqs:
            name = M.name_square(s, g.shape)
            for roi in M.edge_rois(s):
                r0, c0, h, w = roi[:4]
                ax.add_patch(plt.Rectangle((c0, r0), w, h, fill=False, ec="#c2373b", lw=0.7))
            short = "C" if name == "centre" else "".join(w[0].upper() for w in name.split("-"))
            ax.text(*s["center"], f"{short}\n{out[name]['mtf50_cy_per_green_px'][0]:.3f}", color="white",
                    ha="center", va="center", fontsize=6.5, weight="bold")
        ax.axis("off")
        fig.savefig(self.fig / "mtf_rois.png"); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
        f_um = fgrid / (2 * p_um)
        pred = M.mtf_diffraction(f_um, nu_c) * M.mtf_pixel(f_um, p_um)
        short = lambda k: "centre" if k == "centre" else "".join(w[0].upper() for w in k.split("-"))
        axes[0].plot(fgrid, pred, "k--", lw=0.9, label="diffraction × pixel")
        for name in ["centre"] + sorted(k for k in curves if k != "centre"):
            lw = 1.8 if name == "centre" else 0.9
            axes[0].plot(fgrid, curves[name].mean(0), lw=lw, label=f"{short(name)} (r = {out[name]['field_radius_norm']:.2f})")
        axes[0].axvline(0.5, ls=":", c="#c2373b", lw=0.9)
        axes[0].text(0.51, 0.97, "Nyquist", color="#c2373b", fontsize=6, va="top")
        axes[0].axhline(0.5, ls=":", c="0.5", lw=0.7)
        axes[0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="cycles per green-plane pixel", ylabel="MTF")
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.8, handlelength=1.4)
        names = ["centre"] + sorted(k for k in out if k != "centre")
        vals = [out[k]["mtf50_cy_per_green_px"] for k in names]
        axes[1].bar(range(len(names)), [v[0] for v in vals], yerr=[v[1] for v in vals], capsize=2, width=0.6,
                    error_kw={"elinewidth": 0.7}, color=["#2e9e5b"] + ["#1f6fb2"] * (len(names) - 1))
        axes[1].set_xticks(range(len(names)), [short(k) for k in names])
        axes[1].set(ylabel="MTF50 (cy/px$_g$)")
        sec = axes[1].secondary_yaxis("right", functions=(lambda x: 1000 * x / (2 * p_um), lambda y: y * 2 * p_um / 1000))
        sec.set_ylabel("cycles/mm"); sec.spines["right"].set_visible(True)
        fig.savefig(self.fig / "mtf_field.png"); plt.close(fig)

        e = per["centre"]["left"][0]["res"]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
        ax[0].plot(e["esf_x"], e["esf"], ".", ms=2); ax[0].set(xlim=(-10, 10), title="ESF (centre, left edge)", xlabel="px from edge")
        ax[1].plot(e["esf_x"], e["lsf"]); ax[1].set(xlim=(-10, 10), title="LSF (windowed)", xlabel="px from edge")
        ax[2].plot(e["freq"], e["mtf"]); ax[2].axvline(0.5, ls=":", c="tab:red"); ax[2].axhline(0.5, ls=":", c="gray")
        ax[2].set(xlim=(0, 1), ylim=(0, 1.05), title="MTF", xlabel="cy / green px")
        fig.savefig(self.fig / "mtf_esf_lsf.png"); plt.close(fig)

    # 3,4 Noise and dynamic range
    def noise(self):
        flats = self.files("flat_dir"); darks = self.files("dark_dir")
        pairs = list(zip(flats[0::2], flats[1::2]))
        raw0 = dng.load_raw(flats[0])
        _, black, site = dng.plane_dn(raw0, "G", 0)
        white = raw0["white"]; fs = white - black
        patches = []
        for a, b in pairs:
            pa = dng.center_patch(dng.green_plane(a, normalize=False) + black)
            pb = dng.center_patch(dng.green_plane(b, normalize=False) + black)
            patches.append((pa, pb))
        mean, vpair, vsingle = N.ptc_points(patches, black)
        mism = np.array([abs(pa.mean() - pb.mean()) / max(pa.mean() - black, 1e-9) for pa, pb in patches])
        fit = N.fit_ptc(mean, vpair, fs)
        fit_s = N.fit_ptc(mean, vsingle, fs)
        dr = N.dynamic_range(fs, fit)
        kapp = N.apparent_gain(mean, vpair, fit["c"])
        # dark frames
        dt, dd, dvar = [], [], []
        for f in darks:
            gd = dng.green_plane(f, normalize=False)
            dt.append(dng.exif(f)["exposure_s"]); dd.append(gd.mean()); dvar.append(dng.center_patch(gd).var())
        dc = N.dark_current(dt, dd, fit["K"], fit["dK"])
        shortest = int(np.argmin(dt))
        meta = dng.vendor_metadata(flats[0])
        Kv, rv = dng.noise_profile_to_gain_read(*meta["noise_profile"], fs) if "noise_profile" in meta else (np.nan, np.nan)
        self.say(f"[noise] {len(pairs)} pairs, {fit['used'].sum()} below 70%; K {fit['K']:.4f} ± {fit['dK']:.4f} DN/e-, "
                 f"read {fit['read']:.2f} ± {fit['dread']:.2f} e-, single-frame K {fit_s['K']:.4f}")
        self.say(f"[noise] DR {dr['dr_stops']:.2f} ± {dr['ddr_stops']:.2f} stops, full well {dr['full_well_e']:.0f} e-; "
                 f"dark {dc and dc['dark_e_s']:.2f} e-/s; vendor K {Kv:.3f}, read {rv:.2f}")
        self.res["noise"] = {
            "patch": "128 x 128 green G(0,1) at frame centre", "n_pairs": len(pairs), "n_used_below_70pct": int(fit["used"].sum()),
            "black_dn": black, "white_dn": white, "iso": sorted({dng.exif(f)["iso"] for f in flats}),
            "pair_mean_mismatch_max_pct": round(100 * float(mism[1:].max()), 3),
            "conversion_gain_dn_per_e": pm(fit["K"], fit["dK"], 4), "e_per_dn": pm(1 / fit["K"], fit["dK"] / fit["K"] ** 2, 3),
            "read_noise_e": pm(fit["read"], fit["dread"], 2), "intercept_dn2": pm(fit["c"], fit["dc"], 3),
            "fit_reduced_chi2": round(fit["chi2r"], 2),
            "single_frame_gain_dn_per_e": pm(fit_s["K"], fit_s["dK"], 4),
            "single_frame_bias_pct": round(100 * (fit_s["K"] - fit["K"]) / fit["K"], 1),
            "apparent_gain_range": [round(float(kapp[1:].min()), 3), round(float(kapp[1:].max()), 3)],
            "shortest_dark_variance_dn2": round(float(dvar[shortest]), 3), "shortest_dark_s": dt[shortest],
            "snr_knee_e": round(dr["knee_e"], 1), "snr_knee_dn": round(dr["knee_e"] * fit["K"], 2),
            "full_well_e": pm(dr["full_well_e"], dr["dfull_well_e"], 0),
            "dark_current_e_per_s": pm(dc["dark_e_s"], dc["ddark_e_s"], 2) if dc else None,
            "dark_exposures_s": sorted(set(round(t, 4) for t in dt)),
            "dark_frames": [{"t_s": t, "mean_above_black_dn": round(float(m), 3)} for t, m in zip(dt, dd)],
            "vendor_noise_profile": {"S_O": meta.get("noise_profile"), "gain_dn_per_e": round(float(Kv), 4), "read_noise_e": round(float(rv), 2),
                                     "intercept_dn2": round(float(meta["noise_profile"][1] * fs ** 2), 2) if "noise_profile" in meta else None},
            "points": {"mean_dn": mean.round(3).tolist(), "var_pair_dn2": vpair.round(3).tolist(), "var_single_dn2": vsingle.round(3).tolist(),
                       "used": fit["used"].tolist()}}
        self.res["dynamic_range"] = {
            "criterion": "floor = read noise (SNR = 1 at the floor, engineering DR); top = ADC clip (W - B)",
            "stops": pm(dr["dr_stops"], dr["ddr_stops"], 2), "dB": pm(dr["dr_db"], dr["ddr_db"], 1),
            "alt_floor_snr_exactly_1_stops": round(dr["dr_snr1_stops"], 2),
            "full_well_e": pm(dr["full_well_e"], dr["dfull_well_e"], 0)}
        self._fig_noise(mean, vpair, vsingle, fit, fit_s, fs, kapp, dt, dd, black, dc, dr)

    def _fig_noise(self, mean, vpair, vsingle, fit, fit_s, fs, kapp, dt, dd, black, dc, dr):
        u = fit["used"]; xs = np.linspace(0, mean.max() * 1.03, 200)
        fig, axes = plt.subplots(2, 1, figsize=(COL, 3.5), gridspec_kw={"hspace": 0.42})
        for ax in axes:
            ax.plot(mean[u], vpair[u], "o", c="#1f6fb2", label="pairs, fitted")
            ax.plot(mean[~u], vpair[~u], "s", mfc="none", c="0.5", label="pairs, > 70 % (excluded)")
        axes[0].plot(mean, vsingle, "^", c="#e07b28", label="single frame")
        axes[0].plot(xs, fit["K"] * xs + fit["c"], "k-", lw=0.9, label=f"pair fit: K = {fit['K']:.3f} DN/e⁻")
        axes[0].plot(xs, fit_s["K"] * xs + fit_s["c"], "--", c="#e07b28", lw=0.9, label=f"single-frame fit: K = {fit_s['K']:.3f}")
        axes[0].axvline(0.7 * fs, ls=":", c="#c2373b", lw=0.8)
        axes[0].set(xlabel="mean above black (DN)", ylabel="variance (DN²)")
        axes[0].legend(loc="upper left")
        axes[1].loglog(xs[1:], fit["K"] * xs[1:] + fit["c"], "k-", lw=0.9, label="model K·μ + K²σr²")
        axes[1].axhline(fit["c"], ls=":", c="#e07b28", lw=0.9, label="read floor K²σr²")
        axes[1].loglog(xs[1:], fit["K"] * xs[1:], "--", c="#2e9e5b", lw=0.9, label="shot term, slope 1")
        axes[1].set(xlabel="mean above black (DN)", ylabel="variance (DN²)"); axes[1].legend(loc="upper left")
        fig.savefig(self.fig / "noise_ptc.png"); plt.close(fig)

        e = mean[mean > 0] / fit["K"]; snr = mean[mean > 0] / np.sqrt(vpair[mean > 0])
        ea = np.logspace(np.log10(max(e.min() * 0.5, 0.3)), np.log10(dr["full_well_e"]), 300)
        fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1), gridspec_kw={"wspace": 0.42})
        axes[0].loglog(e, snr, "o", c="#1f6fb2", label="measured (pairs)")
        axes[0].loglog(ea, N.snr_model(ea, fit["read"]), "k-", label="μ/√(μ+σr²)")
        axes[0].loglog(ea, np.sqrt(ea), "--", c="tab:green", lw=1, label="photon limit √μ")
        axes[0].loglog(ea, ea / fit["read"], ":", c="tab:orange", label="read limit μ/σr")
        axes[0].axvline(dr["knee_e"], c="gray", lw=1); axes[0].text(dr["knee_e"] * 1.2, 0.2, f"knee {dr['knee_e']:.0f} e⁻", color="gray")
        axes[0].set(xlabel="signal (e⁻)", ylabel="SNR", ylim=(0.1, None), title="SNR vs signal"); axes[0].legend(loc="upper left")
        axes[1].semilogx(mean[1:], kapp[1:], "o-", c="#1f6fb2"); axes[1].axhline(fit["K"], c="k", lw=0.8)
        axes[1].axhspan(fit["K"] - fit["dK"], fit["K"] + fit["dK"], color="gray", alpha=0.2)
        axes[1].set(xlabel="mean above black (DN)", ylabel="(var − c)/mean (DN/e⁻)", title="Apparent gain per pair")
        axes[2].plot(dt, np.array(dd), "o", ms=3, c="#1f6fb2")      
        if dc:
            tt = np.linspace(0, max(dt) * 1.05, 20)
            axes[2].plot(tt, dc["slope_dn_s"] * tt + dc["intercept_dn"], "k-", lw=0.9, label=f"{dc['slope_dn_s']:.2f} DN/s = {dc['dark_e_s']:.1f} e⁻/s")
            axes[2].legend(loc="upper left")
        axes[2].set(xlabel="exposure (s)", ylabel="frame mean − black (DN)", title="Dark signal (lens covered)")
        fig.savefig(self.fig / "noise_snr_dark.png"); plt.close(fig)

    # 5. Color
    def color(self):
        import cv2
        d = self.p("color_dir"); rnd = int(self.cfg.get("color_round", 1))
        charts = sorted(d.glob(f"ILU{rnd}_[0-9].dng"))
        white = d / f"ILU{rnd}_W.dng"
        w = dng.quarter_rgb(white)
        sm = np.dstack([cv2.GaussianBlur(w[..., k].astype(np.float32), (0, 0), 8) for k in range(3)])
        flat = sm / dng.center_patch(sm, 150).mean(axis=(0, 1))
        rows = []
        meta = dng.vendor_metadata(charts[0])
        for f in charts:
            q = dng.quarter_rgb(f)
            assert q.max() < 0.98, f"{f.name}: pixels at the white level; patch values would be clipped"
            img = q / flat
            cen, size, nfound = C.detect_patches(img)
            vals, boxes = C.patch_means(img, cen, size)
            score, rot, rgb, boxes = C.to_reference_order(vals, boxes)
            neutral_ok = bool(np.all(np.diff(rgb[18:24].mean(1)) < 0))
            gains = C.wb_gains(rgb); bal = rgb * gains
            Mx = C.fit_ccm(bal, C.XYZ_REF)
            FM, fminfo = C.dng_forward_matrix(meta, rgb[C.GRAY_IDX] / rgb[C.GRAY_IDX, 1])
            rows.append({"file": f.name, "rot": rot, "score": float(score), "neutral_ok": neutral_ok, "gains": gains, "M": Mx, "bal": bal,
                         "before": C.delta_e00(bal @ C.SRGB_TO_XYZ.T), "after": C.delta_e00(bal @ Mx.T),
                         "vendor": C.delta_e00(bal @ FM.T), "fm": FM, "fminfo": fminfo, "img": img, "boxes": boxes})
            self.say(f"[color] {f.name}: rot {rot}, neutrals ok {neutral_ok}, mean ΔE00 before {rows[-1]['before'].mean():.2f} "
                     f"after {rows[-1]['after'].mean():.2f} vendor FM {rows[-1]['vendor'].mean():.2f} (CCT {fminfo['cct_K']:.0f} K)")
        B = np.array([r["before"] for r in rows]); A = np.array([r["after"] for r in rows]); V = np.array([r["vendor"] for r in rows])
        loo = []
        for i in range(len(rows)):
            tr = [j for j in range(len(rows)) if j != i]
            Mtr = C.fit_ccm(np.vstack([rows[j]["bal"] for j in tr]), np.vstack([C.XYZ_REF] * len(tr)))
            loo.append(C.delta_e00(rows[i]["bal"] @ Mtr.T))
        L = np.array(loo)
        per_patch = [{"patch": i + 1, "name": C.NAMES[i], "before": pm(B[:, i].mean(), B[:, i].std(ddof=1), 2),
                      "after": pm(A[:, i].mean(), A[:, i].std(ddof=1), 2), "vendor_forward_matrix": pm(V[:, i].mean(), V[:, i].std(ddof=1), 2)}
                     for i in range(24)]
        worst_i = int(np.argmax(A.mean(0))); worst_b = int(np.argmax(B.mean(0)))
        Mmean = np.mean([r["M"] for r in rows], axis=0)
        ang = [C.column_angles_deg(rows[a]["M"], rows[b]["M"]).max() for a, b in [(0, 1), (0, 2), (1, 2)]]
        self.res["color"] = {
            "metric": "CIEDE2000", "reference": "colour-science 'ColorChecker24 - After November 2014' (D50); Lab white = patch 19",
            "illuminant_round": rnd, "charts": [r["file"] for r in rows], "white_balance_patch": C.NAMES[C.GRAY_IDX],
            "mean_before": pm(B.mean(1).mean(), B.mean(1).std(ddof=1), 2), "worst_before": pm(B.max(1).mean(), B.max(1).std(ddof=1), 2),
            "worst_before_patch": C.NAMES[worst_b],
            "mean_after": pm(A.mean(1).mean(), A.mean(1).std(ddof=1), 2), "worst_after": pm(A.max(1).mean(), A.max(1).std(ddof=1), 2),
            "worst_after_patch": C.NAMES[worst_i],
            "mean_after_leave_one_chart_out": pm(L.mean(1).mean(), L.mean(1).std(ddof=1), 2),
            "vendor_forward_matrix_mean": pm(V.mean(1).mean(), V.mean(1).std(ddof=1), 2),
            "vendor_forward_matrix_worst": pm(V.max(1).mean(), V.max(1).std(ddof=1), 2),
            "vendor_cct_K": round(float(np.mean([r["fminfo"]["cct_K"] for r in rows])), 0),
            "ccm_mean": np.round(Mmean, 4).tolist(), "ccm_max_column_angle_between_charts_deg": round(float(max(ang)), 2),
            "wb_gains_rgb": np.round(np.mean([r["gains"] for r in rows], axis=0), 3).tolist(),
            "orientation_checks": [{"file": r["file"], "rot_deg": r["rot"], "lum_rank_corr": round(r["score"], 3), "neutrals_decrease": r["neutral_ok"]} for r in rows],
            "per_patch": per_patch}
        self.say(f"[color] mean ΔE00 before {B.mean():.2f}, after {A.mean(1).mean():.2f} ± {A.mean(1).std(ddof=1):.2f}, "
                 f"LOO {L.mean():.2f}, vendor FM {V.mean():.2f}")
        self._fig_color(rows, B, A, V)

    def _fig_color(self, rows, B, A, V):
        x = np.arange(24)
        fig, ax = plt.subplots(figsize=(FULL, 2.3))
        ek = {"elinewidth": 0.6, "capsize": 0}
        ax.bar(x - 0.27, B.mean(0), 0.27, yerr=B.std(0, ddof=1), error_kw=ek, label=f"white balance only (mean {B.mean():.1f})", color="#e07b28")
        ax.bar(x, A.mean(0), 0.27, yerr=A.std(0, ddof=1), error_kw=ek, label=f"fitted 3×3 CCM (mean {A.mean():.2f})", color="#2e9e5b")
        ax.bar(x + 0.27, V.mean(0), 0.27, yerr=V.std(0, ddof=1), error_kw=ek, label=f"vendor ForwardMatrix (mean {V.mean():.2f})", color="#7b5ea7")
        ax.axhline(1, ls=":", c="k", lw=0.7); ax.axhline(3.5, ls="--", c="0.5", lw=0.7)
        ax.text(23.6, 1.15, "1", fontsize=6, color="k"); ax.text(23.6, 3.65, "3.5", fontsize=6, color="0.4")
        names = [n.split(" (")[0] for n in C.NAMES]
        ax.set_xticks(x, names, rotation=50, ha="right", rotation_mode="anchor"); ax.set_ylabel("ΔE₀₀")
        ax.set_xlim(-0.6, 23.9); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        fig.savefig(self.fig / "color_delta_e.png"); plt.close(fig)
        r = rows[0]; img = r["img"]
        bx = np.asarray(r["boxes"]); x0, y0 = np.maximum(bx[:, :2].min(0) - 40, 0)
        x1, y1 = np.minimum((bx[:, :2] + bx[:, 2:]).max(0) + 40, img.shape[1::-1])
        fig, ax = plt.subplots(figsize=(COL, COL * (y1 - y0) / (x1 - x0)))
        disp = np.clip((img / np.percentile(img, 99, axis=(0, 1))) ** (1 / 2.2), 0, 1)
        ax.imshow(disp[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        for i, (x0, y0, w, h) in enumerate(r["boxes"]):
            ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, ec="w", lw=1))
            ax.text(x0 + w / 2, y0 + h / 2, str(i + 1), color="k", fontsize=5.5, ha="center", va="center")
        ax.axis("off")
        fig.savefig(self.fig / "color_sampling.png"); plt.close(fig)

    # Write. Function made using AI tools
    def write(self):
        def clean(o):
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            if isinstance(o, np.ndarray):
                return clean(o.tolist())
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.bool_,)):
                return bool(o)
            return o
        self.res["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "convention": "[value, 1-sigma uncertainty]",
                            "config": self.cfg}
        full = self.out / "results_full.json"
        merged = json.loads(full.read_text()) if (self.partial and full.exists()) else {}
        merged.update(clean(self.res))       
        self.res = merged
        full.write_text(json.dumps(merged, indent=1))
        (self.out / "run_log.txt").write_text("\n".join(self.log) + "\n")
        self.say(f"[write] {self.out / 'results_full.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--only", nargs="*", choices=["geometry", "mtf", "noise", "color"])
    a = ap.parse_args(argv)
    r = Run(a.config)
    r.partial = bool(a.only)
    t0 = time.time()
    r.inventory()
    stages = a.only or ["geometry", "mtf", "noise", "color"]
    for s in stages:
        getattr(r, s)()
    r.write()
    from .results import write_results_json
    tpl = r.cfg_path.parent / "results.template.json"
    write_results_json(r.res, r.cfg_path.parent / "results.json", tpl if tpl.exists() else None)
    r.say(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
