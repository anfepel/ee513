from __future__ import annotations

import json

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")


def _pair(p, nd=4):
    if p is None:
        return [None, None]
    v, u = p
    return [None if v is None else round(float(v), nd), None if u is None else round(float(u), nd)]


def template_results(res):
    cam, g, m, n, dr, c = (res.get(k, {}) for k in ("camera", "geometry", "mtf", "noise", "dynamic_range", "color"))
    sq = m.get("squares", {})
    corner_vals = {k: sq[k]["mtf50_cy_per_green_px"] for k in CORNERS if k in sq}
    worst = min(corner_vals, key=lambda k: corner_vals[k][0]) if corner_vals else None
    short = None
    if n.get("dark_frames"):
        short = min(n["dark_frames"], key=lambda d: d["t_s"])
    software = sorted({s for v in cam.get("series", {}).values() for s in v.get("software", [])})

    return {
        "camera": cam.get("lens_model"),
        "capture_app": " / ".join(software) if software else None,
        "cfa_pattern": cam.get("cfa"),
        "raw_width_px": cam.get("width_px"),
        "raw_height_px": cam.get("height_px"),
        "binned_from_higher_resolution_sensor": True,         

        "focal_length_px": _pair(g.get("fx"), 2),
        "focal_length_mm": _pair(g.get("fx_mm"), 3),
        "principal_point_x_px": _pair(g.get("cx"), 2),
        "principal_point_y_px": _pair(g.get("cy"), 2),
        "distortion_k1": _pair(g.get("k1"), 5),
        "distortion_k2": _pair(g.get("k2"), 5),
        "distortion_p1": _pair(g.get("p1"), 5),
        "distortion_p2": _pair(g.get("p2"), 5),
        "reprojection_rms_px": _pair(g.get("rms_reprojection_px_pm"), 4),
        "n_calibration_images_used": g.get("n_views_used"),
        "checkerboard_square_mm_measured": _pair(g.get("square_mm_measured"), 2),

        "mtf50_center_cy_per_px": _pair(sq.get("centre", {}).get("mtf50_cy_per_green_px"), 4),
        "mtf50_corner_mean_cy_per_px": _pair(m.get("corners_mean_mtf50_cy_per_green_px"), 4),
        "mtf50_corner_worst_cy_per_px": _pair(corner_vals.get(worst), 4),

        "conversion_gain_dn_per_e": _pair(n.get("conversion_gain_dn_per_e"), 4),
        "read_noise_e": _pair(n.get("read_noise_e"), 2),
        "dark_current_e_per_s": _pair(n.get("dark_current_e_per_s"), 2),
        "iso_of_noise_measurement": int(n["iso"][0]) if n.get("iso") else None,
        "black_level_dn": [n.get("black_dn"), round(abs(short["mean_above_black_dn"]), 2) if short else None],
        "white_level_dn": int(n["white_dn"]) if n.get("white_dn") else None,
        "vendor_noiseprofile_present": bool(n.get("vendor_noise_profile", {}).get("S_O")),

        "dynamic_range_stops": _pair(dr.get("stops"), 2),
        "dynamic_range_criterion": ("low end = read noise sigma_r (SNR = 1 at the floor); high end = ADC clip, "
                                    "(white - black)/K. DR = log2(Nsat/sigma_r) = log2((W-B)/sqrt(intercept)). "
                                    f"With the floor at SNR = 1 exactly: {dr.get('alt_floor_snr_exactly_1_stops')} stops"),

        "delta_e_metric": c.get("metric"),
        "colorchecker_reference_set": "ColorChecker24 - After November 2014 (colour-science, D50)" if c else None,
        "delta_e_mean_before_ccm": _pair(c.get("mean_before"), 2),
        "delta_e_mean_after_ccm": _pair(c.get("mean_after"), 2),
        "delta_e_worst_after_ccm": _pair(c.get("worst_after"), 2),
    }


def write_results_json(res, path, template_path=None):
    out = template_results(res)
    if template_path is not None:         
        tpl = json.loads(open(template_path).read())
        missing = [k for k in tpl if not k.startswith("_") and k not in out]
        assert not missing, f"results.json is missing template keys: {missing}"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out
