"""
DNG file reading and metadata extraction.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import rawpy
import tifffile


TAG_NOISE_PROFILE = 51041
TAG_COLOR_MATRIX1, TAG_COLOR_MATRIX2 = 50721, 50722
TAG_FORWARD_MATRIX1, TAG_FORWARD_MATRIX2 = 50964, 50965
TAG_CAL_ILLUM1, TAG_CAL_ILLUM2 = 50778, 50779
TAG_AS_SHOT_NEUTRAL = 50728
TAG_OPCODE_LIST3 = 51022


ILLUMINANT_CCT = {17: 2856.0, 21: 6504.0, 23: 5003.0, 20: 5503.0, 22: 7504.0}


# Camera Identity
def lens_id(path):
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        exif = p.tags["ExifTag"].value
        fl = exif["FocalLength"]
        return (exif.get("LensModel", "unknown"),
                round(fl[0] / fl[1], 3),
                exif.get("FocalLengthIn35mmFilm"),
                (p.tags["ImageWidth"].value, p.tags["ImageLength"].value))


def assert_one_camera(paths, label="series"):
    ids = {lens_id(p) for p in paths}
    assert len(ids) == 1, f"more than one camera in {label}: {ids}"
    return ids.pop()


def exif(path):
    """Exposure settings and lens facts used in the report."""
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        e = p.tags["ExifTag"].value
        sw = p.tags[305].value if 305 in p.tags else None
        r = lambda v: v[0] / v[1] if isinstance(v, tuple) else float(v)
        return {"file": Path(path).name, "make": p.tags[271].value, "model": p.tags[272].value,
                "software": sw, "lens_model": e.get("LensModel"), "f_mm": r(e["FocalLength"]),
                "f35_mm": float(e.get("FocalLengthIn35mmFilm", np.nan)), "N": r(e["FNumber"]),
                "iso": float(e["ISOSpeedRatings"]), "exposure_s": r(e["ExposureTime"])}


# Raw Data
def load_raw(path):
    with rawpy.imread(str(path)) as raw:
        return {"bayer": raw.raw_image_visible.astype(np.float64),
                "pattern": raw.raw_pattern.copy(),
                "desc": raw.color_desc.decode(),
                "black": np.array(raw.black_level_per_channel, float),
                "white": float(raw.white_level)}


def cfa_layout(raw):
    return "".join(raw["desc"][raw["pattern"][i, j]] for i in range(2) for j in range(2))


def plane_dn(raw, color, which=0):
    sites = [(i, j) for i in range(2) for j in range(2) if raw["desc"][raw["pattern"][i, j]] == color]
    i, j = sites[which]
    return raw["bayer"][i::2, j::2], float(raw["black"][raw["pattern"][i, j]]), (i, j)


def green_plane(path_or_raw, which=0, normalize=True):
    raw = load_raw(path_or_raw) if not isinstance(path_or_raw, dict) else path_or_raw
    g, black, _ = plane_dn(raw, "G", which)
    g = g - black
    return g / (raw["white"] - black) if normalize else g


def quarter_rgb(path_or_raw):
    raw = load_raw(path_or_raw) if not isinstance(path_or_raw, dict) else path_or_raw
    out = []
    for ch in "RGB":
        n = 2 if ch == "G" else 1
        planes = []
        for w in range(n):
            p, b, _ = plane_dn(raw, ch, w)
            planes.append((p - b) / (raw["white"] - b))
        out.append(np.mean(planes, axis=0))
    return np.dstack(out)


def center_patch(plane, size=128):
    h, w = plane.shape[:2]
    return plane[h // 2 - size // 2: h // 2 + size // 2, w // 2 - size // 2: w // 2 + size // 2]


# Vendor metadata
def _rat_matrix(v):
    a = np.array(v, float)
    return (a[0::2] / a[1::2]).reshape(3, 3)


def vendor_metadata(path):
    out = {}
    with tifffile.TiffFile(path) as t:
        p0 = t.pages[0]
        tags = {k.code: k.value for k in p0.tags.values()}
        sub = {}
        if getattr(p0, "pages", None):
            sub = {k.code: k.value for k in p0.pages[0].tags.values()}
    npf = sub.get(TAG_NOISE_PROFILE, tags.get(TAG_NOISE_PROFILE))
    if npf is not None:
        out["noise_profile"] = tuple(float(x) for x in npf[:2])
    for name, code in [("color_matrix1", TAG_COLOR_MATRIX1), ("color_matrix2", TAG_COLOR_MATRIX2),
                       ("forward_matrix1", TAG_FORWARD_MATRIX1), ("forward_matrix2", TAG_FORWARD_MATRIX2)]:
        if code in tags:
            out[name] = _rat_matrix(tags[code])
    for name, code in [("illuminant1", TAG_CAL_ILLUM1), ("illuminant2", TAG_CAL_ILLUM2)]:
        if code in tags:
            out[name] = int(tags[code])
    if TAG_AS_SHOT_NEUTRAL in tags:
        a = np.array(tags[TAG_AS_SHOT_NEUTRAL], float)
        out["as_shot_neutral"] = a[0::2] / a[1::2]
    if TAG_OPCODE_LIST3 in sub:
        out["opcodes3"] = parse_opcode_list(sub[TAG_OPCODE_LIST3])
    return out


def parse_opcode_list(blob):
    (n,) = struct.unpack(">I", blob[:4])
    off, ops = 4, []
    for _ in range(n):
        oid, _ver, flags, nb = struct.unpack(">IIII", blob[off:off + 16])
        off += 16
        prm = blob[off:off + nb]
        off += nb
        if oid == 3:    
            v = struct.unpack(">7d", prm[:56])
            ops.append({"id": 3, "name": "FixVignetteRadial", "k": v[:5], "center": v[5:7], "flags": flags})
        elif oid == 1:   
            (planes,) = struct.unpack(">I", prm[:4])
            v = struct.unpack(">" + "d" * (6 * planes + 2), prm[4:4 + 8 * (6 * planes + 2)])
            ops.append({"id": 1, "name": "WarpRectilinear",
                        "planes": [v[6 * k: 6 * k + 6] for k in range(planes)], "center": v[-2:], "flags": flags})
        else:
            ops.append({"id": oid, "name": f"opcode{oid}", "params": prm, "flags": flags})
    return ops


def vignette_gain(k, r):
    r2 = np.asarray(r, float) ** 2
    return 1 + k[0] * r2 + k[1] * r2 ** 2 + k[2] * r2 ** 3 + k[3] * r2 ** 4 + k[4] * r2 ** 5


def noise_profile_to_gain_read(S, O, full_scale_dn):
    return S * full_scale_dn, np.sqrt(O) / S
