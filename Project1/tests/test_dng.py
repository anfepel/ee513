import json
import struct
from pathlib import Path

import numpy as np
import pytest

from camchar import dng

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.json").read_text())
EDGE_DIR = (ROOT / CFG["edge_dir"]).resolve()
HAVE_DATA = EDGE_DIR.exists() and any(EDGE_DIR.glob("*.dng"))


def test_opcode_parser_fix_vignette_radial():
    k = (3.2, -4.1, 11.2, -14.2, 7.0); c = (0.5, 0.49)
    params = struct.pack(">7d", *k, *c)
    blob = struct.pack(">I", 1) + struct.pack(">IIII", 3, 0x01030000, 0, len(params)) + params
    op = dng.parse_opcode_list(blob)[0]
    assert op["name"] == "FixVignetteRadial"
    assert np.allclose(op["k"], k) and np.allclose(op["center"], c)
    assert dng.vignette_gain(op["k"], 0.0) == pytest.approx(1.0)


def test_noise_profile_conversion():
    S, O, fs = 8.858e-5, 9.874e-7, 3567.0
    K, r = dng.noise_profile_to_gain_read(S, O, fs)
    assert K == pytest.approx(S * fs)
    # consistency: K^2 r^2 equals the profile's intercept in DN^2
    assert (K * r) ** 2 == pytest.approx(O * fs ** 2)


@pytest.mark.skipif(not HAVE_DATA, reason="raw captures not present")
def test_real_files_one_camera_and_bggr():
    files = sorted(EDGE_DIR.glob("*.dng"))
    lid = dng.assert_one_camera(files)
    assert "back camera" in lid[0] and lid[1] == pytest.approx(6.765, abs=0.01)
    raw = dng.load_raw(files[0])
    assert dng.cfa_layout(raw) == "BGGR"                    # read from the file, never assumed
    assert raw["white"] == 4095 and np.all(raw["black"] == 528)


@pytest.mark.skipif(not HAVE_DATA, reason="raw captures not present")
def test_quarter_rgb_has_no_interpolation():
    f = sorted(EDGE_DIR.glob("*.dng"))[0]
    raw = dng.load_raw(f)
    q = dng.quarter_rgb(raw)
    b = raw["bayer"]
    assert q.shape == (b.shape[0] // 2, b.shape[1] // 2, 3)
    # BGGR: R sits at (1,1) of each tile
    assert q[10, 10, 0] == pytest.approx((b[21, 21] - 528) / (4095 - 528))
