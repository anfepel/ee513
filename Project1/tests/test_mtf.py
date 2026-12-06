import numpy as np
import pytest

from camchar import mtf as M


@pytest.mark.parametrize("sigma", [0.7, 1.0, 1.5, 2.0])
def test_mtf50_matches_gaussian_analytic(sigma):
    img = M.synthetic_edge(h=300, w=130, sigma=sigma, angle_deg=5.0)
    r = M.slanted_edge_mtf(img)
    got, want = M.mtf50(r["freq"], r["mtf"]), M.analytic_mtf50_gaussian(sigma)
    assert abs(got - want) / want < 0.03


def test_whole_curve_matches_below_nyquist():
    r = M.slanted_edge_mtf(M.synthetic_edge(h=300, w=130, sigma=1.0))
    f = np.linspace(0.02, 0.5, 25)
    meas = np.interp(f, r["freq"], r["mtf"])
    true = np.exp(-2 * np.pi ** 2 * f ** 2)
    assert np.max(np.abs(meas - true)) < 0.03


def test_edge_angle_recovered():
    for ang in (3.0, 5.0, 7.0):
        r = M.slanted_edge_mtf(M.synthetic_edge(angle_deg=ang))
        assert abs(r["angle_deg"] - ang) < 0.05


def test_dark_to_bright_and_bright_to_dark_agree():
    a = M.synthetic_edge(h=300, w=130, sigma=1.2)
    b = a[:, ::-1]
    ra, rb = M.slanted_edge_mtf(a), M.slanted_edge_mtf(b)
    assert abs(M.mtf50(ra["freq"], ra["mtf"]) - M.mtf50(rb["freq"], rb["mtf"])) < 0.005


def test_noise_scatter_is_small_at_capture_noise_level():
    want = M.analytic_mtf50_gaussian(1.0)
    vals = []
    for s in range(15):
        r = M.slanted_edge_mtf(M.synthetic_edge(h=300, w=130, sigma=1.0, noise=0.003, seed=s))
        vals.append(M.mtf50(r["freq"], r["mtf"]))
    vals = np.array(vals)
    assert abs(vals.mean() - want) / want < 0.03 and vals.std() / want < 0.05


def test_square_finder_and_rois_on_synthetic_target():
    img = M.synthetic_square_target(h=700, w=900, side=240, angle_deg=5.0, sigma=1.0)
    sq = M.find_squares(img)
    assert len(sq) == 1
    rois = M.edge_rois(sq[0])
    assert sorted(r[5] for r in rois) == ["bottom", "left", "right", "top"]
    want = M.analytic_mtf50_gaussian(1.0)
    for roi in rois:
        r = M.slanted_edge_mtf(M.crop(img, roi))
        assert abs(M.mtf50(r["freq"], r["mtf"]) - want) / want < 0.05, roi


def test_predicted_components():
    assert M.mtf_diffraction(0.0, 1.0) == pytest.approx(1.0)
    assert M.mtf_diffraction(1.0, 1.0) == pytest.approx(0.0)
    assert M.mtf_pixel(1 / (2 * 2.42), 2.42) == pytest.approx(2 / np.pi, rel=1e-6) 
