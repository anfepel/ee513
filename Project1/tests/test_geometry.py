import cv2
import numpy as np
import pytest

from camchar import geometry as G

W, H = 4032, 3024
K_TRUE = np.array([[2925.0, 0, 2020.0], [0, 2925.0, 1515.0], [0, 0, 1]])
D_TRUE = np.array([0.12, -0.30, 0.0005, -0.0003, 0.0])


def views(tilts_deg, n=15, noise_px=0.15, seed=0):
    rng = np.random.default_rng(seed)
    objp = G.board_object_points((9, 6), 20.0)
    objp_c = objp - objp.mean(0)
    obj, img = [], []
    for i in range(n):
        tilt = np.deg2rad(tilts_deg[i % len(tilts_deg)])
        axis = rng.normal(size=3); axis[2] = 0; axis /= np.linalg.norm(axis)
        rvec = axis * tilt
        t = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(330, 450)])
        p, _ = cv2.projectPoints(objp_c, rvec, t, K_TRUE, D_TRUE)
        p = p.reshape(-1, 2) + rng.normal(0, noise_px, (len(objp), 2))
        if (p[:, 0].min() < 0) or (p[:, 0].max() > W) or (p[:, 1].min() < 0) or (p[:, 1].max() > H):
            continue
        obj.append(objp_c.astype(np.float32)); img.append(p.astype(np.float32).reshape(-1, 1, 2))
    return obj, img


def test_recovers_known_intrinsics_with_tilted_views():
    obj, img = views([15, 25, 35, 40])
    cal = G.calibrate(obj, img, (W, H))
    assert cal["rms"] < 0.3
    assert cal["values"]["fx"] == pytest.approx(K_TRUE[0, 0], rel=0.005)
    assert cal["values"]["cx"] == pytest.approx(K_TRUE[0, 2], abs=10)
    assert cal["values"]["k1"] == pytest.approx(D_TRUE[0], abs=0.03)
    assert abs(cal["values"]["fx"] - K_TRUE[0, 0]) < 4 * cal["std"]["fx"] + 1


def test_parallel_views_are_flagged_by_std_not_by_rms():
    good = G.calibrate(*views([15, 25, 35, 40]), (W, H))
    bad = G.calibrate(*views([1, 2, 3], seed=1), (W, H))
    assert bad["rms"] < 2 * good["rms"]                    
    assert bad["std"]["fx"] > 5 * good["std"]["fx"]          


def test_jackknife_runs_and_is_small_for_good_views():
    obj, img = views([15, 25, 35, 40], n=10)
    _, jk = G.jackknife(obj, img, (W, H))
    assert jk["fx"] < 20


def test_straightness_improves_after_undistortion():
    obj, img = views([20, 30], n=6)
    st = G.straightness(img, K_TRUE, D_TRUE)
    far = st[:, 2] > np.median(st[:, 2])
    assert np.median(st[far, 4]) < np.median(st[far, 3])


def test_pitch_from_exif():
    p = G.pitch_from_exif(6.765, 24.0, 4032, 3024)
    assert p == pytest.approx(2.42, abs=0.01)
