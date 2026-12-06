import numpy as np
import pytest
import colour

from camchar import color as C


def test_ccm_recovers_a_known_matrix_exactly():
    M_true = np.array([[0.6, 0.3, 0.1], [0.25, 0.7, 0.05], [0.02, 0.1, 0.9]])
    cam = np.linalg.solve(M_true, C.XYZ_REF.T).T          
    M = C.fit_ccm(cam, C.XYZ_REF)
    assert np.allclose(M, M_true, atol=1e-10)
    assert np.all(C.delta_e00(cam @ M.T) < 1e-6)


def test_delta_e_is_zero_for_identical_and_ignores_exposure():
    assert np.allclose(C.delta_e00(C.XYZ_REF), 0)
    assert np.allclose(C.delta_e00(0.37 * C.XYZ_REF), 0, atol=1e-9)   


def test_ciede2000_reference_pair():
    d = colour.delta_E(np.array([50.0, 2.6772, -79.7751]), np.array([50.0, 0.0, -82.7485]), method="CIE 2000")
    assert d == pytest.approx(2.0425, abs=1e-4)


def test_white_balance_makes_the_grey_patch_neutral():
    rgb = np.random.default_rng(0).uniform(0.05, 0.5, (24, 3))
    bal = rgb * C.wb_gains(rgb)
    g = bal[C.GRAY_IDX]
    assert g[0] == pytest.approx(g[1]) and g[2] == pytest.approx(g[1])


def test_orientation_check_prefers_the_right_rotation():
    grid = np.repeat(C.XYZ_REF[:, 1:2], 3, axis=1).reshape(4, 6, 3)
    boxes = np.zeros((4, 6, 4), int)
    score, rot, v, _ = C.to_reference_order(np.rot90(grid, 2), boxes)
    assert rot == 180 and np.allclose(v[:, 0], C.XYZ_REF[:, 1])


def test_reference_set_is_post_2014_d50():
    assert "After November 2014" in C.REF.name
    assert np.allclose(C.REF.illuminant, colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"], atol=1e-3)
