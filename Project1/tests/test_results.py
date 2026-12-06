import json
from pathlib import Path

import pytest

from camchar.results import template_results

ROOT = Path(__file__).resolve().parents[1]
TPL = json.loads((ROOT / "results.template.json").read_text())
FULL = ROOT / "results" / "results_full.json"


@pytest.mark.skipif(not FULL.exists(), reason="run python -m camchar.run first")
def test_every_template_key_present_with_matching_shape():
    out = template_results(json.loads(FULL.read_text()))
    for k, v in TPL.items():
        if k.startswith("_"):
            continue
        assert k in out, k
        if isinstance(v, list):
            assert isinstance(out[k], list) and len(out[k]) == 2, k


@pytest.mark.skipif(not FULL.exists(), reason="run python -m camchar.run first")
def test_values_are_physically_plausible():
    out = template_results(json.loads(FULL.read_text()))
    assert 0 < out["mtf50_center_cy_per_px"][0] < 1.0
    assert out["mtf50_corner_worst_cy_per_px"][0] <= out["mtf50_corner_mean_cy_per_px"][0] <= out["mtf50_center_cy_per_px"][0]
    assert 0 < out["conversion_gain_dn_per_e"][0] < 5
    assert 1 < out["focal_length_mm"][0] < 20        
    assert out["delta_e_mean_after_ccm"][0] < out["delta_e_mean_before_ccm"][0]
