"""CT (SSDE) component with generic values and synthetic slices (no patient data)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "FetalDosimetry"))

from FetalDosimetryLib import ssde  # noqa: E402

UTERUS_Z = (-500.0, -400.0)


def test_series_coverage():
    assert not ssde.covers((0.0, -300.0), UTERUS_Z)             # thorax only
    assert ssde.covers((200.0, -800.0), UTERUS_Z)               # whole body
    assert ssde.overlap_mm((200.0, -800.0), UTERUS_Z) == pytest.approx(100.0)
    assert ssde.overlap_mm((-450.0, -900.0), UTERUS_Z) == pytest.approx(50.0)


def test_local_ctdivol_from_slices():
    z = np.arange(0.0, -100.0, -2.0)                 # 50 slices
    ma = np.where((z <= -40) & (z >= -60), 200.0, 100.0)
    res = ssde.local_ctdivol(4.0, z, ma, (-60.0, -40.0))
    assert res.modulation_corrected
    assert res.n_slices_target == 11
    assert res.ma_mean_target == pytest.approx(200.0)
    assert res.ctdivol_local == pytest.approx(4.0 * 200.0 / ma.mean())


def test_local_ctdivol_without_ma_falls_back():
    res = ssde.local_ctdivol(5.0)
    assert not res.modulation_corrected and res.ctdivol_local == 5.0


def test_conversion_factor_matches_aapm204_fit():
    for dw in (10.0, 20.0, 30.0, 40.0):
        assert ssde.ssde_conversion_factor(dw) == pytest.approx(3.704369 * math.exp(-0.03671937 * dw))
        assert ssde.ssde_conversion_factor(dw, 16) == pytest.approx(
            1.874799 * math.exp(-0.03871313 * dw))
    # larger patients receive less dose than the 32 cm phantom reading
    assert ssde.ssde_conversion_factor(25.0) > ssde.ssde_conversion_factor(35.0)


def test_ssde_is_factor_times_local_ctdi():
    assert ssde.ssde(5.0, 30.0) == pytest.approx(5.0 * ssde.ssde_conversion_factor(30.0))


def synthetic_slice(radius_mm=150.0, spacing=1.0, size=400):
    """Water cylinder of known radius, a lung-like hole inside and a table below."""
    hu = np.full((size, size), -1000.0)
    y, x = np.mgrid[:size, :size] * spacing
    c = size * spacing / 2
    r = np.hypot(x - c, y - c)
    hu[r <= radius_mm] = 0.0
    hu[(r <= 30.0)] = -800.0                         # internal air -> must be filled
    hu[int((c + radius_mm + 20) / spacing):int((c + radius_mm + 30) / spacing), 20:380] = 200.0
    return hu


def test_body_mask_removes_table_and_fills_holes():
    hu = synthetic_slice()
    mask = ssde.body_mask(hu)
    assert mask[200, 200]                            # hole filled
    assert not mask[370:375, :].any()                # table dropped
    assert mask.sum() == pytest.approx(math.pi * 150 ** 2, rel=0.01)


def test_dw_of_water_cylinder():
    hu = synthetic_slice()
    hu[hu == -800.0] = 0.0                           # pure water: Dw = geometric diameter
    we = ssde.water_equivalent_diameter(hu, (1.0, 1.0))
    assert we.dw_cm == pytest.approx(30.0, rel=0.01)
    assert we.aw_cm2 == pytest.approx(we.area_cm2)
    assert we.mean_hu == pytest.approx(0.0, abs=1e-9)


def test_dw_from_area_and_mean_hu():
    # Aw = area x (mean HU/1000 + 1); a body denser than water has Dw above its geometric size
    hu = synthetic_slice()
    hu[hu == -800.0] = 0.0
    hu[hu == 0.0] = 100.0
    we = ssde.water_equivalent_diameter(hu, (1.0, 1.0))
    assert we.aw_cm2 == pytest.approx(we.area_cm2 * 1.1)
    assert we.dw_cm == pytest.approx(2 * math.sqrt(we.area_cm2 * 1.1 / math.pi))
