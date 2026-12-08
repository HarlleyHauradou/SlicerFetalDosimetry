"""MIRD component with generic values (no patient data).

Run outside Slicer:  python -m pytest tests
"""
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "FetalDosimetry"))

from FetalDosimetryLib import mird  # noqa: E402

S_CSV = os.path.join(HERE, "..", "FetalDosimetry", "Resources", "Data",
                     "s_factors", "F-18.csv")
LAM = math.log(2) / (109.77 * 60)

# generic source organs: (name, V mL, C Bq/mL)
STATS = [
    ("uterus", 500.0, 3000.0),
    ("urinary bladder", 100.0, 20000.0),
    ("kidneys", 300.0, 5000.0),
    ("liver", 1500.0, 4000.0),
]
S = {"uterus": 5.0e-4, "urinary bladder": 5.0e-5, "kidneys": 3.0e-7, "liver": 1.0e-7}


def expected_dose(v, c, s, uptake_factor=1.0):
    return c * v / 1e6 * uptake_factor / LAM * s


def test_decay_constant_in_seconds():
    assert mird.decay_constant(109.77) == pytest.approx(LAM)
    assert mird.decay_constant(60.0) == pytest.approx(math.log(2) / 3600)


def test_activity_and_cumulated_activity():
    a = mird.organ_activity_mbq(3000.0, 500.0)
    assert a == pytest.approx(1.5)                      # 3000 Bq/mL x 500 mL = 1.5 MBq
    assert mird.cumulated_activity_mbq_s(a, LAM) == pytest.approx(1.5 / LAM)


def test_self_dose_mass_correction():
    # phantom 80 g, patient 500 mL x 1.0 g/mL = 500 g -> S x 80/500
    assert mird.mass_corrected_self_s(5.0e-4, 80.0, 500.0, 1.0) == pytest.approx(8.0e-5)


def test_dose_per_source_and_total():
    stats = [mird.SourceStats(*row) for row in STATS]
    res = mird.target_dose(stats, S, target="uterus", phantom_target_mass_g=80.0,
                           density_g_ml=1.0)
    got = {r.source: r.dose_mgy for r in res.sources}
    s_self = 5.0e-4 * 80.0 / 500.0
    for name, v, c in STATS:
        s = s_self if name == "uterus" else S[name]
        assert got[name] == pytest.approx(expected_dose(v, c, s)), name
    assert res.total_mgy == pytest.approx(sum(got.values()))
    assert res.missing_s == []


def test_without_mass_correction_uses_table_value():
    stats = [mird.SourceStats(*row) for row in STATS]
    res = mird.target_dose(stats, S, correct_self_dose=False)
    uterus = next(r for r in res.sources if r.self_dose)
    assert uterus.s_used == 5.0e-4
    assert uterus.dose_mgy == pytest.approx(expected_dose(500.0, 3000.0, 5.0e-4))


def test_left_and_right_kidney_are_merged():
    stats = [mird.SourceStats("uterus", 500.0, 3000.0),
             mird.SourceStats("kidneys", 120.0, 7000.0),
             mird.SourceStats("Kidneys", 140.0, 6000.0)]
    merged = {s.name: s for s in mird.merge_sources(stats)}
    assert merged["kidneys"].volume_ml == pytest.approx(260.0)
    assert merged["kidneys"].activity_mbq == pytest.approx((120 * 7000 + 140 * 6000) / 1e6)


def test_missing_s_is_reported():
    stats = [mird.SourceStats("uterus", 500.0, 3000.0), mird.SourceStats("brain", 1400.0, 9000.0)]
    res = mird.target_dose(stats, {"uterus": 5.0e-4})
    assert res.missing_s == ["brain"]


def test_name_normalization():
    assert mird.normalize_name(" Urinary_Bladder ") == "urinary bladder"


def test_bundled_tables():
    nuclides = mird.load_radionuclides()
    assert nuclides["F-18"] == pytest.approx(109.77)
    assert nuclides["I-131"] == pytest.approx(8.0207 * 1440)
    assert mird.s_table_path("F-18") is not None
    assert mird.s_table_path("Lu-177") is None
    assert mird.load_phantom_masses()["uterus"][0] == pytest.approx(80.01)
    s = mird.load_s_factors(S_CSV)
    assert {"uterus", "urinary bladder", "kidneys", "liver", "spleen", "pancreas"} <= set(s)


def test_uptake_correction():
    assert mird.uptake_correction_factor(0) == 1.0
    assert mird.uptake_correction_factor(109.77) == pytest.approx(2.0)      # one half-life
    stats = [mird.SourceStats(*row) for row in STATS]
    base = mird.target_dose(stats, S).total_mgy
    res = mird.target_dose(stats, S, uptake_time_min=60.0)
    assert res.uptake_factor == pytest.approx(2 ** (60 / 109.77))
    assert res.total_mgy == pytest.approx(base * res.uptake_factor)
    first = res.sources[0]
    assert first.activity_injection_mbq == pytest.approx(first.activity_mbq * res.uptake_factor)
