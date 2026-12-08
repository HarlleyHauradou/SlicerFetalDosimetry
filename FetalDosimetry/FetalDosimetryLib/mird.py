"""
Internal (PET) component of the fetal dose: MIRD formalism.

    D(target) = sum_h  Ã_h * S(target <- h)

    A_h  [MBq]      = C_h [Bq/mL] * V_h [mL] / 1e6        (activity in source organ h)
    A0_h [MBq]      = A_h * exp(lambda * dt)               (back to injection, dt = uptake time)
    Ã_h  [MBq s]    = A0_h / lambda                         (cumulated activity)
    lambda [1/s]    = ln 2 / T_1/2[s]                      (physical decay only)
    S    [mGy/(MBq s)] from OpenDose, ICRP 110 adult female phantom

Assumption for Ã: instantaneous uptake at the moment of the scan and no biological
clearance, so the activity measured on the single PET image decays only physically.
The integral of A(t) = A0 exp(-lambda t) from 0 to infinity is A0 / lambda.

Self-dose mass correction: the absorbed fraction for a target irradiating itself
scales roughly with 1/mass for penetrating-poor emissions (positrons deposit
locally), so the phantom S value is rescaled to the patient's organ mass:

    S_corr(t <- t) = S_phantom(t <- t) * m_phantom / m_patient,
    m_patient = V_patient * density

This module has no dependency on Slicer so it can be tested with plain pytest.
"""
import csv
import math
import os
from dataclasses import dataclass, field

F18_HALF_LIFE_MIN = 109.77          # 18F physical half-life (min)
ICRP110_FEMALE_UTERUS_MASS_G = 80.01  # uterus mass of the ICRP 110 adult female phantom (g)
SOFT_TISSUE_DENSITY_G_ML = 1.03


def normalize_name(name):
    """'Urinary_Bladder ' -> 'urinary bladder' (used to match segment and table names)."""
    return " ".join(str(name).replace("_", " ").replace("-", " ").lower().split())


def decay_constant(half_life_min=F18_HALF_LIFE_MIN):
    """Physical decay constant in 1/s (NOT 1/h: Ã must come out in MBq*s to match S)."""
    return math.log(2.0) / (half_life_min * 60.0)


def organ_activity_mbq(concentration_bq_ml, volume_ml):
    """Total activity in a source organ (MBq).

    Mean concentration times volume. Do NOT multiply by the number of voxels as
    well: the volume already contains the voxel count times the voxel volume.
    """
    return concentration_bq_ml * volume_ml / 1.0e6


def uptake_correction_factor(uptake_time_min, half_life_min=F18_HALF_LIFE_MIN):
    """Back-correction of the image activity to the injection time: exp(lambda * dt).

    PET values are decay-corrected to the scan start (DICOM Decay Correction = START). With
    instantaneous uptake at injection and physical decay only, the activity at injection is
    A0 = A_image * exp(lambda * dt), dt = scan start - injection, and Ã = A0 / lambda.
    Ignoring dt integrates only from the scan onwards and underestimates Ã.
    """
    if uptake_time_min < 0:
        raise ValueError("Uptake time must be >= 0")
    return math.exp(math.log(2.0) * uptake_time_min / half_life_min)


def cumulated_activity_mbq_s(activity_mbq, lam_per_s):
    """Time-integrated activity Ã = A / lambda (MBq*s)."""
    return activity_mbq / lam_per_s


def mass_corrected_self_s(s_phantom, phantom_mass_g, patient_volume_ml,
                          density_g_ml=SOFT_TISSUE_DENSITY_G_ML):
    """Rescale a self-irradiation S value from the phantom organ mass to the patient's."""
    patient_mass_g = patient_volume_ml * density_g_ml
    if patient_mass_g <= 0:
        raise ValueError("Target volume must be positive for the mass correction")
    return s_phantom * phantom_mass_g / patient_mass_g


def _csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    return list(csv.DictReader(rows))


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "Resources", "Data")
_UNIT_TO_MIN = {"s": 1.0 / 60.0, "min": 1.0, "h": 60.0, "d": 1440.0, "y": 525960.0}


def load_radionuclides(path=None):
    """{name: half-life in minutes} from radionuclides.csv (columns name, half_life, unit)."""
    path = path or os.path.join(DATA_DIR, "radionuclides.csv")
    return {r["name"].strip(): float(r["half_life"]) * _UNIT_TO_MIN[r["unit"].strip()]
            for r in _csv_rows(path)}


def s_table_path(radionuclide):
    """Bundled S table for a radionuclide (Resources/Data/s_factors/<name>.csv), or None."""
    path = os.path.join(DATA_DIR, "s_factors", f"{radionuclide}.csv")
    return path if os.path.isfile(path) else None


def load_phantom_masses(path=None):
    """{normalized organ name: (mass in g, source)} of the reference phantom."""
    path = path or os.path.join(DATA_DIR, "phantom_icrp110_af.csv")
    return {normalize_name(r["organ"]): (float(r["mass_g"]), r.get("source", "").strip())
            for r in _csv_rows(path)}


def load_s_factors(path):
    """Read the S-factor table: CSV with columns 'source' and 'S_mGy_per_MBq_s'.

    Returns {normalized source name: S}. Extra columns (e.g. 'reference') are ignored,
    lines starting with '#' are comments.
    """
    return {normalize_name(r["source"]): float(r["S_mGy_per_MBq_s"]) for r in _csv_rows(path)}


@dataclass
class SourceStats:
    """Image statistics of one source organ, measured on the PET grid."""
    name: str
    volume_ml: float
    concentration_bq_ml: float

    @property
    def activity_mbq(self):
        return organ_activity_mbq(self.concentration_bq_ml, self.volume_ml)


def merge_sources(stats):
    """Merge segments mapped to the same source (e.g. left and right kidney -> 'kidneys').

    Volumes and activities are added; the concentration is recomputed as A / V so the
    activity is conserved.
    """
    merged = {}
    for s in stats:
        key = normalize_name(s.name)
        if key in merged:
            m = merged[key]
            vol = m.volume_ml + s.volume_ml
            act = m.activity_mbq + s.activity_mbq
            merged[key] = SourceStats(key, vol, act * 1.0e6 / vol if vol > 0 else 0.0)
        else:
            merged[key] = SourceStats(key, s.volume_ml, s.concentration_bq_ml)
    return list(merged.values())


@dataclass
class SourceResult:
    source: str
    volume_ml: float
    concentration_bq_ml: float
    activity_mbq: float       # at the image reference time (scan start)
    cumulated_mbq_s: float
    s_table: float            # S as read from the table
    s_used: float             # S actually used (mass-corrected for the self-dose)
    dose_mgy: float
    self_dose: bool = False
    activity_injection_mbq: float = 0.0   # back-corrected to injection (= activity if dt = 0)


@dataclass
class MirdResult:
    target: str
    target_volume_ml: float
    target_mass_g: float
    decay_constant_per_s: float
    phantom_target_mass_g: float = ICRP110_FEMALE_UTERUS_MASS_G
    uptake_time_min: float = 0.0
    uptake_factor: float = 1.0
    sources: list = field(default_factory=list)
    missing_s: list = field(default_factory=list)   # sources found in the image without S value

    @property
    def total_mgy(self):
        return sum(r.dose_mgy for r in self.sources)


def target_dose(stats, s_factors, target="uterus", half_life_min=F18_HALF_LIFE_MIN,
                phantom_target_mass_g=ICRP110_FEMALE_UTERUS_MASS_G,
                density_g_ml=SOFT_TISSUE_DENSITY_G_ML, correct_self_dose=True,
                uptake_time_min=0.0):
    """Absorbed dose to `target` from every source in `stats`.

    stats           : list of SourceStats (one per source organ, names matching the S table)
    s_factors       : {source name: S(target <- source)} in mGy/(MBq*s)
    uptake_time_min : injection -> image reference time; 0 = no back-correction
    """
    target_key = normalize_name(target)
    stats = merge_sources(stats)
    by_name = {s.name: s for s in stats}
    if target_key not in by_name:
        raise ValueError(f"Target '{target}' is not among the measured sources; "
                         "its volume is needed for the self-dose mass correction")
    target_volume = by_name[target_key].volume_ml
    lam = decay_constant(half_life_min)
    s_factors = {normalize_name(k): v for k, v in s_factors.items()}

    result = MirdResult(target=target_key, target_volume_ml=target_volume,
                        target_mass_g=target_volume * density_g_ml, decay_constant_per_s=lam,
                        phantom_target_mass_g=phantom_target_mass_g,
                        uptake_time_min=uptake_time_min,
                        uptake_factor=uptake_correction_factor(uptake_time_min, half_life_min))
    for s in stats:
        if s.name not in s_factors:
            result.missing_s.append(s.name)
            continue
        s_tab = s_factors[s.name]
        is_self = s.name == target_key
        s_used = (mass_corrected_self_s(s_tab, phantom_target_mass_g, target_volume, density_g_ml)
                  if (is_self and correct_self_dose) else s_tab)
        act = s.activity_mbq
        act0 = act * result.uptake_factor
        cum = cumulated_activity_mbq_s(act0, lam)
        result.sources.append(SourceResult(
            source=s.name, volume_ml=s.volume_ml, concentration_bq_ml=s.concentration_bq_ml,
            activity_mbq=act, cumulated_mbq_s=cum, s_table=s_tab, s_used=s_used,
            dose_mgy=cum * s_used, self_dose=is_self, activity_injection_mbq=act0))
    result.sources.sort(key=lambda r: r.dose_mgy, reverse=True)
    return result
