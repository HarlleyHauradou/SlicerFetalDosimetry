"""
External (CT) component of the fetal dose: Size-Specific Dose Estimate (SSDE).

Steps (AAPM Reports 204 and 220):

1. Coverage: only CT *acquisitions* whose scan range overlaps the uterus irradiate it
   directly (reconstructions of the same acquisition add no dose).
2. Local CTDIvol: with tube-current modulation the displayed CTDIvol is the average
   over the whole scan. The CTDIvol at the uterus is approximated as
       CTDI_loc = CTDIvol_series * mean(mA over uterus slices) / mean(mA over series)
   using the per-slice tube current, DICOM tag (0018,1151).
3. Water-equivalent diameter Dw on the central uterus slice (AAPM 220):
       body mask : HU > -500, largest connected component (drops the table), holes filled
       Aw        = sum over the mask of (HU/1000 + 1) * pixel area
       Dw        = 2 * sqrt(Aw / pi)
4. Conversion factor for the CTDI reference phantom (AAPM 204 exponential fits):
       32 cm body phantom: f = 3.704369   * exp(-0.03671937 * Dw[cm])
       16 cm head phantom: f = 1.874799   * exp(-0.03871313 * Dw[cm])
5. SSDE = f * CTDI_loc, taken as the uterine (fetal) dose from the CT,
   uncertainty about +-25 % (Hardy et al., Med Phys 2019).

Coordinates: z is the DICOM patient z (LPS), which equals Slicer's S (RAS) coordinate.

No dependency on Slicer: only numpy and scipy (both bundled with Slicer).
"""
import math
from dataclasses import dataclass

import numpy as np

BODY_THRESHOLD_HU = -500.0
SSDE_FIT = {
    32: (3.704369, 0.03671937),   # AAPM Report 204, 32 cm PMMA (body) phantom
    16: (1.874799, 0.03871313),   # AAPM Report 204, 16 cm PMMA (head) phantom
}


# ------------------------------------------------------------------ coverage
def overlap_mm(range_a, range_b):
    """Length (mm) of the overlap between two z ranges given in any order."""
    lo = max(min(range_a), min(range_b))
    hi = min(max(range_a), max(range_b))
    return max(0.0, hi - lo)


def covers(series_range, target_range):
    """True if the series scan range overlaps the target range."""
    return overlap_mm(series_range, target_range) > 0.0


# ------------------------------------------------------------- local CTDIvol
@dataclass
class LocalCtdi:
    ctdivol_series: float
    ctdivol_local: float
    ma_mean_series: float = float("nan")
    ma_mean_target: float = float("nan")
    n_slices_series: int = 0
    n_slices_target: int = 0
    modulation_corrected: bool = False


def local_ctdivol(ctdivol, z_mm=None, ma=None, target_range=None, tol_mm=1e-3):
    """CTDIvol at the target corrected for tube-current modulation.

    z_mm, ma     : per-slice position and tube current of the acquisition
    target_range : (z_min, z_max) of the target (uterus) in the same coordinates

    Without per-slice mA (z_mm or ma None/empty) the series CTDIvol is returned unchanged.
    """
    if z_mm is None or ma is None or len(z_mm) == 0 or target_range is None:
        return LocalCtdi(ctdivol, ctdivol)
    z = np.asarray(z_mm, dtype=float)
    a = np.asarray(ma, dtype=float)
    lo, hi = min(target_range), max(target_range)
    inside = (z >= lo - tol_mm) & (z <= hi + tol_mm)
    if not inside.any():
        raise ValueError("No slice of this series lies inside the target z range")
    mean_series = float(a.mean())
    mean_target = float(a[inside].mean())
    return LocalCtdi(ctdivol, ctdivol * mean_target / mean_series, mean_series, mean_target,
                     int(a.size), int(inside.sum()), True)


# ------------------------------------------------------- water-eq. diameter
def body_mask(hu_slice, threshold_hu=BODY_THRESHOLD_HU):
    """Patient outline on one axial slice: threshold, keep the largest connected
    component (removes the table and other objects), fill internal holes (lungs, gas)."""
    from scipy import ndimage

    mask = np.asarray(hu_slice) > threshold_hu
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    largest = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(largest)


@dataclass
class WaterEquivalent:
    area_cm2: float        # geometric area of the body mask
    mean_hu: float         # mean HU inside the mask
    aw_cm2: float          # water-equivalent area
    dw_cm: float           # water-equivalent diameter


def water_equivalent_diameter(hu_slice, pixel_spacing_mm, mask=None):
    """Dw of one axial slice (AAPM 220). pixel_spacing_mm = (row, column) spacing."""
    hu = np.asarray(hu_slice, dtype=float)
    if mask is None:
        mask = body_mask(hu)
    pixel_area_cm2 = pixel_spacing_mm[0] * pixel_spacing_mm[1] / 100.0
    n = int(mask.sum())
    if n == 0:
        raise ValueError("Empty body mask: check the CT volume and the threshold")
    values = hu[mask]
    aw = float(np.sum(values / 1000.0 + 1.0) * pixel_area_cm2)
    return WaterEquivalent(area_cm2=n * pixel_area_cm2, mean_hu=float(values.mean()),
                           aw_cm2=aw, dw_cm=2.0 * math.sqrt(max(aw, 0.0) / math.pi))


# ---------------------------------------------------------------- SSDE
def ssde_conversion_factor(dw_cm, phantom_cm=32):
    """AAPM 204 conversion factor f(Dw) for the 32 cm or 16 cm CTDI phantom."""
    if phantom_cm not in SSDE_FIT:
        raise ValueError("CTDI phantom must be 32 or 16 cm")
    a, b = SSDE_FIT[phantom_cm]
    return a * math.exp(-b * dw_cm)


def ssde(ctdivol_local, dw_cm, phantom_cm=32):
    return ssde_conversion_factor(dw_cm, phantom_cm) * ctdivol_local
