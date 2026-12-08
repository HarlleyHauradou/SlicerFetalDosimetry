"""
Per-slice tube current from DICOM headers.

Only headers are read (stop_before_pixels), so compressed transfer syntaxes such as
JPEG Lossless (1.2.840.10008.1.2.4.70) are not a problem.

Tags:
  (0020,0032) Image Position (Patient)  -> z = third component (mm, LPS = Slicer S)
  (0018,1151) X-Ray Tube Current         (mA, integer)
  (0018,9330) X-Ray Tube Current in mA   (float, enhanced CT; used as fallback)
  (0018,9345) CTDIvol                    (mGy, optional, not written by every scanner)
"""
import numpy as np


def _tube_current(ds):
    for keyword in ("XRayTubeCurrent", "XRayTubeCurrentInmA"):
        value = getattr(ds, keyword, None)
        if value not in (None, ""):
            return float(value)
    return None


def read_series_headers(files):
    """Return dict with sorted arrays 'z' and 'ma', plus 'ctdivol' (mean, or None)
    and 'series_description', from a list of DICOM files of ONE series."""
    import pydicom

    z, ma, ctdi = [], [], []
    description = ""
    for path in files:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        pos = getattr(ds, "ImagePositionPatient", None)
        current = _tube_current(ds)
        if pos is None or current is None:
            continue
        z.append(float(pos[2]))
        ma.append(current)
        if getattr(ds, "CTDIvol", None) not in (None, ""):
            ctdi.append(float(ds.CTDIvol))
        description = description or str(getattr(ds, "SeriesDescription", ""))
    order = np.argsort(z)
    return {
        "z": np.asarray(z, dtype=float)[order],
        "ma": np.asarray(ma, dtype=float)[order],
        "ctdivol": float(np.mean(ctdi)) if ctdi else None,
        "series_description": description,
    }
