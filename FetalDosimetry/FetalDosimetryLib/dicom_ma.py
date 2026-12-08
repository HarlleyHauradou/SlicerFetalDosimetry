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


# ------------------------------------------------------------------ PET timing
def _dicom_time_s(value):
    """'HHMMSS.ffffff' -> seconds after midnight (None if empty)."""
    value = str(value or "").strip()
    if len(value) < 4:
        return None
    hh, mm = int(value[0:2]), int(value[2:4])
    ss = float(value[4:]) if len(value) > 4 else 0.0
    return hh * 3600 + mm * 60 + ss


def _dicom_datetime_s(date, time):
    """Seconds since an arbitrary epoch from DICOM DA + TM (date may be empty)."""
    import datetime
    t = _dicom_time_s(time)
    if t is None:
        return None
    date = str(date or "").strip()
    if len(date) == 8:
        d = datetime.date(int(date[:4]), int(date[4:6]), int(date[6:8]))
        return d.toordinal() * 86400.0 + t
    return t


def estimate_series_start_s(datasets):
    """Fallback for anonymised PET without Series/Acquisition Time.

    Scanners that reconstruct bed by bed during the acquisition (e.g. GE) write each image
    shortly after its bed ends, so for every file
        series start <= InstanceCreationDateTime - (FrameReferenceTime + ActualFrameDuration).
    The smallest value over all files is the tightest estimate (an upper bound: the true start
    is earlier by the reconstruction delay). Returns seconds on the _dicom_datetime_s scale.
    """
    best = None
    for ds in datasets:
        created = _dicom_datetime_s(getattr(ds, "InstanceCreationDate", ""),
                                    getattr(ds, "InstanceCreationTime", ""))
        ref = getattr(ds, "FrameReferenceTime", None)
        dur = getattr(ds, "ActualFrameDuration", None)
        if created is None or ref in (None, "") or dur in (None, ""):
            continue
        start = created - (float(ref) + float(dur)) / 1000.0
        best = start if best is None else min(best, start)
    return best


def read_pet_timing(paths):
    """Injection and reference times of a PET series (one path or a list of paths).

    Returns dict: uptake_min (injection -> time the pixel values refer to, or None),
    decay_correction ('START', 'ADMIN', 'NONE' or ''), injection_time, reference_time
    ('HH:MM:SS' strings), injected_mbq (or None), radionuclide (code meaning, or ''),
    source ('series time', 'acquisition time', 'image creation times (estimate)' or '').
    """
    import pydicom
    if isinstance(paths, str):
        paths = [paths]
    ds = pydicom.dcmread(paths[0], stop_before_pixels=True)
    out = {"uptake_min": None, "decay_correction": str(getattr(ds, "DecayCorrection", "")).upper(),
           "injection_time": "", "reference_time": "", "injected_mbq": None, "radionuclide": "",
           "source": ""}
    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not seq:
        return out
    info = seq[0]
    dose = getattr(info, "RadionuclideTotalDose", None)
    if dose not in (None, ""):
        out["injected_mbq"] = float(dose) / 1e6
    code = getattr(info, "RadionuclideCodeSequence", None)
    if code:
        out["radionuclide"] = str(getattr(code[0], "CodeMeaning", ""))

    date = (getattr(ds, "SeriesDate", "") or getattr(ds, "AcquisitionDate", "")
            or getattr(ds, "InstanceCreationDate", ""))
    start_dt = str(getattr(info, "RadiopharmaceuticalStartDateTime", "") or "")
    if len(start_dt) >= 12:
        inj = _dicom_datetime_s(start_dt[:8], start_dt[8:])
        inj_tm = start_dt[8:]
    else:
        inj_tm = str(getattr(info, "RadiopharmaceuticalStartTime", "") or "")
        inj = _dicom_datetime_s(date, inj_tm)

    ref, ref_tm = None, ""
    for keyword, label in (("SeriesTime", "series time"), ("AcquisitionTime", "acquisition time")):
        tm = str(getattr(ds, keyword, "") or "").strip()
        if tm:
            ref, ref_tm, out["source"] = _dicom_datetime_s(date, tm), tm, label
            break
    if ref is None and out["decay_correction"] != "ADMIN":
        others = [pydicom.dcmread(p, stop_before_pixels=True) for p in paths[1:]]
        ref = estimate_series_start_s([ds] + others)
        if ref is not None:
            secs = ref % 86400.0
            ref_tm = f"{int(secs // 3600):02d}{int(secs % 3600 // 60):02d}{int(secs % 60):02d}"
            out["source"] = "image creation times (estimate, upper bound)"

    def fmt(tm):
        tm = tm.strip()
        return f"{tm[0:2]}:{tm[2:4]}:{tm[4:6]}" if len(tm) >= 6 else tm

    out["injection_time"], out["reference_time"] = fmt(inj_tm), fmt(ref_tm)
    if out["decay_correction"] == "ADMIN":
        out["uptake_min"] = 0.0          # values already decay-corrected to injection
        out["source"] = "decay correction ADMIN"
    elif inj is not None and ref is not None:
        dt = ref - inj
        if dt < 0 and len(start_dt) < 12:
            dt += 86400.0                # injection before midnight, scan after
        out["uptake_min"] = dt / 60.0
    return out
