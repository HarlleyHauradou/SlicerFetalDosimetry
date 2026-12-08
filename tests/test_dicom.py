"""PET timing from DICOM headers (synthetic files written with pydicom)."""
import os
import sys

import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.sequence import Sequence  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "FetalDosimetry"))
from FetalDosimetryLib import dicom_ma  # noqa: E402


def write_pet(path, series_time, start_time=None, start_dt=None, decay="START"):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
    ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "PT"
    ds.SeriesDate = "20261201"
    ds.SeriesTime = series_time
    ds.DecayCorrection = decay
    info = Dataset()
    if start_time:
        info.RadiopharmaceuticalStartTime = start_time
    if start_dt:
        info.RadiopharmaceuticalStartDateTime = start_dt
    info.RadionuclideTotalDose = 370e6
    ds.RadiopharmaceuticalInformationSequence = Sequence([info])
    ds.save_as(path, enforce_file_format=True)


def test_uptake_from_start_time(tmp_path):
    p = str(tmp_path / "a.dcm")
    write_pet(p, "103000", start_time="093000.00")
    t = dicom_ma.read_pet_timing(p)
    assert t["uptake_min"] == pytest.approx(60.0)
    assert t["injected_mbq"] == pytest.approx(370.0)
    assert t["injection_time"] == "09:30:00" and t["reference_time"] == "10:30:00"


def test_uptake_from_datetime_and_midnight(tmp_path):
    p = str(tmp_path / "b.dcm")
    write_pet(p, "001500", start_time="233000")
    assert dicom_ma.read_pet_timing(p)["uptake_min"] == pytest.approx(45.0)
    p2 = str(tmp_path / "c.dcm")
    write_pet(p2, "104500", start_dt="20261201093000")
    assert dicom_ma.read_pet_timing(p2)["uptake_min"] == pytest.approx(75.0)


def test_admin_decay_correction_needs_no_uptake_correction(tmp_path):
    p = str(tmp_path / "d.dcm")
    write_pet(p, "103000", start_time="093000", decay="ADMIN")
    assert dicom_ma.read_pet_timing(p)["uptake_min"] == 0.0


def write_bed(path, created, ref_ms, dur_ms):
    write_pet(path, series_time="", start_dt="20260101093500.00")
    ds = pydicom.dcmread(path)
    del ds.SeriesTime
    ds.InstanceCreationDate = "20260101"
    ds.InstanceCreationTime = created
    ds.FrameReferenceTime = ref_ms
    ds.ActualFrameDuration = dur_ms
    ds.save_as(path, enforce_file_format=True)


def test_scan_start_estimated_from_creation_times(tmp_path):
    """Anonymised PET reconstructed bed by bed: no Series/Acquisition Time (fictitious times)."""
    beds = [("103700", 0, 120000), ("103933", 123000, 150000), ("105448", 1038000, 150000),
            ("105512", 1038000, 150000)]
    paths = []
    for n, (created, ref, dur) in enumerate(beds):
        p = str(tmp_path / f"bed{n}.dcm")
        write_bed(p, created, ref, dur)
        paths.append(p)
    t = dicom_ma.read_pet_timing(paths)
    assert t["source"].startswith("image creation times")
    assert t["reference_time"] == "10:35:00"
    assert t["uptake_min"] == pytest.approx(60.0)
