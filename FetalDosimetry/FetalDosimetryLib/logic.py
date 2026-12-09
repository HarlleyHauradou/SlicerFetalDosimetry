"""
Slicer side of FetalDosimetry: reads nodes from the scene, calls the pure functions in
mird.py and ssde.py, and writes results to table nodes and CSV.

Pipeline
  (1) Segment Statistics of every mapped segment on the PET grid (Bq/mL)  -> V, C
  (2) MIRD with self-dose mass correction                                  -> D_PET
  (3) uterus z range (S coordinate) vs scan range of every CT acquisition  -> coverage
  (4) local CTDIvol from the per-slice tube current (DICOM 0018,1151)      -> CTDI_loc
  (5) body outline and Dw on the central uterus slice of the CT volume     -> Dw
  (6) SSDE = f(Dw) * CTDI_loc for each covering acquisition                -> D_CT
  (7) result tables + CSV export
"""
import csv
import os
from dataclasses import dataclass, field

import numpy as np
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleLogic

from . import dicom_ma, figure, mird, ssde

LIMITATIONS = [
    "Single time point: no time-activity curve (instantaneous uptake, physical decay only).",
    "Urinary bladder without a voiding model (ICRP 128).",
    "S values from a non-pregnant phantom (ICRP 110 adult female).",
    "'Remainder of body' is not included as a source.",
    "Scatter from CT acquisitions that do not cover the uterus is not included.",
    "The uterus is used as a surrogate for the fetus (Russell et al. 1997; ICRP 84).",
    "SSDE uncertainty is about +-25 % (Hardy et al., Med Phys 2019).",
]


REFERENCES = [
    "Russell JR, Stabin MG, Sparks RB, Watson E. Radiation absorbed dose to the embryo/fetus from "
    "radiopharmaceuticals. Health Phys 1997;73:756-769.",
    "ICRP Publication 84. Pregnancy and medical radiation. Ann ICRP 2000;30(1).",
    "Bolch WE et al. MIRD Pamphlet No. 21. J Nucl Med 2009;50:477-484.",
    "Chauvin M et al. OpenDose: open-access resource for nuclear medicine dosimetry. "
    "J Nucl Med 2020;61:1514-1519.",
    "ICRP Publications 107 (decay data), 110 (reference phantoms) and 128 (radiopharmaceuticals).",
    "AAPM Report 204 (2011) and AAPM Report 220 (2014): size-specific dose estimates.",
    "Hardy AJ et al. Med Phys 2019;46(6).",
]


@dataclass
class CtSeries:
    """One CT acquisition as typed from the Dose Report (plus optional mA source)."""
    name: str
    ctdivol: float
    z_start: float
    z_end: float
    ma_volume_node: object = None   # volume loaded from DICOM, used to read per-slice mA


@dataclass
class CtSeriesResult:
    name: str
    z_range: tuple
    overlap_mm: float
    covers: bool
    local: ssde.LocalCtdi = None
    ssde_mgy: float = 0.0
    note: str = ""


@dataclass
class CtResult:
    target_range: tuple
    central_s: float
    water_eq_central: ssde.WaterEquivalent
    dw_mean_cm: float
    conversion_factor: float
    phantom_cm: int
    series: list = field(default_factory=list)
    central_rgb: object = None      # uint8 (rows, cols, 3): fused PET/CT with outlines
    warnings: list = field(default_factory=list)

    @property
    def total_mgy(self):
        return sum(s.ssde_mgy for s in self.series if s.covers)


class FetalDosimetryLogic(ScriptedLoadableModuleLogic):

    # ------------------------------------------------------ parameter node
    # The panel's choices live in the module's parameter node, saved with the scene:
    #   node references  PET, CT, Segmentation, CTSeriesVolume (n-th = n-th acquisition row)
    #   parameters       Radionuclide, UptakeMin, UptakeCorrection, CustomSTable,
    #                    SelfDoseCorrection, CTDIPhantom, TargetSegmentID,
    #                    Sources (JSON {segment ID: [included, S entry]}),
    #                    ManualSources (JSON {segment ID: S entry}),
    #                    CTSeries (JSON [[name, CTDIvol, z start, z end], ...])
    DEFAULT_PARAMETERS = {
        "Radionuclide": "F-18",
        "UptakeMin": "60",
        "UptakeCorrection": "true",
        "CustomSTable": "",
        "SelfDoseCorrection": "true",
        "CTDIPhantom": "32",
        "TargetSegmentID": "",
        "Sources": "{}",
        "ManualSources": "{}",
        "CTSeries": "[]",
    }

    def setDefaultParameters(self, parameterNode):
        """Not called by the widget (it reads with these defaults instead, so that a saved scene
        can still be restored into an empty node); kept for scripting."""
        for key, value in self.DEFAULT_PARAMETERS.items():
            if not parameterNode.GetParameter(key):
                parameterNode.SetParameter(key, value)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def segmentNames(segmentationNode):
        seg = segmentationNode.GetSegmentation()
        return [(seg.GetNthSegmentID(i), seg.GetNthSegment(i).GetName())
                for i in range(seg.GetNumberOfSegments())]

    @staticmethod
    def defaultSFactorsPath(radionuclide="F-18"):
        return mird.s_table_path(radionuclide)

    # ------------------------------------------------------- (1) statistics
    def segmentStatistics(self, segmentationNode, petVolumeNode, segmentIds):
        """Volume (mL) and mean (Bq/mL) of each segment, computed on the PET grid."""
        import SegmentStatistics

        ssl = SegmentStatistics.SegmentStatisticsLogic()
        p = ssl.getParameterNode()
        p.SetParameter("Segmentation", segmentationNode.GetID())
        p.SetParameter("ScalarVolume", petVolumeNode.GetID())
        p.SetParameter("visibleSegmentsOnly", "False")
        p.SetParameter("LabelmapSegmentStatisticsPlugin.enabled", "False")
        p.SetParameter("ClosedSurfaceSegmentStatisticsPlugin.enabled", "False")
        p.SetParameter("ScalarVolumeSegmentStatisticsPlugin.enabled", "True")
        ssl.computeStatistics()
        stats = ssl.getStatistics()
        out = {}
        for segId in segmentIds:
            out[segId] = (float(stats[segId, "ScalarVolumeSegmentStatisticsPlugin.volume_cm3"]),
                          float(stats[segId, "ScalarVolumeSegmentStatisticsPlugin.mean"]))
        return out

    # ------------------------------------------------------------- (2) MIRD
    def computePet(self, segmentationNode, petVolumeNode, sourceMap, sFactors, target="uterus",
                   halfLifeMin=mird.F18_HALF_LIFE_MIN,
                   phantomMassG=mird.ICRP110_FEMALE_UTERUS_MASS_G,
                   densityGmL=mird.SOFT_TISSUE_DENSITY_G_ML, correctSelfDose=True,
                   uptakeTimeMin=0.0):
        """sourceMap: {segmentId: source name in the S table}; unmapped segments are skipped.
        uptakeTimeMin: injection -> PET reference time, for the back-correction (0 = none)."""
        stats = self.segmentStatistics(segmentationNode, petVolumeNode, list(sourceMap))
        sources = [mird.SourceStats(sourceMap[segId], v, c) for segId, (v, c) in stats.items()]
        return mird.target_dose(sources, sFactors, target, halfLifeMin, phantomMassG,
                                densityGmL, correctSelfDose, uptakeTimeMin)

    def petTiming(self, petVolumeNode):
        """Injection/scan times of a DICOM-loaded PET (dict from dicom_ma.read_pet_timing)."""
        if petVolumeNode is None or slicer.dicomDatabase is None:
            return None
        uids = (petVolumeNode.GetAttribute("DICOM.instanceUIDs") or "").split()
        paths = [p for p in (slicer.dicomDatabase.fileForInstance(u) for u in uids) if p]
        if not paths:
            return None
        try:
            return dicom_ma.read_pet_timing(paths)
        except Exception:
            return None

    # ------------------------------------------------- (3)-(6) CT and SSDE
    def segmentMaskOnVolume(self, segmentationNode, segmentId, referenceVolumeNode):
        """Binary numpy array (k, j, i) of one segment resampled to the reference grid."""
        labelNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        try:
            ids = vtk.vtkStringArray()
            ids.InsertNextValue(segmentId)
            slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(
                segmentationNode, ids, labelNode, referenceVolumeNode)
            return slicer.util.arrayFromVolume(labelNode) > 0
        finally:
            slicer.mrmlScene.RemoveNode(labelNode)

    @staticmethod
    def sliceSCoordinates(volumeNode):
        """S (RAS) coordinate of the centre of every slice k of an axial volume."""
        m = vtk.vtkMatrix4x4()
        volumeNode.GetIJKToRASMatrix(m)
        dims = volumeNode.GetImageData().GetDimensions()
        ci, cj = (dims[0] - 1) / 2.0, (dims[1] - 1) / 2.0
        return np.array([m.MultiplyPoint((ci, cj, k, 1.0))[2] for k in range(dims[2])])

    @staticmethod
    def readTubeCurrent(volumeNode):
        """Per-slice (z, mA) from the DICOM files a volume was loaded from (or None)."""
        if volumeNode is None:
            return None
        uids = (volumeNode.GetAttribute("DICOM.instanceUIDs") or "").split()
        if not uids or slicer.dicomDatabase is None:
            return None
        files = [slicer.dicomDatabase.fileForInstance(uid) for uid in uids]
        files = [f for f in files if f]
        if not files:
            return None
        data = dicom_ma.read_series_headers(files)
        return data if len(data["z"]) else None

    @staticmethod
    def resampleOnSlice(movingNode, referenceNode, k):
        """Values of `movingNode` (e.g. PET) at the voxel centres of slice k of `referenceNode`
        (e.g. CT), linear interpolation; zero outside. Parent transforms are ignored."""
        from scipy import ndimage
        dims = referenceNode.GetImageData().GetDimensions()
        m = vtk.vtkMatrix4x4()
        referenceNode.GetIJKToRASMatrix(m)
        p = vtk.vtkMatrix4x4()
        movingNode.GetRASToIJKMatrix(p)
        refToMoving = slicer.util.arrayFromVTKMatrix(p) @ slicer.util.arrayFromVTKMatrix(m)
        jj, ii = np.mgrid[:dims[1], :dims[0]]
        ijk = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)]).astype(float)
        mi, mj, mk = (refToMoving @ ijk)[:3]
        values = ndimage.map_coordinates(slicer.util.arrayFromVolume(movingNode).astype(float),
                                         [mk, mj, mi], order=1, cval=0.0)
        return values.reshape(dims[1], dims[0])

    def computeCt(self, ctVolumeNode, segmentationNode, targetSegmentId, series, phantomCm=32,
                  petVolumeNode=None):
        mask = self.segmentMaskOnVolume(segmentationNode, targetSegmentId, ctVolumeNode)
        slices = np.where(mask.any(axis=(1, 2)))[0]
        if slices.size == 0:
            raise ValueError("The target segment does not intersect the CT volume")
        sCoords = self.sliceSCoordinates(ctVolumeNode)
        zs = sCoords[slices]
        targetRange = (float(zs.min()), float(zs.max()))

        # central slice = slice nearest to the S coordinate of the segment centroid
        counts = mask[slices].sum(axis=(1, 2))
        centroidS = float(np.sum(zs * counts) / counts.sum())
        kc = int(slices[np.argmin(np.abs(zs - centroidS))])

        hu = slicer.util.arrayFromVolume(ctVolumeNode)
        spacing = ctVolumeNode.GetSpacing()            # (i, j, k) = (column, row, slice)
        pix = (spacing[1], spacing[0])
        central = ssde.water_equivalent_diameter(hu[kc], pix)
        dwAll = [ssde.water_equivalent_diameter(hu[k], pix).dw_cm for k in slices]
        f = ssde.ssde_conversion_factor(central.dw_cm, phantomCm)

        petSlice = None
        if petVolumeNode is not None:
            try:
                petSlice = self.resampleOnSlice(petVolumeNode, ctVolumeNode, kc)
            except Exception:
                petSlice = None
        rgb = figure.fused_slice_rgb(hu[kc], ssde.body_mask(hu[kc]), mask[kc], petSlice)
        result = CtResult(targetRange, float(sCoords[kc]), central, float(np.mean(dwAll)), f,
                          phantomCm, central_rgb=rgb)
        # plausibility of the CT input (catches a PET or a wrong series chosen as CT)
        if central.dw_cm > 60 or central.dw_cm < 10:
            result.warnings.append(f"Implausible water-equivalent diameter ({central.dw_cm:.1f} cm): "
                                   "check that the CT volume is a CT in HU.")
        if not -300 < central.mean_hu < 150:
            result.warnings.append(f"Implausible mean HU in the body ({central.mean_hu:.0f} HU): "
                                   "check that the CT volume is a CT in HU.")
        for s in series:
            zr = (s.z_start, s.z_end)
            ov = ssde.overlap_mm(zr, targetRange)
            r = CtSeriesResult(s.name, zr, ov, ov > 0)
            if not r.covers:
                r.note = "outside uterus"
                result.series.append(r)
                continue
            curve = self.readTubeCurrent(s.ma_volume_node)
            if curve is None:
                r.local = ssde.local_ctdivol(s.ctdivol)
                r.note = "no per-slice mA"
            else:
                r.local = ssde.local_ctdivol(s.ctdivol, curve["z"], curve["ma"], targetRange)
            r.ssde_mgy = f * r.local.ctdivol_local
            result.series.append(r)
        return result

    # ------------------------------------------------------------ test phantom
    TEST_DATA_FILES = ("FetalPhantom_PET.nrrd", "FetalPhantom_CT.nrrd", "FetalPhantom.seg.nrrd")

    @staticmethod
    def testDataDir():
        return os.path.join(mird.DATA_DIR, os.pardir, "TestData")

    def loadTestPhantom(self):
        """Load the synthetic PET (Bq/mL), CT (HU) and segmentation shipped in Resources/TestData:
        elliptical body with fat layer and table, uterus, urinary bladder and gallbladder."""
        folder = os.path.normpath(self.testDataDir())
        pet, ct, seg = (os.path.join(folder, f) for f in self.TEST_DATA_FILES)
        petNode = slicer.util.loadVolume(pet, {"name": "TestPhantom PET (Bq/mL)"})
        ctNode = slicer.util.loadVolume(ct, {"name": "TestPhantom CT (HU)"})
        segNode = slicer.util.loadSegmentation(seg, {"name": "TestPhantom segmentation"})
        return petNode, ctNode, segNode

    # --------------------------------------------------------- DICOM metadata
    @staticmethod
    def dicomValue(volumeNode, tag):
        """Header value (e.g. tag '0008,0060') of the first file a volume was loaded from."""
        if volumeNode is None or slicer.dicomDatabase is None:
            return None
        uids = (volumeNode.GetAttribute("DICOM.instanceUIDs") or "").split()
        if not uids:
            return None
        path = slicer.dicomDatabase.fileForInstance(uids[0])
        if not path:
            return None
        value = slicer.dicomDatabase.fileValue(path, tag)
        return value.strip() if value else None

    def modality(self, volumeNode):
        return self.dicomValue(volumeNode, "0008,0060")

    def petUnits(self, volumeNode):
        return self.dicomValue(volumeNode, "0054,1001")

    def volumeLabel(self, volumeNode):
        """'CT series 5, STANDARD' style label for reports (falls back to the node name)."""
        mod = self.modality(volumeNode)
        if not mod:
            return volumeNode.GetName()
        number = self.dicomValue(volumeNode, "0020,0011") or "?"
        desc = self.dicomValue(volumeNode, "0008,103e") or ""
        return f"{mod} series {number}" + (f", {desc}" if desc else "")

    def checkInputs(self, petNode, ctNode):
        """List of blocking problems with the PET/CT choice (empty when fine or not DICOM)."""
        problems = []
        petMod, ctMod = self.modality(petNode), self.modality(ctNode)
        if petMod and petMod != "PT":
            problems.append(f"The PET volume is a {petMod} series, not PT.")
        units = self.petUnits(petNode)
        if petMod == "PT" and units and units.upper() != "BQML":
            problems.append(f"The PET volume is in {units}; the calculation needs BQML (Bq/mL).")
        if ctMod and ctMod != "CT":
            problems.append(f"The CT volume is a {ctMod} series, not CT.")
        if petNode is not None and petNode is ctNode:
            problems.append("The same volume is selected as PET and CT.")
        return problems

    def volumeKind(self, node):
        """'PT' or 'CT' for a volume: from the DICOM modality when the volume was loaded from DICOM,
        otherwise from its values (a CT in HU has air near -1000; a PET in Bq/mL is never
        clearly negative). None when it cannot be told."""
        if node is None or node.IsA("vtkMRMLLabelMapVolumeNode"):
            return None
        modality = self.modality(node)
        if modality in ("PT", "CT"):
            return modality
        image = node.GetImageData()
        if image is None or image.GetNumberOfPoints() == 0:
            return None
        low, high = image.GetScalarRange()
        if low <= -500:
            return "CT"
        if low >= -1 and high > 0:
            return "PT"
        return None

    def findVolume(self, modality, units=None, exclude=None):
        """First scalar volume of this kind ('PT' or 'CT'; DICOM modality or values), PET units
        checked only for DICOM volumes."""
        for node in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"):
            if node is exclude or self.volumeKind(node) != modality:
                continue
            if units and self.modality(node) and (self.petUnits(node) or "").upper() != units:
                continue
            return node
        return None

    def seriesFromVolume(self, volumeNode):
        """Prefill a CtSeries (z range, CTDIvol if present) from a DICOM-loaded volume."""
        curve = self.readTubeCurrent(volumeNode)
        if curve is not None:
            z = curve["z"]
            return CtSeries(self.volumeLabel(volumeNode),
                            curve["ctdivol"] or 0.0, float(z.max()), float(z.min()), volumeNode)
        s = self.sliceSCoordinates(volumeNode)
        return CtSeries(volumeNode.GetName(), 0.0, float(s.max()), float(s.min()), volumeNode)

    # ------------------------------------------------------------ (7) output
    @staticmethod
    def _fillTable(tableNode, headers, rows):
        tableNode.RemoveAllColumns()
        table = tableNode.GetTable()
        for h in headers:
            arr = vtk.vtkStringArray()
            arr.SetName(h)
            table.AddColumn(arr)
        table.SetNumberOfRows(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                table.SetValue(i, j, vtk.vtkVariant(str(v)))
        if hasattr(tableNode, "SetUseColumnTitleAsColumnHeader"):     # Slicer >= 5.x
            tableNode.SetUseColumnTitleAsColumnHeader(True)
        else:
            tableNode.SetUseColumnNameAsColumnHeader(True)
        tableNode.SetLocked(True)
        tableNode.Modified()

    @staticmethod
    def petRows(pet):
        rows = [[r.source + (" (self)" if r.self_dose else ""), f"{r.volume_ml:.3f}",
                 f"{r.concentration_bq_ml:.2f}", f"{r.activity_mbq:.4f}",
                 f"{r.activity_injection_mbq:.4f}",
                 f"{r.cumulated_mbq_s:.0f}", f"{r.s_table:.4e}", f"{r.s_used:.4e}",
                 f"{r.dose_mgy:.4f}"] for r in pet.sources]
        rows.append(["Total PET", "", "", "", "", "", "", "", f"{pet.total_mgy:.3f}"])
        return rows

    PET_HEADERS = ["Source", "V (mL)", "C (Bq/mL)", "A scan (MBq)", "A0 injection (MBq)",
                   "Ã (MBq·s)",
                   "S table (mGy/MBq·s)", "S used (mGy/MBq·s)", "D uterus (mGy)"]
    CT_HEADERS = ["Acquisition", "z start / end (mm)", "Overlap (mm)", "CTDIvol (mGy)",
                  "mA series", "mA uterus", "CTDI local (mGy)", "Dw (cm)", "f", "SSDE (mGy)", "Note"]

    @staticmethod
    def ctRows(ct):
        rows = []
        for s in ct.series:
            loc = s.local
            rows.append([s.name, f"{s.z_range[0]:.1f} / {s.z_range[1]:.1f}", f"{s.overlap_mm:.1f}",
                         f"{loc.ctdivol_series:.2f}" if loc else "",
                         f"{loc.ma_mean_series:.1f}" if loc and loc.modulation_corrected else "",
                         f"{loc.ma_mean_target:.1f}" if loc and loc.modulation_corrected else "",
                         f"{loc.ctdivol_local:.2f}" if loc else "",
                         f"{ct.water_eq_central.dw_cm:.2f}" if s.covers else "",
                         f"{ct.conversion_factor:.3f}" if s.covers else "",
                         f"{s.ssde_mgy:.2f}" if s.covers else "0", s.note])
        rows.append(["Total CT", "", "", "", "", "", "", "", "", f"{ct.total_mgy:.2f}", ""])
        return rows

    PET_TABLE, CT_TABLE = "FetalDosimetry PET (MIRD)", "FetalDosimetry CT (SSDE)"

    def writeTables(self, pet, ct):
        """Result table nodes; a component not computed (None) has its old table removed."""
        out = []
        for result, name, headers, rows in ((pet, self.PET_TABLE, self.PET_HEADERS, self.petRows),
                                            (ct, self.CT_TABLE, self.CT_HEADERS, self.ctRows)):
            if result is None:
                old = slicer.mrmlScene.GetFirstNodeByName(name)
                if old is not None and old.IsA("vtkMRMLTableNode"):
                    slicer.mrmlScene.RemoveNode(old)
                out.append(None)
                continue
            node = self._getOrCreateTable(name)
            self._fillTable(node, headers, rows(result))
            out.append(node)
        return tuple(out)

    @staticmethod
    def componentsLabel(pet, ct):
        if pet is not None and ct is not None:
            return "PET + CT"
        return "PET only (internal dose)" if pet is not None else "CT only (external dose)"

    @staticmethod
    def _getOrCreateTable(name):
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None or not node.IsA("vtkMRMLTableNode"):
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
        return node

    def exportCsv(self, path, pet, ct):
        """CSV of the results; pet or ct may be None when only one component was computed."""
        petMgy = pet.total_mgy if pet is not None else 0.0
        ctMgy = ct.total_mgy if ct is not None else 0.0
        total = petMgy + ctMgy
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Fetal dose estimate (uterus as surrogate)"])
            w.writerow(["Components", self.componentsLabel(pet, ct)])
            if pet is None or ct is None:
                w.writerow(["Note", "partial estimate: only one component was computed"])
            w.writerow(["D PET (mGy)", f"{petMgy:.4f}" if pet is not None else "not computed"])
            w.writerow(["D CT (mGy)", f"{ctMgy:.4f}" if ct is not None else "not computed"])
            w.writerow(["D total (mGy)", f"{total:.4f}"])
            if pet is not None and ct is not None:
                w.writerow(["CT fraction", f"{ctMgy / total:.3f}" if total else ""])
            if pet is not None:
                w.writerow([])
                w.writerow(["PET component (MIRD)"])
                w.writerow(["Target", pet.target, "V (mL)", f"{pet.target_volume_ml:.3f}",
                            "mass (g)", f"{pet.target_mass_g:.2f}",
                            "lambda (1/s)", f"{pet.decay_constant_per_s:.6e}",
                            "uptake time (min)", f"{pet.uptake_time_min:.2f}",
                            "back-correction factor", f"{pet.uptake_factor:.4f}"])
                w.writerow(self.PET_HEADERS)
                w.writerows(self.petRows(pet))
                if pet.missing_s:
                    w.writerow(["Sources without S value (not included)", *pet.missing_s])
            if ct is not None:
                w.writerow([])
                w.writerow(["CT component (SSDE)"])
                we = ct.water_eq_central
                w.writerow(["Uterus z range (mm)", f"{ct.target_range[0]:.2f}",
                            f"{ct.target_range[1]:.2f}", "central slice S (mm)", f"{ct.central_s:.2f}"])
                w.writerow(["Body area (cm2)", f"{we.area_cm2:.1f}", "mean HU", f"{we.mean_hu:.1f}",
                            "Aw (cm2)", f"{we.aw_cm2:.1f}",
                            "Dw central (cm)", f"{we.dw_cm:.2f}", "Dw mean over uterus (cm)",
                            f"{ct.dw_mean_cm:.2f}", "CTDI phantom (cm)", ct.phantom_cm])
                w.writerow(self.CT_HEADERS)
                w.writerows(self.ctRows(ct))
            w.writerow([])
            w.writerow(["Limitations"])
            for item in LIMITATIONS:
                w.writerow([item])

    # ------------------------------------------------------------ PDF report
    @staticmethod
    def rgbToQImage(rgb):
        """numpy RGB array -> QImage, through a temporary PNG written by VTK."""
        import qt
        from vtk.util import numpy_support
        if rgb is None:
            return None
        rows, cols = rgb.shape[:2]
        image = vtk.vtkImageData()
        image.SetDimensions(cols, rows, 1)
        flat = np.ascontiguousarray(rgb[::-1]).reshape(-1, 3)   # VTK origin is bottom-left
        image.GetPointData().SetScalars(numpy_support.numpy_to_vtk(flat, deep=True))
        path = os.path.join(slicer.app.temporaryPath, "FetalDosimetry_central_slice.png")
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(path)
        writer.SetInputData(image)
        writer.Write()
        q = qt.QImage(path)
        return None if q.isNull() else q

    # report helpers -------------------------------------------------------
    TEAL, TEAL_LIGHT, ZEBRA, MUTED = "#125e6e", "#e6f0f2", "#f5f8f9", "#5b6b70"

    def _htmlTable(self, headers, rows, align, widths=None, total=False):
        """Zebra table; `align` is a string of 'l'/'r'/'c' per column. Last row bold if total."""
        amap = {"l": "left", "r": "right", "c": "center"}
        ws = widths or [""] * len(headers)
        head = "".join(f"<td align='{amap[a]}' bgcolor='{self.TEAL}' width='{w}'>"
                       f"<font color='white'><b>{h}</b></font></td>"
                       for h, a, w in zip(headers, align, ws))
        body = []
        for n, row in enumerate(rows):
            bold = total and n == len(rows) - 1
            bg = self.TEAL_LIGHT if bold else (self.ZEBRA if n % 2 else "#ffffff")
            cells = "".join(f"<td align='{amap[a]}' bgcolor='{bg}'>{'<b>' if bold else ''}{v}"
                            f"{'</b>' if bold else ''}</td>" for v, a in zip(row, align))
            body.append(f"<tr>{cells}</tr>")
        return (f"<table width='100%' cellspacing='0' cellpadding='4' class='data'>"
                f"<tr>{head}</tr>{''.join(body)}</table>")

    def _kvTable(self, pairs, labelWidth="42%"):
        rows = "".join(f"<tr><td width='{labelWidth}' class='label'>{k}</td><td>{v}</td></tr>"
                       for k, v in pairs)
        return f"<table width='100%' cellspacing='0' cellpadding='2' class='kv'>{rows}</table>"

    def reportHtml(self, pet, ct, meta, withImage):
        """HTML of the PDF report; pet or ct may be None when only one component was computed."""
        hasPet, hasCt = pet is not None, ct is not None
        petMgy = pet.total_mgy if hasPet else 0.0
        ctMgy = ct.total_mgy if hasCt else 0.0
        total = petMgy + ctMgy
        date = meta.get("Date", "")
        components = self.componentsLabel(pet, ct)

        def h(text):
            return (f"<p style='font-size:10.5pt; font-weight:bold; color:{self.TEAL}; "
                    f"margin-top:12px; margin-bottom:4px;'>{text}</p>")

        def card(title, value, width):
            return (f"<td width='{width}' bgcolor='{self.TEAL_LIGHT}'><span style='font-size:7pt;'>"
                    f"{title}</span><br><span style='font-size:12pt; font-weight:bold; "
                    f"color:{self.TEAL};'>{value}</span></td>")

        warnings, sections, number = [], [], 0

        # ---- PET section
        petParams = ""
        if hasPet:
            petRows, selfNote = [], ""
            for r in pet.sources:
                name = r.source + (" *" if r.self_dose and r.s_used != r.s_table else "")
                petRows.append([name, f"{r.volume_ml:.1f}", f"{r.concentration_bq_ml:,.0f}",
                                f"{r.activity_mbq:.3f}", f"{r.activity_injection_mbq:.3f}",
                                f"{r.cumulated_mbq_s:,.0f}", f"{r.s_used:.3e}", f"{r.dose_mgy:.4f}"])
                if r.self_dose and r.s_used != r.s_table:
                    selfNote = (f"* Self-dose S corrected for mass: {r.s_table:.3e} × "
                                f"{pet.phantom_target_mass_g:.2f} g (phantom) / "
                                f"{pet.target_mass_g:.1f} g (patient) = {r.s_used:.3e} mGy/(MBq·s).")
            petRows.append(["Total", "", "", "", "", "", "", f"{pet.total_mgy:.3f}"])
            petTable = self._htmlTable(
                ["Source organ", "Volume (mL)", "C (Bq/mL)", "A scan (MBq)", "A₀ inj. (MBq)",
                 "Ã (MBq·s)", "S (mGy/MBq·s)", "Dose (mGy)"], petRows, "lrrrrrrr",
                ["19%", "10%", "11%", "10%", "11%", "12%", "14%", "13%"], total=True)
            petParams = self._kvTable([
                ("Target", f"{pet.target}, {pet.target_volume_ml:.1f} mL ({pet.target_mass_g:.1f} g)"),
                ("Decay constant λ", f"{pet.decay_constant_per_s:.4e} s⁻¹"),
                ("Uptake time Δt", (f"{pet.uptake_time_min:.1f} min" + (f" ({meta.get('_timing')})"
                                    if meta.get("_timing") else "")) if pet.uptake_time_min
                 else "not applied"),
                ("Back-correction e<sup>λΔt</sup>", f"{pet.uptake_factor:.3f}"),
            ])
            if pet.missing_s:
                warnings.append("Sources without S value, not included: " + ", ".join(pet.missing_s))
            number += 1
            sections.append(f"""{h(f"{number} · Internal dose from PET (MIRD)")}
{petTable}
<p class='small'>A = C·V at the PET reference time; A₀ = A·e<sup>λΔt</sup> at injection;
Ã = A₀/λ (instantaneous uptake at injection, physical decay only); D = Σ Ã·S(uterus ← source).
{selfNote}</p>""")

        # ---- CT section
        ctParams, figure = "", ""
        if hasCt:
            we = ct.water_eq_central
            ctRows = []
            for s in ct.series:
                loc = s.local
                ratio = (f"{loc.ma_mean_target:.0f} / {loc.ma_mean_series:.0f}"
                         if loc and loc.modulation_corrected else "n/a")
                ctRows.append([s.name, f"{max(s.z_range):.0f} to {min(s.z_range):.0f}",
                               "yes" if s.covers else "no",
                               f"{loc.ctdivol_series:.2f}" if loc else "–", ratio,
                               f"{loc.ctdivol_local:.2f}" if loc else "–",
                               f"{s.ssde_mgy:.2f}" if s.covers else "–"])
            ctRows.append(["Total", "", "", "", "", "", f"{ct.total_mgy:.2f}"])
            ctTable = self._htmlTable(
                ["Acquisition", "Scan range S (mm)", "Covers uterus", "CTDIvol (mGy)",
                 "mA uterus / series", "Local CTDIvol (mGy)", "SSDE (mGy)"], ctRows, "lrcrrrr",
                ["24%", "17%", "10%", "11%", "14%", "12%", "12%"], total=True)
            ctParams = self._kvTable([
                ("Uterus extent (S)", f"{ct.target_range[1]:.1f} to {ct.target_range[0]:.1f} mm"),
                ("Central slice", f"S = {ct.central_s:.1f} mm"),
                ("Body area / mean HU", f"{we.area_cm2:.1f} cm² / {we.mean_hu:.1f} HU"),
                ("Water-equivalent area A<sub>w</sub>", f"{we.aw_cm2:.1f} cm²"),
                ("D<sub>w</sub> central (mean)", f"{we.dw_cm:.2f} cm ({ct.dw_mean_cm:.2f} cm)"),
                (f"f(D<sub>w</sub>), {ct.phantom_cm} cm phantom", f"{ct.conversion_factor:.3f}"),
            ])
            warnings.extend(ct.warnings)
            if any(s.covers and s.local and not s.local.modulation_corrected for s in ct.series):
                warnings.append("No per-slice tube current for at least one acquisition: its "
                                "series CTDIvol was used without modulation correction.")
            number += 1
            sections.append(f"""{h(f"{number} · External dose from CT (SSDE)")}
{ctTable}
<p class='small'>Local CTDIvol = CTDIvol × mean mA over the uterus slices / mean mA over the
acquisition (DICOM 0018,1151). SSDE = f(D<sub>w</sub>) × local CTDIvol (AAPM Reports 204 and 220),
uncertainty about ±25 %. Acquisitions that do not cover the uterus are not summed.</p>""")
            caption = ("PET (hot scale) fused on CT (W 400 / L 40 HU)" if hasPet
                       else "CT (W 400 / L 40 HU)")
            image = ("<img src='slice.png' width='240'><br><span class='small'>S = "
                     f"{ct.central_s:.1f} mm. {caption}; "
                     "<font color='#0096c8'><b>body outline</b></font> used for D<sub>w</sub>; "
                     "<font color='#00a050'><b>uterus</b></font>.</span>" if withImage else "")
            number += 1
            figure = f"""<p style='page-break-before: always; font-size:10.5pt; font-weight:bold;
 color:{self.TEAL}; margin-bottom:6px;'>{number} · Central uterus slice and size correction</p>
<table width='100%' cellspacing='0' cellpadding='0'><tr>
 <td width='50%' valign='top'>{image}</td>
 <td width='4%'></td>
 <td width='46%' valign='top'>{ctParams}<p class='small'>D<sub>w</sub> (AAPM 220): body = HU &gt; −500,
 largest connected component (table removed), holes filled; A<sub>w</sub> = Σ(HU/1000 + 1)·pixel
 area; D<sub>w</sub> = 2√(A<sub>w</sub>/π). f(D<sub>w</sub>) from the AAPM 204 exponential fit.</p></td>
</tr></table>"""

        # ---- head
        if hasPet and hasCt:
            subtitle = "PET/CT in pregnancy · MIRD + SSDE · uterus as fetal surrogate"
            frac = f"{100 * ctMgy / total:.0f} %" if total else "–"
            cards = (card("PET · INTERNAL (MIRD)", f"{petMgy:.2f} mGy", "23%")
                     + card("CT · EXTERNAL (SSDE)", f"{ctMgy:.2f} mGy", "23%")
                     + card("CT SHARE", frac, "23%"))
            totalTitle = "ESTIMATED FETAL DOSE"
            partial = ""
        else:
            only = "PET" if hasPet else "CT"
            missing = "CT (external)" if hasPet else "PET (internal)"
            subtitle = (f"{'PET · MIRD' if hasPet else 'CT · SSDE'} only · uterus as fetal surrogate")
            cards = card(f"{only} · {'INTERNAL (MIRD)' if hasPet else 'EXTERNAL (SSDE)'}",
                         f"{total:.2f} mGy", "35%") + card("NOT COMPUTED", missing, "34%")
            totalTitle = f"FETAL DOSE · {only} ONLY"
            partial = (f"<p class='warn'>Partial estimate: only the {only} component was computed. "
                       f"The {missing} dose is not included.</p>")
        verdict = ("below the ~100 mGy threshold for deterministic effects" if total < 100 else
                   "<font color='#b00000'>at or above the ~100 mGy threshold for deterministic "
                   "effects</font>")
        warnHtml = partial + "".join(f"<p class='warn'>⚠ {w}</p>" for w in warnings)
        study = self._kvTable([("Components", components)]
                              + [(k, v) for k, v in meta.items()
                                 if k != "Date" and not k.startswith("_")])
        rightTitle, rightBlock = (("Internal dose parameters", petParams) if hasPet
                                  else ("External dose parameters", ctParams))
        limits = "".join(f"<li>{x}</li>" for x in LIMITATIONS)
        refs = "".join(f"<li>{r}</li>" for r in REFERENCES)

        return f"""
<html><head><style>
 body  {{ font-family: 'DejaVu Sans', 'Helvetica', sans-serif; font-size: 8.5pt; color: #1d2a2e; }}
 .data  {{ font-size: 7.8pt; }}
 .kv    {{ font-size: 8pt; }}
 .label {{ color: {self.MUTED}; }}
 .small {{ font-size: 7.5pt; color: {self.MUTED}; }}
 .warn  {{ font-size: 7.8pt; color: #a14a00; }}
</style></head><body>

<table width='100%' cellspacing='0' cellpadding='0'><tr>
 <td><span style='font-size:17pt; font-weight:bold; color:{self.TEAL};'>Fetal Dose Estimate</span><br>
  <span class='small'>{subtitle}</span></td>
 <td align='right' class='small'>Report date<br><b>{date}</b></td>
</tr></table>
<hr>

<table width='100%' cellspacing='3' cellpadding='7'><tr>
 <td width='31%' bgcolor='{self.TEAL}'><font color='white'>
  <span style='font-size:7pt;'>{totalTitle}</span><br>
  <span style='font-size:17pt; font-weight:bold;'>{total:.2f}</span>
  <span style='font-size:10pt;'> mGy</span></font></td>
 {cards}
</tr></table>
<p class='small'>The estimate is {verdict}.</p>
{warnHtml}

<table width='100%' cellspacing='0' cellpadding='0'><tr>
 <td width='52%'>{h("Study")}{study}</td>
 <td width='4%'></td>
 <td width='44%'>{h(rightTitle)}{rightBlock}</td>
</tr></table>

{"".join(sections)}
{figure}

{h("Limitations")}<ul class='small'>{limits}</ul>
{h("References")}<ol class='small'>{refs}</ol>
<hr>
<p class='small'><i>Generated with SlicerFetalDosimetry (3D Slicer). For research and education;
not a medical device. Results must be reviewed by a qualified medical physicist.</i></p>
</body></html>"""

    def exportPdf(self, path, pet, ct, meta, withImage=True):
        """Write the PDF report (Qt rich-text document printed to an A4 PDF).
        pet or ct may be None when only one component was computed."""
        import qt
        image = self.rgbToQImage(ct.central_rgb) if (withImage and ct is not None) else None
        printer = qt.QPrinter(qt.QPrinter.HighResolution)
        printer.setOutputFormat(qt.QPrinter.PdfFormat)
        printer.setPageSize(qt.QPageSize(qt.QPageSize.A4))
        printer.setPageMargins(qt.QMarginsF(16, 14, 16, 14), qt.QPageLayout.Millimeter)
        printer.setOutputFileName(path)
        printer.setDocName("Fetal dose estimate")
        doc = qt.QTextDocument()
        doc.setDocumentMargin(0)
        if image is not None:
            doc.addResource(qt.QTextDocument.ImageResource, qt.QUrl("slice.png"), image)
        doc.setHtml(self.reportHtml(pet, ct, meta, image is not None))
        doc.print_(printer)
