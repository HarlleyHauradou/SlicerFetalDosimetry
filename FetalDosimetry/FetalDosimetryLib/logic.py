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

from . import dicom_ma, mird, ssde

LIMITATIONS = [
    "Single time point: no time-activity curve (instantaneous uptake, physical decay only).",
    "Urinary bladder without a voiding model (ICRP 128).",
    "S values from a non-pregnant phantom (ICRP 110 adult female).",
    "'Remainder of body' is not included as a source.",
    "Scatter from CT acquisitions that do not cover the uterus is not included.",
    "The uterus is used as a surrogate for the fetus (Russell et al. 1997; ICRP 84).",
    "SSDE uncertainty is about +-25 % (Hardy et al., Med Phys 2019).",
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
    central_rgb: object = None      # uint8 (rows, cols, 3): CT + body (cyan) + uterus (yellow)

    @property
    def total_mgy(self):
        return sum(s.ssde_mgy for s in self.series if s.covers)


class FetalDosimetryLogic(ScriptedLoadableModuleLogic):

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
                   densityGmL=mird.SOFT_TISSUE_DENSITY_G_ML, correctSelfDose=True):
        """sourceMap: {segmentId: source name in the S table}; unmapped segments are skipped."""
        stats = self.segmentStatistics(segmentationNode, petVolumeNode, list(sourceMap))
        sources = [mird.SourceStats(sourceMap[segId], v, c) for segId, (v, c) in stats.items()]
        return mird.target_dose(sources, sFactors, target, halfLifeMin, phantomMassG,
                                densityGmL, correctSelfDose)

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

    def computeCt(self, ctVolumeNode, segmentationNode, targetSegmentId, series, phantomCm=32):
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

        result = CtResult(targetRange, float(sCoords[kc]), central, float(np.mean(dwAll)), f,
                          phantomCm, central_rgb=self.sliceOverlay(hu[kc], mask[kc]))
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

    @staticmethod
    def sliceOverlay(huSlice, targetSlice, window=(-160.0, 240.0)):
        """RGB picture of the central slice for the report: CT in soft-tissue window, outline of
        the body mask used for Dw (cyan) and of the uterus (yellow)."""
        from scipy import ndimage
        lo, hi = window
        gray = (np.clip((np.asarray(huSlice, float) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        for mask, color in ((ssde.body_mask(huSlice), (0, 220, 255)), (targetSlice, (255, 220, 0))):
            edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
            rgb[edge] = color
        return rgb

    def seriesFromVolume(self, volumeNode):
        """Prefill a CtSeries (z range, CTDIvol if present) from a DICOM-loaded volume."""
        curve = self.readTubeCurrent(volumeNode)
        if curve is not None:
            z = curve["z"]
            return CtSeries(curve["series_description"] or volumeNode.GetName(),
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
                 f"{r.cumulated_mbq_s:.0f}", f"{r.s_table:.4e}", f"{r.s_used:.4e}",
                 f"{r.dose_mgy:.4f}"] for r in pet.sources]
        rows.append(["Total PET", "", "", "", "", "", "", f"{pet.total_mgy:.3f}"])
        return rows

    PET_HEADERS = ["Source", "V (mL)", "C (Bq/mL)", "A (MBq)", "Ã (MBq·s)",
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

    def writeTables(self, pet, ct):
        petTable = self._getOrCreateTable("FetalDosimetry PET (MIRD)")
        ctTable = self._getOrCreateTable("FetalDosimetry CT (SSDE)")
        self._fillTable(petTable, self.PET_HEADERS, self.petRows(pet))
        self._fillTable(ctTable, self.CT_HEADERS, self.ctRows(ct))
        return petTable, ctTable

    @staticmethod
    def _getOrCreateTable(name):
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None or not node.IsA("vtkMRMLTableNode"):
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
        return node

    def exportCsv(self, path, pet, ct):
        total = pet.total_mgy + ct.total_mgy
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Fetal dose estimate (uterus as surrogate)"])
            w.writerow(["D PET (mGy)", f"{pet.total_mgy:.4f}"])
            w.writerow(["D CT (mGy)", f"{ct.total_mgy:.4f}"])
            w.writerow(["D total (mGy)", f"{total:.4f}"])
            w.writerow(["CT fraction", f"{ct.total_mgy / total:.3f}" if total else ""])
            w.writerow([])
            w.writerow(["PET component (MIRD)"])
            w.writerow(["Target", pet.target, "V (mL)", f"{pet.target_volume_ml:.3f}",
                        "mass (g)", f"{pet.target_mass_g:.2f}",
                        "lambda (1/s)", f"{pet.decay_constant_per_s:.6e}"])
            w.writerow(self.PET_HEADERS)
            w.writerows(self.petRows(pet))
            if pet.missing_s:
                w.writerow(["Sources without S value (not included)", *pet.missing_s])
            w.writerow([])
            w.writerow(["CT component (SSDE)"])
            we = ct.water_eq_central
            w.writerow(["Uterus z range (mm)", f"{ct.target_range[0]:.2f}", f"{ct.target_range[1]:.2f}",
                        "central slice S (mm)", f"{ct.central_s:.2f}"])
            w.writerow(["Body area (cm2)", f"{we.area_cm2:.1f}", "mean HU", f"{we.mean_hu:.1f}",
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

    def reportHtml(self, pet, ct, meta, withImage):
        total = pet.total_mgy + ct.total_mgy
        frac = f"{100 * ct.total_mgy / total:.0f} %" if total else "-"
        we = ct.water_eq_central

        def table(headers, rows):
            head = "".join(f"<th>{h}</th>" for h in headers)
            body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
            return f"<table class='t' cellspacing='0' cellpadding='3'><tr>{head}</tr>{body}</table>"

        metaRows = "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in meta.items())
        missing = (f"<p class='warn'>Sources without S value (not included): "
                   f"{', '.join(pet.missing_s)}</p>" if pet.missing_s else "")
        image = ("<p><img src='slice.png' width='300'><br>"
                 f"<i>Central uterus slice (S = {ct.central_s:.2f} mm): body outline used for "
                 "D<sub>w</sub> in cyan, uterus in yellow.</i></p>" if withImage else "")
        limits = "".join(f"<li>{x}</li>" for x in LIMITATIONS)
        return f"""
<html><head><style>
 body {{ font-family: sans-serif; font-size: 9pt; }}
 h1 {{ font-size: 15pt; color: #125e6e; }} h2 {{ font-size: 11pt; color: #125e6e; }}
 .t {{ font-size: 7.5pt; }}
 .t th {{ background: #e3eef0; border: 1px solid #999; }} .t td {{ border: 1px solid #bbb; }}
 .box {{ background: #f3f8f9; border: 1px solid #125e6e; padding: 6px; font-size: 11pt; }}
 .warn {{ color: #b35900; }}
</style></head><body>
<h1>Fetal dose estimate: PET/CT</h1>
<table>{metaRows}</table>
<p class='box'><b>Fetal dose (uterus as surrogate) = {total:.2f} mGy</b><br>
PET (internal, MIRD) {pet.total_mgy:.2f} mGy + CT (external, SSDE) {ct.total_mgy:.2f} mGy;
CT fraction {frac}.</p>
<h2>PET component (MIRD)</h2>
<p>Target {pet.target}: V = {pet.target_volume_ml:.1f} mL, mass {pet.target_mass_g:.1f} g;
λ = {pet.decay_constant_per_s:.4e} s⁻¹. Ã = A/λ (instantaneous uptake, physical decay only);
D = Σ Ã·S; self-dose S rescaled by phantom mass / patient mass.</p>
{table(self.PET_HEADERS, self.petRows(pet))}
{missing}
<h2>CT component (SSDE)</h2>
<p>Uterus z range {ct.target_range[0]:.2f} to {ct.target_range[1]:.2f} mm; central slice
S = {ct.central_s:.2f} mm: body area {we.area_cm2:.1f} cm², mean {we.mean_hu:.1f} HU,
D<sub>w</sub> = {we.dw_cm:.2f} cm (mean over uterus {ct.dw_mean_cm:.2f} cm),
f({ct.phantom_cm} cm) = {ct.conversion_factor:.3f}. Local CTDIvol = CTDIvol × mean mA (uterus) /
mean mA (series). SSDE = f × local CTDIvol (±25 %).</p>
{table(self.CT_HEADERS, self.ctRows(ct))}
{image}
<h2>Limitations</h2><ul>{limits}</ul>
<h2>References</h2>
<p>Russell et al., Health Phys 1997;73:756. ICRP 84; ICRP 107; ICRP 110; ICRP 128.
Bolch et al., MIRD Pamphlet 21, J Nucl Med 2009;50:477. Chauvin et al. (OpenDose),
J Nucl Med 2020;61:1514. AAPM Reports 204 and 220. Hardy et al., Med Phys 2019;46(6).</p>
<p><i>Generated by the 3D Slicer extension SlicerFetalDosimetry. For research and education;
not a medical device. Results must be reviewed by a qualified medical physicist.</i></p>
</body></html>"""

    def exportPdf(self, path, pet, ct, meta, withImage=True):
        """Write a one-document PDF report (Qt text document printed to PDF)."""
        import qt
        image = self.rgbToQImage(ct.central_rgb) if withImage else None
        doc = qt.QTextDocument()
        if image is not None:
            doc.addResource(qt.QTextDocument.ImageResource, qt.QUrl("slice.png"), image)
        doc.setHtml(self.reportHtml(pet, ct, meta, image is not None))
        printer = qt.QPrinter(qt.QPrinter.HighResolution)
        printer.setOutputFormat(qt.QPrinter.PdfFormat)
        printer.setPageSize(qt.QPageSize(qt.QPageSize.A4))
        printer.setPageMargins(qt.QMarginsF(15, 15, 15, 15), qt.QPageLayout.Millimeter)
        printer.setOutputFileName(path)
        doc.print_(printer)
