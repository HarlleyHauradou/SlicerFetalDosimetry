"""
FetalDosimetry - 3D Slicer module.

Fetal (uterine) absorbed dose for a pregnant patient undergoing 18F-FDG PET/CT:
    D_fetus ~ D_uterus = D_PET (MIRD, OpenDose S values, self-dose mass correction)
                       + D_CT  (SSDE, AAPM 204/220, local CTDIvol from tube-current modulation)

This file holds the module description, the widget and the self-test.
All physics is in FetalDosimetryLib (mird.py, ssde.py, dicom_ma.py); logic.py talks to the scene.
"""
import importlib
import os

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleTest,
                                           ScriptedLoadableModuleWidget)
from slicer.util import VTKObservationMixin

import FetalDosimetryLib
from FetalDosimetryLib import dicom_ma, logic as logic_module, mird, ssde

IGNORE = "(ignore)"
COL_NAME, COL_CTDI, COL_ZSTART, COL_ZEND, COL_MA = range(5)


# ----------------------------------------------------------------------------
class FetalDosimetry(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Fetal Dosimetry"
        self.parent.categories = ["Nuclear Medicine"]
        self.parent.dependencies = ["SegmentStatistics"]
        self.parent.contributors = ["Harlley Hauradou"]
        self.parent.helpText = """
Estimates the absorbed dose to the fetus of a pregnant patient undergoing 18F-FDG PET/CT,
using the uterus as a surrogate for the fetus.<br>
<b>PET:</b> MIRD formalism with OpenDose S values (ICRP 110 adult female) and self-dose mass
correction; activities from Segment Statistics on the PET (Bq/mL).<br>
<b>CT:</b> Size-Specific Dose Estimate (AAPM Reports 204 and 220) with the CTDIvol corrected
for tube-current modulation over the uterus slices.<br>
See the <a href="https://github.com/HarlleyHauradou/SlicerFetalDosimetry">documentation</a>.
"""
        self.parent.acknowledgementText = """
Developed as part of the Diplomatura en Física Médica Clínica (Medicina Nuclear).
S values from OpenDose (Chauvin et al., J Nucl Med 2020). SSDE method from AAPM Reports 204 and 220.
"""


# ----------------------------------------------------------------------------
def _nodeSelector(nodeTypes, tooltip, noneEnabled=False):
    w = slicer.qMRMLNodeComboBox()
    w.nodeTypes = nodeTypes
    w.selectNodeUponCreation = False
    w.addEnabled = False
    w.removeEnabled = False
    w.noneEnabled = noneEnabled
    w.showHidden = False
    w.setMRMLScene(slicer.mrmlScene)
    w.setToolTip(tooltip)
    return w


def _spin(value, minimum, maximum, decimals, suffix="", step=None):
    s = qt.QDoubleSpinBox()
    s.setRange(minimum, maximum)
    s.setDecimals(decimals)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if step:
        s.setSingleStep(step)
    return s


class FetalDosimetryWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.sFactors = {}
        self.lastPet = None
        self.lastCt = None

    # ------------------------------------------------------------------ setup
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = logic_module.FetalDosimetryLogic()

        # ---------------- inputs
        inputs = ctk.ctkCollapsibleButton()
        inputs.text = "Inputs"
        self.layout.addWidget(inputs)
        form = qt.QFormLayout(inputs)

        self.petSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                         "PET volume in activity concentration (Bq/mL, BQML units).")
        form.addRow("PET volume (Bq/mL):", self.petSelector)
        self.ctSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                        "CT volume in HU used for the water-equivalent diameter "
                                        "(e.g. the STANDARD kernel reconstruction of the whole-body CT).")
        form.addRow("CT volume (HU):", self.ctSelector)
        self.segSelector = _nodeSelector(["vtkMRMLSegmentationNode"],
                                         "Segmentation with the uterus and the source organs.")
        form.addRow("Segmentation:", self.segSelector)
        self.targetCombo = qt.QComboBox()
        self.targetCombo.setToolTip("Segment used as fetal surrogate (target organ).")
        form.addRow("Target segment (uterus):", self.targetCombo)

        self.sPath = ctk.ctkPathLineEdit()
        self.sPath.filters = ctk.ctkPathLineEdit.Files
        self.sPath.nameFilters = ["CSV (*.csv)", "All files (*)"]
        self.sPath.settingKey = "FetalDosimetry/SFactorsPath"
        if not self.sPath.currentPath or not os.path.isfile(self.sPath.currentPath):
            self.sPath.currentPath = self.logic.defaultSFactorsPath()
        self.sPath.setToolTip("CSV with columns 'source' and 'S_mGy_per_MBq_s' (S(uterus <- source)).")
        form.addRow("S factors (CSV):", self.sPath)
        self.sTargetName = qt.QLineEdit("uterus")
        self.sTargetName.setToolTip("Name of the target organ in the S table (its self-dose row).")
        form.addRow("Target name in S table:", self.sTargetName)

        self.halfLife = _spin(mird.F18_HALF_LIFE_MIN, 0.01, 1e6, 2, " min")
        form.addRow("Physical half-life:", self.halfLife)
        self.phantomMass = _spin(mird.ICRP110_FEMALE_UTERUS_MASS_G, 0.01, 1e5, 2, " g")
        self.phantomMass.setToolTip("Target mass in the phantom used to compute the S values.")
        form.addRow("Phantom target mass:", self.phantomMass)
        self.density = _spin(mird.SOFT_TISSUE_DENSITY_G_ML, 0.1, 3.0, 3, " g/mL", 0.01)
        form.addRow("Target density:", self.density)
        self.correctSelf = qt.QCheckBox("Rescale self-dose S to the patient's target mass")
        self.correctSelf.checked = True
        form.addRow(self.correctSelf)

        # ---------------- source mapping
        mapping = ctk.ctkCollapsibleButton()
        mapping.text = "Source organs (segment -> S table entry)"
        self.layout.addWidget(mapping)
        ml = qt.QVBoxLayout(mapping)
        self.sourceTable = qt.QTableWidget(0, 2)
        self.sourceTable.setHorizontalHeaderLabels(["Segment", "Source in S table"])
        self.sourceTable.horizontalHeader().setStretchLastSection(True)
        self.sourceTable.verticalHeader().visible = False
        self.sourceTable.setMinimumHeight(150)
        ml.addWidget(self.sourceTable)
        ml.addWidget(qt.QLabel("Segments are matched by name (case, '_' and '-' ignored). "
                               "Several segments may map to the same source (e.g. both kidneys)."))

        # ---------------- CT acquisitions
        ctBox = ctk.ctkCollapsibleButton()
        ctBox.text = "CT acquisitions (from the Dose Report)"
        self.layout.addWidget(ctBox)
        cl = qt.QVBoxLayout(ctBox)
        self.seriesTable = qt.QTableWidget(0, 5)
        self.seriesTable.setHorizontalHeaderLabels(
            ["Acquisition", "CTDIvol (mGy)", "z start (mm)", "z end (mm)", "mA from volume"])
        self.seriesTable.horizontalHeader().setStretchLastSection(True)
        self.seriesTable.verticalHeader().visible = False
        self.seriesTable.setMinimumHeight(120)
        self.seriesTable.setToolTip(
            "One row per CT acquisition (not per reconstruction). z is the scanner table position "
            "(DICOM z = Slicer S; e.g. 'I100' in the Dose Report = S -100 mm). 'mA from volume': a volume "
            "of the same acquisition loaded from the DICOM database; its per-slice tube current "
            "corrects the CTDIvol for modulation and its range fills z start/end.")
        cl.addWidget(self.seriesTable)
        row = qt.QHBoxLayout()
        self.addSeriesButton = qt.QPushButton("Add acquisition")
        self.removeSeriesButton = qt.QPushButton("Remove selected")
        row.addWidget(self.addSeriesButton)
        row.addWidget(self.removeSeriesButton)
        cl.addLayout(row)
        phantomRow = qt.QFormLayout()
        self.phantomCombo = qt.QComboBox()
        self.phantomCombo.addItems(["32 cm (body)", "16 cm (head)"])
        phantomRow.addRow("CTDIvol reference phantom:", self.phantomCombo)
        cl.addLayout(phantomRow)

        # ---------------- compute and results
        self.computeButton = qt.QPushButton("Compute fetal dose")
        self.computeButton.toolTip = "Run PET (MIRD) and CT (SSDE) components."
        self.computeButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.layout.addWidget(self.computeButton)

        results = ctk.ctkCollapsibleButton()
        results.text = "Results"
        self.layout.addWidget(results)
        rl = qt.QVBoxLayout(results)
        self.summaryLabel = qt.QLabel("")
        self.summaryLabel.wordWrap = True
        self.summaryLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        rl.addWidget(self.summaryLabel)
        rl.addWidget(qt.QLabel("PET component (MIRD):"))
        self.petView = slicer.qMRMLTableView()
        self.petView.setMRMLScene(slicer.mrmlScene)
        self.petView.setMinimumHeight(180)
        rl.addWidget(self.petView)
        rl.addWidget(qt.QLabel("CT component (SSDE):"))
        self.ctView = slicer.qMRMLTableView()
        self.ctView.setMRMLScene(slicer.mrmlScene)
        self.ctView.setMinimumHeight(120)
        rl.addWidget(self.ctView)
        self.exportButton = qt.QPushButton("Export CSV report...")
        self.exportButton.enabled = False
        rl.addWidget(self.exportButton)
        lim = qt.QLabel("<b>Limitations</b><ul>" + "".join(
            f"<li>{x}</li>" for x in logic_module.LIMITATIONS) + "</ul>")
        lim.wordWrap = True
        rl.addWidget(lim)

        self.layout.addStretch(1)

        # ---------------- connections
        self.segSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationChanged)
        self.sPath.connect("currentPathChanged(QString)", self.onSFactorsChanged)
        self.addSeriesButton.connect("clicked()", lambda: self.addSeriesRow())
        self.removeSeriesButton.connect("clicked()", self.onRemoveSeries)
        self.computeButton.connect("clicked()", self.onCompute)
        self.exportButton.connect("clicked()", self.onExport)

        self.onSFactorsChanged(self.sPath.currentPath)
        self.onSegmentationChanged(self.segSelector.currentNode())

    def cleanup(self):
        self.removeObservers()

    # ------------------------------------------------------------- S factors
    def onSFactorsChanged(self, path):
        try:
            self.sFactors = mird.load_s_factors(path) if path and os.path.isfile(path) else {}
        except Exception as e:
            self.sFactors = {}
            slicer.util.errorDisplay(f"Could not read S factor table:\n{e}")
        self.refreshSegments()

    # ---------------------------------------------------------- segmentation
    def onSegmentationChanged(self, node):
        """New segmentation selected: watch it so added/renamed segments refresh the lists."""
        self.removeObservers(self.onSegmentsModified)
        if node is not None:
            seg = node.GetSegmentation()
            for event in (slicer.vtkSegmentation.SegmentAdded, slicer.vtkSegmentation.SegmentRemoved,
                          slicer.vtkSegmentation.SegmentModified):
                self.addObserver(seg, event, self.onSegmentsModified)
        self.refreshSegments()

    def onSegmentsModified(self, caller=None, event=None):
        self.refreshSegments()

    def enter(self):
        self.refreshSegments()

    def refreshSegments(self):
        node = self.segSelector.currentNode()
        previous = {}                                 # keep the user's choices by segment ID
        for row in range(self.sourceTable.rowCount):
            previous[self.sourceTable.item(row, 0).data(qt.Qt.UserRole)] = \
                self.sourceTable.cellWidget(row, 1).currentText
        previousTarget = self.targetCombo.currentData
        self.targetCombo.clear()
        self.sourceTable.setRowCount(0)
        if node is None:
            return
        segments = self.logic.segmentNames(node)
        choices = [IGNORE] + sorted(self.sFactors)
        targetKey = mird.normalize_name(self.sTargetName.text)
        for row, (segId, name) in enumerate(segments):
            self.targetCombo.addItem(name, segId)
            if mird.normalize_name(name) == targetKey or "uter" in name.lower():
                self.targetCombo.setCurrentIndex(row)
            self.sourceTable.insertRow(row)
            item = qt.QTableWidgetItem(name)
            item.setData(qt.Qt.UserRole, segId)
            item.setFlags(qt.Qt.ItemIsEnabled)
            self.sourceTable.setItem(row, 0, item)
            combo = qt.QComboBox()
            combo.addItems(choices)
            key = mird.normalize_name(name)
            match = key if key in self.sFactors else self._fuzzyMatch(key)
            choice = previous.get(segId)
            keep = choice in choices and choice != IGNORE   # re-match ignored ones (renamed segments)
            combo.setCurrentText(choice if keep else (match or IGNORE))
            self.sourceTable.setCellWidget(row, 1, combo)
        if previousTarget is not None:
            idx = self.targetCombo.findData(previousTarget)
            if idx >= 0:
                self.targetCombo.setCurrentIndex(idx)
        self.sourceTable.resizeColumnToContents(0)

    def _fuzzyMatch(self, key):
        """'kidney left' -> 'kidneys', 'bladder' -> 'urinary bladder'."""
        for name in self.sFactors:
            if key.rstrip("s") and (key.rstrip("s") in name or name.rstrip("s") in key):
                return name
            if key.split(" ")[0].rstrip("s") == name.rstrip("s"):
                return name
        return None

    def sourceMap(self):
        out = {}
        for row in range(self.sourceTable.rowCount):
            segId = self.sourceTable.item(row, 0).data(qt.Qt.UserRole)
            src = self.sourceTable.cellWidget(row, 1).currentText
            if src != IGNORE:
                out[segId] = src
        return out

    # ----------------------------------------------------------- CT series
    def addSeriesRow(self, name="", ctdivol=0.0, zStart=0.0, zEnd=0.0, maNode=None):
        t = self.seriesTable
        row = t.rowCount
        t.insertRow(row)
        t.setItem(row, COL_NAME, qt.QTableWidgetItem(name or f"Acquisition {row + 1}"))
        for col, v in ((COL_CTDI, ctdivol), (COL_ZSTART, zStart), (COL_ZEND, zEnd)):
            t.setItem(row, col, qt.QTableWidgetItem(f"{v:g}"))
        sel = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                            "Volume of this acquisition loaded from DICOM (per-slice mA).",
                            noneEnabled=True)
        sel.setCurrentNode(maNode)
        sel.connect("currentNodeChanged(vtkMRMLNode*)",
                    lambda node, s=sel: self.onSeriesVolumeChanged(s, node))
        t.setCellWidget(row, COL_MA, sel)

    def onSeriesVolumeChanged(self, selector, node):
        if node is None:
            return
        t = self.seriesTable
        row = next((r for r in range(t.rowCount) if t.cellWidget(r, COL_MA) is selector), None)
        if row is None:
            return
        try:
            s = self.logic.seriesFromVolume(node)
        except Exception:
            return
        t.item(row, COL_ZSTART).setText(f"{s.z_start:g}")
        t.item(row, COL_ZEND).setText(f"{s.z_end:g}")
        if s.ctdivol and float(t.item(row, COL_CTDI).text() or 0) == 0:
            t.item(row, COL_CTDI).setText(f"{s.ctdivol:g}")

    def onRemoveSeries(self):
        rows = sorted({i.row() for i in self.seriesTable.selectedIndexes()}, reverse=True)
        for r in rows:
            self.seriesTable.removeRow(r)

    def ctSeries(self):
        out = []
        t = self.seriesTable
        for r in range(t.rowCount):
            def num(col):
                return float(t.item(r, col).text().replace(",", "."))
            out.append(logic_module.CtSeries(t.item(r, COL_NAME).text(), num(COL_CTDI),
                                             num(COL_ZSTART), num(COL_ZEND),
                                             t.cellWidget(r, COL_MA).currentNode()))
        return out

    # --------------------------------------------------------------- compute
    def onCompute(self):
        pet, ct, seg = (self.petSelector.currentNode(), self.ctSelector.currentNode(),
                        self.segSelector.currentNode())
        if not (pet and ct and seg):
            slicer.util.errorDisplay("Select the PET volume, the CT volume and the segmentation.")
            return
        if self.targetCombo.currentIndex < 0:
            slicer.util.errorDisplay("Select the target (uterus) segment.")
            return
        targetSegId = self.targetCombo.currentData
        sourceMap = self.sourceMap()
        targetName = mird.normalize_name(self.sTargetName.text)
        if sourceMap.get(targetSegId) is None:
            sourceMap[targetSegId] = targetName      # target always contributes self-dose
        try:
            series = self.ctSeries()
        except ValueError:
            slicer.util.errorDisplay("CT acquisitions: CTDIvol and z must be numbers.")
            return
        if not series:
            slicer.util.warningDisplay("No CT acquisition entered: only the PET component "
                                       "will contribute.")
        with slicer.util.tryWithErrorDisplay("Fetal dose computation failed.", waitCursor=True):
            self.lastPet = self.logic.computePet(
                seg, pet, sourceMap, self.sFactors, targetName, self.halfLife.value,
                self.phantomMass.value, self.density.value, self.correctSelf.checked)
            phantomCm = 32 if self.phantomCombo.currentIndex == 0 else 16
            self.lastCt = self.logic.computeCt(ct, seg, targetSegId, series, phantomCm)
            petTable, ctTable = self.logic.writeTables(self.lastPet, self.lastCt)
            self.petView.setMRMLTableNode(petTable)
            self.ctView.setMRMLTableNode(ctTable)
            self.showSummary()
            self.exportButton.enabled = True

    def showSummary(self):
        p, c = self.lastPet, self.lastCt
        total = p.total_mgy + c.total_mgy
        we = c.water_eq_central
        frac = f"{100 * c.total_mgy / total:.0f} %" if total else "-"
        text = (f"<b>Fetal dose (uterus) = {total:.2f} mGy</b> "
                f"(PET {p.total_mgy:.2f} mGy + CT {c.total_mgy:.2f} mGy; CT = {frac})<br>"
                f"Target volume {p.target_volume_ml:.1f} mL (mass {p.target_mass_g:.1f} g); "
                f"z range {c.target_range[0]:.2f} to {c.target_range[1]:.2f} mm; "
                f"central slice S = {c.central_s:.2f} mm.<br>"
                f"Central slice: body area {we.area_cm2:.1f} cm², mean {we.mean_hu:.1f} HU, "
                f"Dw = {we.dw_cm:.2f} cm (mean over uterus {c.dw_mean_cm:.2f} cm), "
                f"f({c.phantom_cm} cm) = {c.conversion_factor:.3f}.")
        if p.missing_s:
            text += ("<br><span style='color:#b35900'>Sources without S value, not included: "
                     + ", ".join(p.missing_s) + "</span>")
        if total >= 100:
            text += "<br><span style='color:#b00'>Above ~100 mGy deterministic threshold.</span>"
        self.summaryLabel.text = text

    def onExport(self):
        path = qt.QFileDialog.getSaveFileName(self.parent, "Export fetal dose report",
                                              "fetal_dose_report.csv", "CSV (*.csv)")
        if path:
            self.logic.exportCsv(path, self.lastPet, self.lastCt)

    # ------------------------------------------------------------ reload
    def onReload(self):
        """Also reload the FetalDosimetryLib package (Developer mode 'Reload')."""
        for mod in (mird, ssde, dicom_ma, logic_module, FetalDosimetryLib):
            importlib.reload(mod)
        ScriptedLoadableModuleWidget.onReload(self)


# ----------------------------------------------------------------------------
class FetalDosimetryTest(ScriptedLoadableModuleTest):

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_PureFunctions()
        self.setUp()
        self.test_SyntheticPhantom()

    def test_PureFunctions(self):
        self.delayDisplay("Generic values")
        lam = mird.decay_constant()
        cum = mird.cumulated_activity_mbq_s(mird.organ_activity_mbq(3000.0, 500.0), lam)
        self.assertAlmostEqual(cum * lam, 1.5, places=6)            # 3000 Bq/mL x 500 mL
        self.assertAlmostEqual(ssde.ssde_conversion_factor(30.0),
                               3.704369 * np.exp(-0.03671937 * 30.0), places=6)
        self.delayDisplay("OK")

    def test_SyntheticPhantom(self):
        """Water cylinder CT, uniform PET, uterus and bladder spheres."""
        self.delayDisplay("Building synthetic phantom")
        shape = (60, 80, 80)                       # k, j, i
        spacing = 5.0
        k, j, i = np.ogrid[:shape[0], :shape[1], :shape[2]]
        cx = (shape[2] - 1) / 2.0
        r = np.hypot((i - cx) * spacing, (j - cx) * spacing)
        ct = np.full(shape, -1000.0, dtype=np.float32)
        ct[np.broadcast_to(r <= 150.0, shape)] = 0.0

        def sphere(kc, radius_mm):
            return ((k - kc) * spacing) ** 2 + ((j - cx) * spacing) ** 2 + \
                   ((i - cx) * spacing) ** 2 <= radius_mm ** 2

        uterus = sphere(30, 40.0)
        bladder = sphere(18, 20.0) & ~uterus
        labels = np.zeros(shape, dtype=np.int16)
        labels[uterus] = 1
        labels[bladder] = 2
        pet = np.full(shape, 1000.0, dtype=np.float32)
        pet[uterus] = 2000.0
        pet[bladder] = 40000.0

        ijkToRas = vtk.vtkMatrix4x4()
        for a in range(3):
            ijkToRas.SetElement(a, a, spacing)
        ijkToRas.SetElement(0, 0, -spacing)        # RAS: i -> -R (LPS-like), as in DICOM
        ijkToRas.SetElement(1, 1, -spacing)
        ijkToRas.SetElement(2, 3, -400.0)          # S origin
        ctNode = slicer.util.addVolumeFromArray(ct, ijkToRas, "SyntheticCT")
        petNode = slicer.util.addVolumeFromArray(pet, ijkToRas, "SyntheticPET")
        labelNode = slicer.util.addVolumeFromArray(labels, ijkToRas, "labels",
                                                   "vtkMRMLLabelMapVolumeNode")
        segNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(labelNode, segNode)
        seg = segNode.GetSegmentation()
        ids = [seg.GetNthSegmentID(n) for n in range(seg.GetNumberOfSegments())]
        seg.GetSegment(ids[0]).SetName("uterus")
        seg.GetSegment(ids[1]).SetName("urinary_bladder")

        lg = logic_module.FetalDosimetryLogic()
        sFactors = mird.load_s_factors(lg.defaultSFactorsPath())
        petRes = lg.computePet(segNode, petNode, {ids[0]: "uterus", ids[1]: "urinary bladder"},
                               sFactors)
        voxelMl = spacing ** 3 / 1000.0
        expected = mird.target_dose(
            [mird.SourceStats("uterus", uterus.sum() * voxelMl, 2000.0),
             mird.SourceStats("urinary bladder", bladder.sum() * voxelMl, 40000.0)], sFactors)
        self.assertAlmostEqual(petRes.total_mgy / expected.total_mgy, 1.0, places=2)

        sliceS = -400.0 + 30 * spacing
        series = [logic_module.CtSeries("whole body", 4.0, 0.0, -400.0),
                  logic_module.CtSeries("thorax", 10.0, 0.0, -100.0)]
        ctRes = lg.computeCt(ctNode, segNode, ids[0], series)
        self.assertAlmostEqual(ctRes.central_s, sliceS, delta=spacing)
        self.assertAlmostEqual(ctRes.water_eq_central.dw_cm, 30.0, delta=0.5)
        self.assertTrue(ctRes.series[0].covers)
        self.assertFalse(ctRes.series[1].covers)
        self.assertAlmostEqual(ctRes.total_mgy,
                               4.0 * ssde.ssde_conversion_factor(ctRes.water_eq_central.dw_cm), 3)

        lg.writeTables(petRes, ctRes)
        out = os.path.join(slicer.app.temporaryPath, "FetalDosimetryTest.csv")
        lg.exportCsv(out, petRes, ctRes)
        self.assertTrue(os.path.getsize(out) > 0)
        self.delayDisplay(f"Synthetic phantom OK: PET {petRes.total_mgy:.3f} mGy, "
                          f"CT {ctRes.total_mgy:.3f} mGy")
