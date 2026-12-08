"""
FetalDosimetry - 3D Slicer module.

Fetal (uterine) absorbed dose for a pregnant patient undergoing PET/CT:
    D_fetus ~ D_uterus = D_PET (MIRD, OpenDose S values, self-dose mass correction)
                       + D_CT  (SSDE, AAPM 204/220, local CTDIvol from tube-current modulation)

This file holds the module description, the widget and the self-test.
All physics is in FetalDosimetryLib (mird.py, ssde.py, dicom_ma.py); logic.py talks to the scene.

Workflow shown in the panel:
  1. Images            PET (Bq/mL), CT (HU), segmentation
  2. Radiopharmaceutical  radionuclide -> half-life and bundled S table
  3. Target and sources   uterus segment (phantom mass and density shown), sources to include
  4. CT acquisitions      first row filled from the CT volume, more rows added by hand
  Compute -> results, CSV and PDF report
"""
import datetime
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
from FetalDosimetryLib import dicom_ma, figure, logic as logic_module, mird, ssde

NO_S = "(no S value)"
COL_NAME, COL_CTDI, COL_ZSTART, COL_ZEND, COL_MA = range(5)
SRC_SEGMENT, SRC_ENTRY, SRC_MASS = range(3)
WARN_STYLE = "color: #b35900;"


# ----------------------------------------------------------------------------
class FetalDosimetry(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Fetal Dosimetry"
        self.parent.categories = ["Nuclear Medicine"]
        self.parent.dependencies = ["SegmentStatistics"]
        self.parent.contributors = ["Harlley Hauradou"]
        self.parent.helpText = """
Estimates the absorbed dose to the fetus of a pregnant patient undergoing PET/CT,
using the uterus as a surrogate for the fetus.<br>
<b>PET:</b> MIRD formalism with OpenDose S values (ICRP 110 adult female) and self-dose mass
correction; activities from Segment Statistics on the PET (Bq/mL).<br>
<b>CT:</b> Size-Specific Dose Estimate (AAPM Reports 204 and 220) with the CTDIvol corrected
for tube-current modulation over the uterus slices.<br>
Follow steps 1 to 4, then <i>Compute fetal dose</i>. See the
<a href="https://github.com/HarlleyHauradou/SlicerFetalDosimetry">documentation</a>.
"""
        self.parent.acknowledgementText = """
Developed as part of the Diplomatura en Física Médica Clínica (Medicina Nuclear).
S values from OpenDose (Chauvin et al., J Nucl Med 2020). Half-lives from ICRP 107.
SSDE method from AAPM Reports 204 and 220.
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


def _section(layout, title, collapsed=False):
    box = ctk.ctkCollapsibleButton()
    box.text = title
    box.collapsed = collapsed
    layout.addWidget(box)
    return box


def _hint(text):
    label = qt.QLabel(text)
    label.wordWrap = True
    label.setStyleSheet("color: palette(mid);")
    return label


class FetalDosimetryWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.radionuclides = {}
        self.phantomMasses = {}
        self.sFactors = {}
        self.sPathInUse = None
        self.lastPet = None
        self.lastCt = None
        self._autoCtNode = None        # CT volume that filled the first acquisition row

    # ------------------------------------------------------------------ setup
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = logic_module.FetalDosimetryLogic()
        self.radionuclides = mird.load_radionuclides()
        self.phantomMasses = mird.load_phantom_masses()

        # ---------------- 1. images
        box = _section(self.layout, "1. Images")
        form = qt.QFormLayout(box)
        self.petSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                         "PET volume in activity concentration (Bq/mL, BQML units).")
        form.addRow("PET (Bq/mL):", self.petSelector)
        self.ctSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                        "CT volume in HU that covers the uterus. Used for the "
                                        "water-equivalent diameter and to fill the first CT "
                                        "acquisition (z range and per-slice mA from DICOM).")
        form.addRow("CT (HU):", self.ctSelector)
        self.segSelector = _nodeSelector(["vtkMRMLSegmentationNode"],
                                         "Segmentation with the uterus and the source organs.")
        form.addRow("Segmentation:", self.segSelector)

        # ---------------- 2. radiopharmaceutical
        box = _section(self.layout, "2. Radiopharmaceutical")
        form = qt.QFormLayout(box)
        self.nuclideCombo = qt.QComboBox()
        self.nuclideCombo.addItems(list(self.radionuclides))
        self.nuclideCombo.setCurrentText(
            qt.QSettings().value("FetalDosimetry/Radionuclide", "F-18"))
        form.addRow("Radionuclide:", self.nuclideCombo)
        self.halfLifeLabel = qt.QLabel()
        form.addRow("Physical half-life:", self.halfLifeLabel)
        self.sTableLabel = qt.QLabel()
        self.sTableLabel.wordWrap = True
        form.addRow("S values:", self.sTableLabel)

        # ---------------- 3. target and sources
        box = _section(self.layout, "3. Target and source organs")
        vl = qt.QVBoxLayout(box)
        form = qt.QFormLayout()
        vl.addLayout(form)
        self.targetCombo = qt.QComboBox()
        self.targetCombo.setToolTip("Segment used as fetal surrogate (target organ).")
        form.addRow("Target (uterus):", self.targetCombo)
        self.targetMassLabel = qt.QLabel()
        form.addRow("Phantom target mass:", self.targetMassLabel)
        self.densityLabel = qt.QLabel(f"{mird.SOFT_TISSUE_DENSITY_G_ML:.2f} g/mL (soft tissue)")
        form.addRow("Target density:", self.densityLabel)
        self.sourceTable = qt.QTableWidget(0, 3)
        self.sourceTable.setHorizontalHeaderLabels(
            ["Include segment", "S table entry", "Phantom mass (g)"])
        self.sourceTable.horizontalHeader().setSectionResizeMode(SRC_ENTRY, qt.QHeaderView.Stretch)
        self.sourceTable.verticalHeader().visible = False
        self.sourceTable.setMinimumHeight(170)
        vl.addWidget(self.sourceTable)
        vl.addWidget(_hint("Segments with an S value are included by default; uncheck to exclude. "
                           "Several segments may share an entry (e.g. both kidneys)."))

        # ---------------- 4. CT acquisitions
        box = _section(self.layout, "4. CT acquisitions (Dose Report)")
        vl = qt.QVBoxLayout(box)
        self.seriesTable = qt.QTableWidget(0, 5)
        self.seriesTable.setHorizontalHeaderLabels(
            ["Acquisition", "CTDIvol (mGy)", "z start (mm)", "z end (mm)", "mA from volume"])
        self.seriesTable.horizontalHeader().setSectionResizeMode(COL_MA, qt.QHeaderView.Stretch)
        self.seriesTable.verticalHeader().visible = False
        self.seriesTable.setMinimumHeight(110)
        vl.addWidget(self.seriesTable)
        row = qt.QHBoxLayout()
        self.addSeriesButton = qt.QPushButton("Add acquisition")
        self.removeSeriesButton = qt.QPushButton("Remove selected")
        row.addWidget(self.addSeriesButton)
        row.addWidget(self.removeSeriesButton)
        vl.addLayout(row)
        vl.addWidget(_hint("The first row comes from the CT volume. Add one row per other CT "
                           "acquisition in the Dose Report (not per reconstruction). z is the table "
                           "position: DICOM z = Slicer S (e.g. 'I100' = S -100 mm)."))

        # ---------------- advanced
        box = _section(self.layout, "Advanced", collapsed=True)
        form = qt.QFormLayout(box)
        self.customSPath = ctk.ctkPathLineEdit()
        self.customSPath.filters = ctk.ctkPathLineEdit.Files
        self.customSPath.nameFilters = ["CSV (*.csv)", "All files (*)"]
        self.customSPath.setToolTip("Leave empty to use the bundled table of the radionuclide. "
                                    "CSV columns: source, S_mGy_per_MBq_s.")
        form.addRow("Custom S table:", self.customSPath)
        self.correctSelf = qt.QCheckBox("Rescale self-dose S to the patient's target mass")
        self.correctSelf.checked = True
        form.addRow(self.correctSelf)
        self.phantomCombo = qt.QComboBox()
        self.phantomCombo.addItems(["32 cm (body)", "16 cm (head)"])
        form.addRow("CTDIvol reference phantom:", self.phantomCombo)

        # ---------------- compute and results
        self.computeButton = qt.QPushButton("Compute fetal dose")
        self.computeButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.layout.addWidget(self.computeButton)

        box = _section(self.layout, "Results")
        rl = qt.QVBoxLayout(box)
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
        self.ctView.setMinimumHeight(110)
        rl.addWidget(self.ctView)
        row = qt.QHBoxLayout()
        self.exportCsvButton = qt.QPushButton("Export CSV...")
        self.exportPdfButton = qt.QPushButton("Export PDF report...")
        for b in (self.exportCsvButton, self.exportPdfButton):
            b.enabled = False
            row.addWidget(b)
        rl.addLayout(row)
        lim = qt.QLabel("<b>Limitations</b><ul>" + "".join(
            f"<li>{x}</li>" for x in logic_module.LIMITATIONS) + "</ul>")
        lim.wordWrap = True
        rl.addWidget(lim)

        self.layout.addStretch(1)

        # ---------------- connections
        self.ctSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onCtChanged)
        self.segSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationChanged)
        self.nuclideCombo.connect("currentTextChanged(QString)", self.onRadionuclideChanged)
        self.customSPath.connect("currentPathChanged(QString)", lambda p: self.updateSTable())
        self.targetCombo.connect("currentIndexChanged(int)", lambda i: self.updateTargetInfo())
        self.seriesTable.connect("itemChanged(QTableWidgetItem*)", self._onSeriesItemChanged)
        self.addSeriesButton.connect("clicked()", lambda: self.addSeriesRow())
        self.removeSeriesButton.connect("clicked()", self.onRemoveSeries)
        self.computeButton.connect("clicked()", self.onCompute)
        self.exportCsvButton.connect("clicked()", self.onExportCsv)
        self.exportPdfButton.connect("clicked()", self.onExportPdf)

        self.onRadionuclideChanged(self.nuclideCombo.currentText)
        self.autoSelectVolumes()
        self.onSegmentationChanged(self.segSelector.currentNode())
        self.onCtChanged(self.ctSelector.currentNode())

    def cleanup(self):
        self.removeObservers()

    def enter(self):
        self.autoSelectVolumes()
        self.refreshSegments()
        self.fillFirstAcquisition()

    def autoSelectVolumes(self):
        """Pick the PET (PT, BQML) and CT volumes by DICOM modality when the current choice is
        empty or of the wrong modality. Volumes not loaded from DICOM are left alone."""
        for selector, modality, units in ((self.petSelector, "PT", "BQML"),
                                          (self.ctSelector, "CT", None)):
            node = selector.currentNode()
            current = self.logic.modality(node) if node else None
            okUnits = units is None or (node is not None and
                                        (self.logic.petUnits(node) or "").upper() == units)
            if node is not None and (current is None or (current == modality and okUnits)):
                continue
            found = self.logic.findVolume(modality, units)
            if found is not None:
                selector.setCurrentNode(found)

    # ------------------------------------------------------ radiopharmaceutical
    def onRadionuclideChanged(self, name):
        qt.QSettings().setValue("FetalDosimetry/Radionuclide", name)
        minutes = self.radionuclides.get(name)
        if minutes is None:
            self.halfLifeLabel.text = "-"
        elif minutes >= 1440:
            self.halfLifeLabel.text = f"{minutes / 1440:.4g} d  ({minutes:.6g} min, ICRP 107)"
        elif minutes >= 120:
            self.halfLifeLabel.text = f"{minutes / 60:.4g} h  ({minutes:.6g} min, ICRP 107)"
        else:
            self.halfLifeLabel.text = f"{minutes:.6g} min  (ICRP 107)"
        self.updateSTable()

    def halfLifeMin(self):
        return self.radionuclides[self.nuclideCombo.currentText]

    def updateSTable(self):
        custom = self.customSPath.currentPath
        nuclide = self.nuclideCombo.currentText
        if custom and os.path.isfile(custom):
            path, text = custom, f"custom table {os.path.basename(custom)}"
        else:
            path = mird.s_table_path(nuclide)
            text = (f"{nuclide}: OpenDose, ICRP 110 adult female, target uterus" if path else None)
        self.sFactors, self.sPathInUse = {}, None
        if path:
            try:
                self.sFactors, self.sPathInUse = mird.load_s_factors(path), path
            except Exception as e:
                text = f"could not read {os.path.basename(path)}: {e}"
        if not self.sFactors:
            self.sTableLabel.setStyleSheet(WARN_STYLE)
            self.sTableLabel.text = text or (f"No S table bundled for {nuclide}. "
                                             "Choose one under Advanced.")
        else:
            self.sTableLabel.setStyleSheet("")
            self.sTableLabel.text = f"{text} ({len(self.sFactors)} sources)"
        self.refreshSegments()

    # ---------------------------------------------------------- segmentation
    def onSegmentationChanged(self, node):
        """Watch the selected segmentation so added/renamed segments refresh the lists."""
        self.removeObservers(self.onSegmentsModified)
        if node is not None:
            seg = node.GetSegmentation()
            for event in (slicer.vtkSegmentation.SegmentAdded, slicer.vtkSegmentation.SegmentRemoved,
                          slicer.vtkSegmentation.SegmentModified):
                self.addObserver(seg, event, self.onSegmentsModified)
        self.refreshSegments()

    def onSegmentsModified(self, caller=None, event=None):
        self.refreshSegments()

    def _match(self, key):
        """S table entry for a segment name: exact, then 'kidney left' -> 'kidneys',
        'bladder' -> 'urinary bladder'."""
        if key in self.sFactors:
            return key
        stem = key.rstrip("s")
        if len(stem) < 4:
            return None
        for name in self.sFactors:
            base = name.rstrip("s")
            if stem and (stem in name or base in key or key.split(" ")[0].rstrip("s") == base):
                return name
        return None

    def refreshSegments(self):
        if not hasattr(self, "sourceTable"):
            return
        node = self.segSelector.currentNode()
        previous = {}                       # user's choices by segment ID: (checked, entry)
        for r in range(self.sourceTable.rowCount):
            item = self.sourceTable.item(r, SRC_SEGMENT)
            previous[item.data(qt.Qt.UserRole)] = (item.checkState() == qt.Qt.Checked,
                                                   self.sourceTable.cellWidget(r, SRC_ENTRY).currentText)
        previousTarget = self.targetCombo.currentData
        self.targetCombo.blockSignals(True)
        self.targetCombo.clear()
        self.sourceTable.setRowCount(0)
        if node is None:
            self.targetCombo.blockSignals(False)
            self.updateTargetInfo()
            return
        choices = sorted(self.sFactors) + [NO_S]
        for r, (segId, name) in enumerate(self.logic.segmentNames(node)):
            self.targetCombo.addItem(name, segId)
            if "uter" in name.lower() and previousTarget is None:
                self.targetCombo.setCurrentIndex(r)
            match = self._match(mird.normalize_name(name))
            checked, entry = match is not None, match or NO_S
            if segId in previous and previous[segId][1] != NO_S and previous[segId][1] in choices:
                checked, entry = previous[segId]       # keep what the user chose
            self.sourceTable.insertRow(r)
            item = qt.QTableWidgetItem(name)
            item.setData(qt.Qt.UserRole, segId)
            item.setFlags(qt.Qt.ItemIsEnabled | qt.Qt.ItemIsUserCheckable)
            item.setCheckState(qt.Qt.Checked if checked else qt.Qt.Unchecked)
            self.sourceTable.setItem(r, SRC_SEGMENT, item)
            combo = qt.QComboBox()
            combo.addItems(choices)
            combo.setCurrentText(entry)
            combo.connect("currentTextChanged(QString)",
                          lambda text, it=item, c=combo: self.onEntryChanged(it, c, text))
            self.sourceTable.setCellWidget(r, SRC_ENTRY, combo)
            massItem = qt.QTableWidgetItem(self._massText(entry))
            massItem.setFlags(qt.Qt.ItemIsEnabled)
            self.sourceTable.setItem(r, SRC_MASS, massItem)
        if previousTarget is not None:
            idx = self.targetCombo.findData(previousTarget)
            if idx >= 0:
                self.targetCombo.setCurrentIndex(idx)
        self.targetCombo.blockSignals(False)
        self.sourceTable.resizeColumnToContents(SRC_SEGMENT)
        self.updateTargetInfo()

    def _massText(self, entry):
        mass = self.phantomMasses.get(mird.normalize_name(entry))
        return f"{mass[0]:g}" if mass else "-"

    def onEntryChanged(self, item, combo, text):
        item.setCheckState(qt.Qt.Unchecked if text == NO_S else qt.Qt.Checked)
        for r in range(self.sourceTable.rowCount):
            if self.sourceTable.cellWidget(r, SRC_ENTRY) is combo:
                self.sourceTable.item(r, SRC_MASS).setText(self._massText(text))
        self.updateTargetInfo()

    def targetEntry(self):
        """S table entry of the target segment (its self-dose row)."""
        segId = self.targetCombo.currentData
        for r in range(self.sourceTable.rowCount):
            if self.sourceTable.item(r, SRC_SEGMENT).data(qt.Qt.UserRole) == segId:
                entry = self.sourceTable.cellWidget(r, SRC_ENTRY).currentText
                return None if entry == NO_S else entry
        return None

    def updateTargetInfo(self):
        entry = self.targetEntry()
        mass = self.phantomMasses.get(mird.normalize_name(entry)) if entry else None
        if mass:
            self.targetMassLabel.setStyleSheet("")
            self.targetMassLabel.text = f"{mass[0]:g} g  ({mass[1]})"
        else:
            self.targetMassLabel.setStyleSheet(WARN_STYLE)
            self.targetMassLabel.text = ("target segment has no S table entry" if not entry
                                         else f"'{entry}' not in the phantom mass table")

    def sourceMap(self):
        """{segment ID: S table entry} of the included segments (target always included)."""
        out = {}
        targetId = self.targetCombo.currentData
        for r in range(self.sourceTable.rowCount):
            item = self.sourceTable.item(r, SRC_SEGMENT)
            segId = item.data(qt.Qt.UserRole)
            entry = self.sourceTable.cellWidget(r, SRC_ENTRY).currentText
            if item.checkState() == qt.Qt.Checked or segId == targetId:
                out[segId] = item.text() if entry == NO_S else entry
        return out

    # ----------------------------------------------------------- CT series
    def onCtChanged(self, node):
        # deferred: the selector may pick a volume as soon as it is added, before it has image data
        qt.QTimer.singleShot(0, lambda: self.fillFirstAcquisition())

    def fillFirstAcquisition(self):
        """Fill the first acquisition row from the CT volume (replaced if it was auto-filled)."""
        node = self.ctSelector.currentNode()
        if node is None or node.GetImageData() is None:
            return
        t = self.seriesTable
        replace = (t.rowCount == 1 and self._autoCtNode is not None
                   and t.cellWidget(0, COL_MA).currentNode() is self._autoCtNode
                   and self._autoCtNode is not node)
        if not (t.rowCount == 0 or replace):
            return
        if replace:
            t.removeRow(0)
        try:
            s = self.logic.seriesFromVolume(node)
        except Exception:
            return
        self.addSeriesRow(s.name, s.ctdivol, s.z_start, s.z_end, node)
        self._autoCtNode = node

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
        self._flagCtdi(row)

    def _onSeriesItemChanged(self, item):
        if item.column() == COL_CTDI:
            self._flagCtdi(item.row())

    def _flagCtdi(self, row):
        """Highlight a CTDIvol still at zero: it must be typed from the Dose Report."""
        item = self.seriesTable.item(row, COL_CTDI)
        if item is None:
            return
        try:
            missing = float(item.text().replace(",", ".")) <= 0
        except ValueError:
            missing = True
        self.seriesTable.blockSignals(True)
        item.setBackground(qt.QBrush(qt.QColor("#ffe7a8")) if missing else qt.QBrush())
        item.setToolTip("Type the CTDIvol of this acquisition from the Dose Report." if missing else "")
        self.seriesTable.blockSignals(False)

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
            slicer.util.errorDisplay("Step 1: select the PET volume, the CT volume and the "
                                     "segmentation.")
            return
        problems = self.logic.checkInputs(pet, ct)
        if problems:
            slicer.util.errorDisplay("Step 1: " + " ".join(problems))
            return
        if not self.sFactors:
            slicer.util.errorDisplay("Step 2: no S table for this radionuclide. Choose one under "
                                     "Advanced.")
            return
        targetSegId = self.targetCombo.currentData
        targetEntry = self.targetEntry()
        if targetSegId is None or targetEntry is None:
            slicer.util.errorDisplay("Step 3: choose the target segment and its S table entry.")
            return
        phantomMass = self.phantomMasses.get(mird.normalize_name(targetEntry))
        if phantomMass is None and self.correctSelf.checked:
            slicer.util.errorDisplay(f"Step 3: no phantom mass for '{targetEntry}'.")
            return
        self.fillFirstAcquisition()
        try:
            series = self.ctSeries()
        except ValueError:
            slicer.util.errorDisplay("Step 4: CTDIvol and z must be numbers.")
            return
        if not series:
            slicer.util.warningDisplay("Step 4: no CT acquisition entered, only the PET "
                                       "component will contribute.")
        with slicer.util.tryWithErrorDisplay("Fetal dose computation failed.", waitCursor=True):
            self.lastPet = self.logic.computePet(
                seg, pet, self.sourceMap(), self.sFactors, targetEntry, self.halfLifeMin(),
                phantomMass[0] if phantomMass else 1.0, mird.SOFT_TISSUE_DENSITY_G_ML,
                self.correctSelf.checked)
            phantomCm = 32 if self.phantomCombo.currentIndex == 0 else 16
            self.lastCt = self.logic.computeCt(ct, seg, targetSegId, series, phantomCm, pet)
            zero = [s.name for s in self.lastCt.series if s.covers and s.local.ctdivol_series <= 0]
            petTable, ctTable = self.logic.writeTables(self.lastPet, self.lastCt)
            self.petView.setMRMLTableNode(petTable)
            self.ctView.setMRMLTableNode(ctTable)
            self.showSummary(zero)
            self.exportCsvButton.enabled = self.exportPdfButton.enabled = True

    def showSummary(self, zeroCtdi=()):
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
        warn = list(c.warnings)
        if p.missing_s:
            warn.append("Sources without S value, not included: " + ", ".join(p.missing_s))
        if zeroCtdi:
            warn.append("CTDIvol is zero for: " + ", ".join(zeroCtdi) + " (type it in step 4)")
        for w in warn:
            text += f"<br><span style='{WARN_STYLE}'>{w}</span>"
        if total >= 100:
            text += "<br><span style='color:#b00'>Above ~100 mGy deterministic threshold.</span>"
        self.summaryLabel.text = text

    def reportMeta(self):
        nuclide = self.nuclideCombo.currentText
        mass = self.phantomMasses.get(mird.normalize_name(self.targetEntry() or ""))
        sources = sorted({e for e in self.sourceMap().values()})
        return {
            "Date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "PET": self.logic.volumeLabel(self.petSelector.currentNode()),
            "CT": self.logic.volumeLabel(self.ctSelector.currentNode()),
            "Radionuclide": f"{nuclide}, T½ = {self.halfLifeMin():.6g} min (ICRP 107)",
            "S values": ("OpenDose, ICRP 110 adult female" if self.sPathInUse and
                         os.path.dirname(self.sPathInUse).endswith("s_factors")
                         else os.path.basename(self.sPathInUse or "–")),
            "Source organs": ", ".join(sources),
            "Phantom uterus mass": (f"{mass[0]:g} g" if mass else "–") +
                                   (" (self-dose corrected)" if self.correctSelf.checked else ""),
            "CTDI phantom": self.phantomCombo.currentText,
        }

    def onExportCsv(self):
        path = qt.QFileDialog.getSaveFileName(self.parent, "Export fetal dose results",
                                              "fetal_dose_report.csv", "CSV (*.csv)")
        if path:
            self.logic.exportCsv(path, self.lastPet, self.lastCt)

    def onExportPdf(self):
        path = qt.QFileDialog.getSaveFileName(self.parent, "Export fetal dose report",
                                              "fetal_dose_report.pdf", "PDF (*.pdf)")
        if path:
            if not path.lower().endswith(".pdf"):
                path += ".pdf"
            with slicer.util.tryWithErrorDisplay("PDF export failed.", waitCursor=True):
                self.logic.exportPdf(path, self.lastPet, self.lastCt, self.reportMeta())
                qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(path))

    # ------------------------------------------------------------ reload
    def onReload(self):
        """Also reload the FetalDosimetryLib package (Developer mode 'Reload')."""
        for mod in (mird, ssde, dicom_ma, figure, logic_module, FetalDosimetryLib):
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
        lam = mird.decay_constant(mird.load_radionuclides()["F-18"])
        cum = mird.cumulated_activity_mbq_s(mird.organ_activity_mbq(3000.0, 500.0), lam)
        self.assertAlmostEqual(cum * lam, 1.5, places=6)            # 3000 Bq/mL x 500 mL
        self.assertAlmostEqual(ssde.ssde_conversion_factor(30.0),
                               3.704369 * np.exp(-0.03671937 * 30.0), places=6)
        self.delayDisplay("OK")

    def test_SyntheticPhantom(self):
        """Water cylinder CT, uniform PET, uterus, bladder and gallbladder spheres."""
        self.delayDisplay("Building synthetic phantom")
        shape = (60, 100, 100)                     # k, j, i
        spacing = 5.0
        k, j, i = np.ogrid[:shape[0], :shape[1], :shape[2]]
        cx, cy = (shape[2] - 1) / 2.0, 42.0        # body above the centre, table below
        ell = ((i - cx) * spacing / 170.0) ** 2 + ((j - cy) * spacing / 120.0) ** 2
        body2d = ell <= 1.0
        ct = np.full(shape, -1000.0, dtype=np.float32)
        ct[np.broadcast_to(body2d, shape)] = 40.0                      # soft tissue
        ct[np.broadcast_to(body2d & (ell > 0.8), shape)] = -100.0      # subcutaneous fat
        ct[:, 70:73, 10:90] = 300.0                                    # table (removed for Dw)
        cy0 = cy

        def sphere(kc, radius_mm, ic=cx, jc=cy0):
            return ((k - kc) * spacing) ** 2 + ((j - jc) * spacing) ** 2 + \
                   ((i - ic) * spacing) ** 2 <= radius_mm ** 2

        uterus = sphere(30, 45.0, jc=cy0 - 4)
        bladder = sphere(18, 22.0, jc=cy0 + 6) & ~uterus
        gallbladder = sphere(50, 15.0, cx - 15)
        labels = np.zeros(shape, dtype=np.int16)
        labels[uterus] = 1
        labels[bladder] = 2
        labels[gallbladder] = 3
        pet = np.zeros(shape, dtype=np.float32)
        pet[np.broadcast_to(body2d, shape)] = 1500.0
        pet[uterus] = 2600.0
        pet[bladder] = 40000.0

        ijkToRas = vtk.vtkMatrix4x4()
        ijkToRas.SetElement(0, 0, -spacing)        # i -> -R, j -> -A (LPS-like, as DICOM)
        ijkToRas.SetElement(1, 1, -spacing)
        ijkToRas.SetElement(2, 2, spacing)
        ijkToRas.SetElement(2, 3, -400.0)          # S origin
        ctNode = slicer.util.addVolumeFromArray(ct, ijkToRas, "SyntheticCT")
        petNode = slicer.util.addVolumeFromArray(pet, ijkToRas, "SyntheticPET")
        labelNode = slicer.util.addVolumeFromArray(labels, ijkToRas, "labels",
                                                   "vtkMRMLLabelMapVolumeNode")
        segNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(labelNode, segNode)
        slicer.mrmlScene.RemoveNode(labelNode)
        seg = segNode.GetSegmentation()
        ids = [seg.GetNthSegmentID(n) for n in range(seg.GetNumberOfSegments())]
        for segId, name in zip(ids, ("uterus", "urinary_bladder", "gallbladder")):
            seg.GetSegment(segId).SetName(name)

        lg = logic_module.FetalDosimetryLogic()
        sFactors = mird.load_s_factors(lg.defaultSFactorsPath())
        petRes = lg.computePet(segNode, petNode, {ids[0]: "uterus", ids[1]: "urinary bladder"},
                               sFactors)
        voxelMl = spacing ** 3 / 1000.0
        expected = mird.target_dose(
            [mird.SourceStats("uterus", uterus.sum() * voxelMl, 2600.0),
             mird.SourceStats("urinary bladder", bladder.sum() * voxelMl, 40000.0)], sFactors)
        self.assertAlmostEqual(petRes.total_mgy / expected.total_mgy, 1.0, places=2)

        sliceS = -400.0 + 30 * spacing
        series = [logic_module.CtSeries("whole body", 4.0, 0.0, -400.0),
                  logic_module.CtSeries("thorax", 10.0, 0.0, -100.0)]
        ctRes = lg.computeCt(ctNode, segNode, ids[0], series, petVolumeNode=petNode)
        self.assertAlmostEqual(ctRes.central_s, sliceS, delta=spacing)
        expectedDw = ssde.water_equivalent_diameter(ct[30], (spacing, spacing)).dw_cm
        self.assertAlmostEqual(ctRes.water_eq_central.dw_cm, expectedDw, places=3)
        self.assertTrue(20 < expectedDw < 35)              # table excluded
        self.assertEqual(ctRes.warnings, [])
        rgb = ctRes.central_rgb
        self.assertEqual(rgb.shape[0], rgb.shape[1])       # square, cropped to the body
        self.assertTrue(rgb.shape[0] < 2 * shape[1])
        self.assertTrue(ctRes.series[0].covers)
        self.assertFalse(ctRes.series[1].covers)
        self.assertAlmostEqual(ctRes.total_mgy,
                               4.0 * ssde.ssde_conversion_factor(ctRes.water_eq_central.dw_cm), 3)

        lg.writeTables(petRes, ctRes)
        out = os.path.join(slicer.app.temporaryPath, "FetalDosimetryTest")
        lg.exportCsv(out + ".csv", petRes, ctRes)
        lg.exportPdf(out + ".pdf", petRes, ctRes, {"Date": "test"})
        self.assertTrue(os.path.getsize(out + ".csv") > 0)
        self.assertTrue(os.path.getsize(out + ".pdf") > 0)
        self.delayDisplay(f"Synthetic phantom OK: PET {petRes.total_mgy:.3f} mGy, "
                          f"CT {ctRes.total_mgy:.3f} mGy")
