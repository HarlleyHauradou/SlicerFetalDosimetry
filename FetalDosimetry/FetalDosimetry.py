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
import json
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

DEFAULT_UPTAKE_MIN = 60.0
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
        # the synthetic test phantom appears in the Sample Data module
        slicer.app.connect("startupCompleted()", registerSampleData)


# ----------------------------------------------------------------------------
SAMPLE_DATA_URL = ("https://raw.githubusercontent.com/HarlleyHauradou/SlicerFetalDosimetry/main/"
                   "FetalDosimetry/Resources/TestData/")
SAMPLE_DATA_FILES = (
    # file name, node name, load type, SHA256
    ("FetalPhantom_PET.nrrd", "FetalPhantom PET (Bq/mL)", "VolumeFile", "c0ede36a9acd3a6700b9938aebf865763e8fd7933f261fbd4f9ad228ed733ad1"),
    ("FetalPhantom_CT.nrrd", "FetalPhantom CT (HU)", "VolumeFile", "85775fd08543f3ed9ba018d3d3fc64036905a4bda1eff5c0c7c46a7442f994e5"),
    ("FetalPhantom.seg.nrrd", "FetalPhantom segmentation", "SegmentationFile", "7603113d5d1749706f6fb4ce1500b11c64dda17887b7ca1a7a54bcb35708afd8"),
)


def registerSampleData():
    """Synthetic PET (Bq/mL), CT (HU) and segmentation (uterus, urinary bladder, gallbladder)
    in Sample Data, category 'Fetal Dosimetry'. Files are downloaded from the repository and
    checked against their SHA256."""
    import SampleData
    iconsPath = os.path.join(os.path.dirname(__file__), "Resources", "Icons")
    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        category="Fetal Dosimetry",
        sampleName="FetalPhantom",
        thumbnailFileName=os.path.join(iconsPath, "FetalPhantom.png"),
        uris=[SAMPLE_DATA_URL + f[0] for f in SAMPLE_DATA_FILES],
        fileNames=[f[0] for f in SAMPLE_DATA_FILES],
        nodeNames=[f[1] for f in SAMPLE_DATA_FILES],
        loadFileType=[f[2] for f in SAMPLE_DATA_FILES],
        checksums=["SHA256:" + f[3] for f in SAMPLE_DATA_FILES],
    )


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


def _num(text):
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return 0.0


def _section(layout, title, collapsed=False):
    box = ctk.ctkCollapsibleButton()
    box.text = title
    box.collapsed = collapsed
    layout.addWidget(box)
    return box


def _hint(text):
    label = qt.QLabel(text)
    label.wordWrap = True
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
        self.petTiming = None
        self.manualSources = {}        # segment ID -> S entry, added with 'Add segment'
        self._autoCtNode = None        # CT volume that filled the first acquisition row
        self._parameterNode = None
        self._updatingGUI = False      # True while the GUI is filled from the parameter node
        self._savedSources = {}        # source choices restored from the parameter node
        self._savedTarget = None
        self._sceneBusy = False        # between Start/End of a scene close or import

    # ------------------------------------------------------------------ setup
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = logic_module.FetalDosimetryLogic()
        self.radionuclides = mird.load_radionuclides()
        self.phantomMasses = mird.load_phantom_masses()

        # ---------------- 1. images
        box = _section(self.layout, "1. Images")
        form = qt.QFormLayout(box)
        # dose components: one horizontal row of radio buttons
        componentsRow = qt.QHBoxLayout()
        self.componentsGroup = qt.QButtonGroup(box)
        self.componentButtons = {}
        for text, key, tip in (
                ("PET + CT", "both", "Internal dose from the PET (MIRD) plus external dose from the CT "
                                     "(SSDE)."),
                ("PET only", "pet", "Internal dose from the PET only (MIRD). Partial estimate."),
                ("CT only", "ct", "External dose from the CT only (SSDE), e.g. a CT without PET. "
                                  "Partial estimate.")):
            button = qt.QRadioButton(text)
            button.setToolTip(tip)
            self.componentsGroup.addButton(button)
            self.componentButtons[key] = button
            componentsRow.addWidget(button)
        componentsRow.addStretch(1)
        self.componentButtons["both"].checked = True
        form.addRow("Dose components:", componentsRow)
        self.petSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                         "PET volume in activity concentration (Bq/mL, BQML units).")
        self.petLabel = qt.QLabel("PET (Bq/mL):")
        form.addRow(self.petLabel, self.petSelector)
        self.ctSelector = _nodeSelector(["vtkMRMLScalarVolumeNode"],
                                        "CT volume in HU that covers the uterus. Used for the "
                                        "water-equivalent diameter and to fill the first CT "
                                        "acquisition (z range and per-slice mA from DICOM).")
        self.ctLabel = qt.QLabel("CT (HU):")
        form.addRow(self.ctLabel, self.ctSelector)
        self.segSelector = _nodeSelector(["vtkMRMLSegmentationNode"],
                                         "Segmentation with the uterus and the source organs.")
        form.addRow("Segmentation:", self.segSelector)

        # ---------------- 2. radiopharmaceutical
        box = _section(self.layout, "2. Radiopharmaceutical")
        self.step2Box = box
        form = qt.QFormLayout(box)
        self.nuclideCombo = qt.QComboBox()
        self.nuclideCombo.addItems(list(self.radionuclides))
        self.nuclideCombo.setCurrentText("F-18")
        form.addRow("Radionuclide:", self.nuclideCombo)
        self.halfLifeLabel = qt.QLabel()
        form.addRow("Physical half-life:", self.halfLifeLabel)
        self.sTableLabel = qt.QLabel()
        self.sTableLabel.wordWrap = True
        form.addRow("S values:", self.sTableLabel)
        uptakeRow = qt.QHBoxLayout()
        self.uptakeCheck = qt.QCheckBox("Back-correct to injection")
        self.uptakeCheck.checked = True
        self.uptakeCheck.setToolTip(
            "PET values refer to the scan start. With instantaneous uptake at injection, the "
            "activity at injection is A0 = A·exp(λΔt) and Ã = A0/λ. Unchecked: Ã = A/λ.")
        self.uptakeSpin = qt.QDoubleSpinBox()
        self.uptakeSpin.setRange(0.0, 100000.0)
        self.uptakeSpin.setDecimals(1)
        self.uptakeSpin.setSuffix(" min")
        self.uptakeSpin.value = DEFAULT_UPTAKE_MIN
        uptakeRow.addWidget(self.uptakeSpin)
        uptakeRow.addWidget(self.uptakeCheck)
        form.addRow("Uptake time Δt:", uptakeRow)
        self.uptakeLabel = qt.QLabel()
        self.uptakeLabel.wordWrap = True
        form.addRow("", self.uptakeLabel)

        # ---------------- 3. target and sources
        box = _section(self.layout, "3. Target and source organs")
        self.step3Box = box
        vl = qt.QVBoxLayout(box)
        form = qt.QFormLayout()
        vl.addLayout(form)
        self.targetCombo = qt.QComboBox()
        self.targetCombo.setToolTip("Segment used as fetal surrogate (target organ).")
        form.addRow("Target (uterus):", self.targetCombo)
        self.petTargetWidget = qt.QWidget()         # PET-only part of step 3
        vl.addWidget(self.petTargetWidget)
        pvl = qt.QVBoxLayout(self.petTargetWidget)
        pvl.setContentsMargins(0, 0, 0, 0)
        form = qt.QFormLayout()
        pvl.addLayout(form)
        self.targetMassLabel = qt.QLabel()
        form.addRow("Phantom target mass:", self.targetMassLabel)
        self.densityLabel = qt.QLabel(f"{mird.SOFT_TISSUE_DENSITY_G_ML:.2f} g/mL (soft tissue)")
        form.addRow("Target density:", self.densityLabel)
        vl = pvl
        self.sourceTable = qt.QTableWidget(0, 3)
        self.sourceTable.setHorizontalHeaderLabels(
            ["Include segment", "S table entry", "Phantom mass (g)"])
        self.sourceTable.horizontalHeader().setSectionResizeMode(SRC_ENTRY, qt.QHeaderView.Stretch)
        self.sourceTable.verticalHeader().visible = False
        self.sourceTable.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        vl.addWidget(self.sourceTable)
        addRow = qt.QHBoxLayout()
        addRow.addWidget(qt.QLabel("Add segment:"))
        self.otherSegCombo = qt.QComboBox()
        self.otherSegCombo.setToolTip("Segments whose name is not in the S table.")
        addRow.addWidget(self.otherSegCombo, 1)
        addRow.addWidget(qt.QLabel("as"))
        self.addEntryCombo = qt.QComboBox()
        addRow.addWidget(self.addEntryCombo, 1)
        self.addSourceButton = qt.QPushButton("Add")
        addRow.addWidget(self.addSourceButton)
        vl.addLayout(addRow)
        vl.addWidget(_hint("Segments named like an S table entry are listed and included; uncheck "
                           "to exclude. Segments with other names (e.g. gallbladder) are left out "
                           "unless added above. Several segments may share an entry (both kidneys)."))

        # ---------------- 4. CT acquisitions
        box = _section(self.layout, "4. CT acquisitions (Dose Report)")
        self.step4Box = box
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
        self.loadPhantomButton = qt.QPushButton("Load test phantom")
        self.loadPhantomButton.setToolTip("Synthetic PET/CT/segmentation from Resources/TestData, "
                                          "to try the module without patient data.")
        form.addRow(self.loadPhantomButton)

        # ---------------- compute and results
        self.computeButton = qt.QPushButton("Compute fetal dose")
        self.computeButton.toolTip = "Compute the PET (MIRD) and CT (SSDE) components."
        self.layout.addWidget(self.computeButton)

        box = _section(self.layout, "Results", collapsed=True)
        self.resultsBox = box
        rl = qt.QVBoxLayout(box)
        rl.setSpacing(6)

        # totals: one column per number (standard labels, no custom colours)
        cards = qt.QGridLayout()
        self.totalCard, self.petCard, self.ctCard, self.shareCard = (
            self._card(cards, col, title, main) for col, (title, main) in
            enumerate((("Fetal dose", True), ("PET (MIRD)", False), ("CT (SSDE)", False),
                       ("CT share", False))))
        rl.addLayout(cards)
        self.warnLabel = qt.QLabel()
        self.warnLabel.wordWrap = True
        self.warnLabel.setStyleSheet(WARN_STYLE)
        self.warnLabel.visible = False
        rl.addWidget(self.warnLabel)

        # details: label / value grid
        self.detailForm = qt.QFormLayout()
        self.detailForm.setLabelAlignment(qt.Qt.AlignRight)
        self.detailForm.setHorizontalSpacing(10)
        self.detailForm.setVerticalSpacing(2)
        self.details = {}
        for key in ("Target", "Uptake time", "Uterus extent (S)", "Central slice",
                    "Body area / mean HU", "Aw / Dw", "f (CTDI phantom)"):
            value = qt.QLabel("–")
            value.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
            self.details[key] = value
            self.detailForm.addRow(key + ":", value)
        rl.addLayout(self.detailForm)

        self.petResultTitle = self._subtitle("Internal dose from PET (MIRD) · S in mGy/(MBq·s)")
        rl.addWidget(self.petResultTitle)
        self.petResultTable = self._resultTable(
            ["Source", "V (mL)", "A₀ (MBq)", "Ã (MBq·s)", "S", "D (mGy)"])
        rl.addWidget(self.petResultTable)
        self.ctResultTitle = self._subtitle("External dose from CT (SSDE) · CTDI in mGy")
        rl.addWidget(self.ctResultTitle)
        self.ctResultTable = self._resultTable(
            ["Acquisition", "Covers", "CTDIvol", "mA ut./ser.", "CTDI local", "SSDE (mGy)"])
        rl.addWidget(self.ctResultTable)
        rl.addWidget(_hint("Full tables (all columns) are in the scene as table nodes and in the "
                           "CSV and PDF exports."))

        row = qt.QHBoxLayout()
        self.exportCsvButton = qt.QPushButton("Export CSV...")
        self.exportPdfButton = qt.QPushButton("Export PDF report...")
        for b in (self.exportCsvButton, self.exportPdfButton):
            b.enabled = False
            row.addWidget(b)
        rl.addLayout(row)

        limBox = ctk.ctkCollapsibleGroupBox()
        limBox.title = "Limitations"
        limBox.collapsed = True
        ll = qt.QVBoxLayout(limBox)
        for item in logic_module.LIMITATIONS:
            label = qt.QLabel("• " + item)
            label.wordWrap = True
            ll.addWidget(label)
        rl.addWidget(limBox)

        self.layout.addStretch(1)

        # ---------------- connections
        self.ctSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onCtChanged)
        self.segSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationChanged)
        self.nuclideCombo.connect("currentTextChanged(QString)", self.onRadionuclideChanged)
        self.customSPath.connect("currentPathChanged(QString)", lambda p: self.updateSTable())
        self.targetCombo.connect("currentIndexChanged(int)", lambda i: self.updateTargetInfo())
        self.seriesTable.connect("itemChanged(QTableWidgetItem*)", self._onSeriesItemChanged)
        self.addSeriesButton.connect("clicked()", lambda: self.addSeriesRow())
        self.addSourceButton.connect("clicked()", self.onAddSource)
        self.petSelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda n: self.updateUptake())
        self.uptakeCheck.connect("toggled(bool)", lambda b: self.updateUptakeLabel())
        self.uptakeSpin.connect("valueChanged(double)", lambda v: self.updateUptakeLabel())
        self.loadPhantomButton.connect("clicked()", self.onLoadTestPhantom)
        self.removeSeriesButton.connect("clicked()", self.onRemoveSeries)
        self.computeButton.connect("clicked()", self.onCompute)
        self.exportCsvButton.connect("clicked()", self.onExportCsv)
        self.exportPdfButton.connect("clicked()", self.onExportPdf)

        for button in self.componentButtons.values():
            button.connect("toggled(bool)", lambda on: on and self.onComponentsChanged())
        save = lambda *args: self.updateParameterNodeFromGUI()
        for button in self.componentButtons.values():
            button.connect("toggled(bool)", lambda on: on and self.updateParameterNodeFromGUI())
        for selector in (self.petSelector, self.ctSelector, self.segSelector):
            selector.connect("currentNodeChanged(vtkMRMLNode*)", save)
        self.nuclideCombo.connect("currentTextChanged(QString)", save)
        self.uptakeSpin.connect("valueChanged(double)", save)
        self.uptakeCheck.connect("toggled(bool)", save)
        self.customSPath.connect("currentPathChanged(QString)", save)
        self.correctSelf.connect("toggled(bool)", save)
        self.phantomCombo.connect("currentIndexChanged(int)", save)
        self.targetCombo.connect("currentIndexChanged(int)", save)
        self.sourceTable.connect("itemChanged(QTableWidgetItem*)", save)
        self.seriesTable.connect("itemChanged(QTableWidgetItem*)", save)

        # scene close / load: follow the parameter node of the current scene
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartImportEvent, self.onSceneStartImport)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeAddedEvent, self.onNodeAdded)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndImportEvent, self.onSceneEndImport)

        self.onRadionuclideChanged(self.nuclideCombo.currentText)
        self.onComponentsChanged()
        self.initializeParameterNode()
        self.autoSelectVolumes()
        self.onSegmentationChanged(self.segSelector.currentNode())
        self.onCtChanged(self.ctSelector.currentNode())

    def cleanup(self):
        self.removeObservers()

    def enter(self):
        self.initializeParameterNode()
        self.autoSelectVolumes()
        self.refreshSegments()
        self.fillFirstAcquisition()

    # ---------------------------------------------------------- dose components
    def components(self):
        return next((key for key, b in self.componentButtons.items() if b.checked), "both")

    def setComponents(self, key):
        self.componentButtons.get(key, self.componentButtons["both"]).checked = True

    def usesPet(self):
        return self.components() in ("both", "pet")

    def usesCt(self):
        return self.components() in ("both", "ct")

    def onComponentsChanged(self):
        """Show only the inputs the chosen components need."""
        pet, ct = self.usesPet(), self.usesCt()
        for widget in (self.petLabel, self.petSelector, self.step2Box, self.petTargetWidget):
            widget.visible = pet
        for widget in (self.ctLabel, self.ctSelector, self.step4Box):
            widget.visible = ct
        self.correctSelf.enabled = pet
        self.phantomCombo.enabled = ct

    # ---------------------------------------------------------- parameter node
    def onSceneStartClose(self, caller, event):
        self._sceneBusy = True
        self._parameterNode = None

    def onSceneEndClose(self, caller, event):
        self._sceneBusy = False
        if self.parent.isEntered:
            self.initializeParameterNode()

    _ROLES = ("PET", "CT", "Segmentation", "CTSeriesVolume")

    def onSceneStartImport(self, caller, event):
        """A scene file is being loaded. Slicer copies its values into this module's (singleton)
        parameter node only if the node is empty, so keep a copy of the current values and empty
        the node; onSceneEndImport puts the copy back if the file brought none."""
        self._sceneBusy = True
        node = self.logic.getParameterNode()
        self._stash = ({k: node.GetParameter(k) for k in node.GetParameterNames()},
                       {r: [node.GetNthNodeReferenceID(r, n)
                            for n in range(node.GetNumberOfNodeReferences(r))] for r in self._ROLES})
        for name in list(node.GetParameterNames()):
            node.UnsetParameter(name)
        for role in self._ROLES:
            node.RemoveNodeReferenceIDs(role)

    def onSceneEndImport(self, caller, event):
        self._sceneBusy = False
        node = self.logic.getParameterNode()
        stash, self._stash = getattr(self, "_stash", None), None
        if stash is not None and not list(node.GetParameterNames()):
            params, refs = stash                        # the file had no Fetal Dosimetry state
            for k, v in params.items():
                node.SetParameter(k, v)
            for role, ids in refs.items():
                for n, nodeId in enumerate(ids):
                    if nodeId and slicer.mrmlScene.GetNodeByID(nodeId):
                        node.SetNthNodeReferenceID(role, n, nodeId)
        self.initializeParameterNode()

    def initializeParameterNode(self):
        # Defaults are applied when reading, never written here: Slicer restores a saved scene's
        # values into this (singleton) node only while the node is still empty.
        self._parameterNode = self.logic.getParameterNode()
        self.updateGUIFromParameterNode()

    def updateGUIFromParameterNode(self):
        """Fill the panel from the parameter node (scene load, module enter)."""
        p = self._parameterNode
        if p is None:
            return
        self._updatingGUI = True
        try:
            for selector, role in ((self.petSelector, "PET"), (self.ctSelector, "CT"),
                                   (self.segSelector, "Segmentation")):
                node = p.GetNodeReference(role)
                if node is not None:
                    selector.setCurrentNode(node)
            self.setComponents(p.GetParameter("Components") or "both")
            self.onComponentsChanged()
            self.nuclideCombo.setCurrentText(p.GetParameter("Radionuclide") or "F-18")
            self.customSPath.currentPath = p.GetParameter("CustomSTable")
            self.uptakeCheck.checked = p.GetParameter("UptakeCorrection") != "false"
            self.correctSelf.checked = p.GetParameter("SelfDoseCorrection") != "false"
            self.phantomCombo.currentIndex = 1 if p.GetParameter("CTDIPhantom") == "16" else 0
            self.manualSources = json.loads(p.GetParameter("ManualSources") or "{}")
            self._savedSources = {k: tuple(v) for k, v in
                                  json.loads(p.GetParameter("Sources") or "{}").items()}
            self._savedTarget = p.GetParameter("TargetSegmentID") or None
            self.sourceTable.setRowCount(0)       # rebuilt from the saved choices
            self.targetCombo.clear()
            self.refreshSegments()
            uptake = p.GetParameter("UptakeMin")
            self.uptakeSpin.value = float(uptake) if uptake else DEFAULT_UPTAKE_MIN
            rows = json.loads(p.GetParameter("CTSeries") or "[]")
            self.seriesTable.setRowCount(0)
            for n, (name, ctdi, z0, z1) in enumerate(rows):
                self.addSeriesRow(name, _num(ctdi), _num(z0), _num(z1),
                                  p.GetNthNodeReference("CTSeriesVolume", n))
            self._autoCtNode = None
            self.updateUptakeLabel()
        finally:
            self._updatingGUI = False

    def updateParameterNodeFromGUI(self):
        """Store the panel's choices in the parameter node (saved with the scene)."""
        p = self._parameterNode
        if p is None or self._updatingGUI:
            return
        scene = slicer.mrmlScene
        if (self._sceneBusy or scene.IsImporting() or scene.IsClosing()
                or scene.IsBatchProcessing()):
            return      # nodes being added, read or removed: the GUI does not reflect the scene yet
        wasModifying = p.StartModify()
        try:
            for selector, role in ((self.petSelector, "PET"), (self.ctSelector, "CT"),
                                   (self.segSelector, "Segmentation")):
                node = selector.currentNode()
                p.SetNodeReferenceID(role, node.GetID() if node else None)
            p.SetParameter("Components", self.components())
            p.SetParameter("Radionuclide", self.nuclideCombo.currentText)
            p.SetParameter("UptakeMin", f"{self.uptakeSpin.value:g}")
            p.SetParameter("UptakeCorrection", "true" if self.uptakeCheck.checked else "false")
            p.SetParameter("CustomSTable", self.customSPath.currentPath or "")
            p.SetParameter("SelfDoseCorrection", "true" if self.correctSelf.checked else "false")
            p.SetParameter("CTDIPhantom", "16" if self.phantomCombo.currentIndex == 1 else "32")
            p.SetParameter("TargetSegmentID", self.targetCombo.currentData or "")
            sources = {}
            for r in range(self.sourceTable.rowCount):
                item = self.sourceTable.item(r, SRC_SEGMENT)
                combo = self.sourceTable.cellWidget(r, SRC_ENTRY)
                if item is not None and combo is not None:
                    sources[item.data(qt.Qt.UserRole)] = [item.checkState() == qt.Qt.Checked,
                                                          combo.currentText]
            p.SetParameter("Sources", json.dumps(sources))
            p.SetParameter("ManualSources", json.dumps(self.manualSources))
            rows, t = [], self.seriesTable
            p.RemoveNodeReferenceIDs("CTSeriesVolume")
            for r in range(t.rowCount):
                cells = [t.item(r, c).text() if t.item(r, c) else ""
                         for c in (COL_NAME, COL_CTDI, COL_ZSTART, COL_ZEND)]
                rows.append(cells)
                sel = t.cellWidget(r, COL_MA)
                node = sel.currentNode() if sel else None
                p.SetNthNodeReferenceID("CTSeriesVolume", r, node.GetID() if node else None)
            p.SetParameter("CTSeries", json.dumps(rows))
        finally:
            p.EndModify(wasModifying)

    def autoSelectVolumes(self):
        """Put a PET in the PET field and a CT in the CT field. A field is changed only when it is
        empty, holds a volume of the other kind (DICOM modality, or values for NRRD/NIfTI), or
        when both fields hold the same volume; a correct manual choice is never overridden."""
        if self._sceneBusy or not hasattr(self, "petSelector"):
            return
        try:
            for selector, kind, units, other in ((self.petSelector, "PT", "BQML", self.ctSelector),
                                                 (self.ctSelector, "CT", None, self.petSelector)):
                node = selector.currentNode()
                same = node is not None and node is other.currentNode()
                current = self.logic.volumeKind(node)
                okUnits = (units is None or node is None or not self.logic.modality(node)
                           or (self.logic.petUnits(node) or "").upper() == units)
                if node is not None and not same and current in (kind, None) and okUnits:
                    continue
                found = self.logic.findVolume(kind, units)
                if found is not None and found is not node:
                    selector.setCurrentNode(found)
        except ValueError:
            pass                    # panel already destroyed (application closing)

    def onNodeAdded(self, caller, event):
        # deferred: a volume is added before its image data is read
        qt.QTimer.singleShot(0, self.autoSelectVolumes)

    # ------------------------------------------------------ radiopharmaceutical
    def onRadionuclideChanged(self, name):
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
        """Source table = segments with an S table entry (by name, or added by the user).
        Segments without one (gallbladder, helper segments...) go to the 'Add segment' list."""
        if not hasattr(self, "sourceTable"):
            return
        node = self.segSelector.currentNode()
        previous = {}                       # user's choices by segment ID: (checked, entry)
        for r in range(self.sourceTable.rowCount):
            item = self.sourceTable.item(r, SRC_SEGMENT)
            previous[item.data(qt.Qt.UserRole)] = (item.checkState() == qt.Qt.Checked,
                                                   self.sourceTable.cellWidget(r, SRC_ENTRY).currentText)
        if not previous and self._savedSources:
            previous = dict(self._savedSources)     # restored from the parameter node
        previousTarget = self.targetCombo.currentData or self._savedTarget
        self.targetCombo.blockSignals(True)
        self.targetCombo.clear()
        self.sourceTable.setRowCount(0)
        self.otherSegCombo.clear()
        if node is None:
            self.targetCombo.blockSignals(False)
            self._fitSourceTable()
            self.updateTargetInfo()
            return
        choices = sorted(self.sFactors)
        self.addEntryCombo.clear()
        self.addEntryCombo.addItems(choices)
        for n, (segId, name) in enumerate(self.logic.segmentNames(node)):
            self.targetCombo.addItem(name, segId)
            if "uter" in name.lower() and previousTarget is None:
                self.targetCombo.setCurrentIndex(n)
            entry = self.manualSources.get(segId) or self._match(mird.normalize_name(name))
            checked = True
            if segId in previous and previous[segId][1] in choices:
                checked, entry = previous[segId]       # keep what the user chose
            if entry not in choices:
                self.otherSegCombo.addItem(name, segId)
                continue
            r = self.sourceTable.rowCount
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
                          lambda text, c=combo: self.onEntryChanged(c, text))
            combo.connect("currentTextChanged(QString)",
                          lambda text: self.updateParameterNodeFromGUI())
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
        self.addSourceButton.enabled = self.otherSegCombo.count > 0 and bool(choices)
        self._fitSourceTable()
        self.updateTargetInfo()
        self.updateParameterNodeFromGUI()

    def _fitSourceTable(self):
        """Grow the table to show every row (no scrolling inside the panel)."""
        t = self.sourceTable
        h = t.horizontalHeader().height + 2 * t.frameWidth
        for r in range(t.rowCount):
            h += t.rowHeight(r)
        t.setFixedHeight(max(h, 60))

    def onAddSource(self):
        """Include a segment whose name is not in the S table, mapped to a chosen entry."""
        segId = self.otherSegCombo.currentData
        if segId is None:
            return
        self.manualSources[segId] = self.addEntryCombo.currentText
        self.refreshSegments()

    def _massText(self, entry):
        mass = self.phantomMasses.get(mird.normalize_name(entry))
        return f"{mass[0]:g}" if mass else "-"

    def onEntryChanged(self, combo, text):
        for r in range(self.sourceTable.rowCount):
            if self.sourceTable.cellWidget(r, SRC_ENTRY) is combo:
                self.sourceTable.item(r, SRC_MASS).setText(self._massText(text))
        self.updateTargetInfo()

    def targetEntry(self):
        """S table entry of the target segment (its self-dose row)."""
        segId = self.targetCombo.currentData
        for r in range(self.sourceTable.rowCount):
            if self.sourceTable.item(r, SRC_SEGMENT).data(qt.Qt.UserRole) == segId:
                return self.sourceTable.cellWidget(r, SRC_ENTRY).currentText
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
                out[segId] = entry
        return out

    # ------------------------------------------------------------ uptake time
    def updateUptake(self):
        """Fill Δt from the PET DICOM header (injection time -> series time)."""
        if not hasattr(self, "uptakeSpin"):
            return
        self.petTiming = self.logic.petTiming(self.petSelector.currentNode())
        if self._updatingGUI:
            return                  # the saved Δt is restored from the parameter node
        t = self.petTiming
        found = t is not None and t.get("uptake_min") is not None
        self.uptakeSpin.value = t["uptake_min"] if found else DEFAULT_UPTAKE_MIN
        self.updateUptakeLabel()

    def uptakeTimeMin(self):
        return self.uptakeSpin.value if self.uptakeCheck.checked else 0.0

    def updateUptakeLabel(self):
        t = self.petTiming
        parts = []
        if t and t.get("injection_time"):
            parts.append(f"DICOM: injection {t['injection_time']}, scan start "
                         f"{t['reference_time'] or '?'}"
                         + (f" (from {t['source']})" if t.get("source") else "")
                         + f", decay correction {t['decay_correction'] or '?'}")
            if t.get("injected_mbq"):
                parts.append(f"injected {t['injected_mbq']:.0f} MBq")
            if t["decay_correction"] == "ADMIN":
                parts.append("values already refer to injection: Δt = 0")
        else:
            parts.append(f"No injection time in the PET header: default {DEFAULT_UPTAKE_MIN:g} min, "
                         "edit if needed")
        if t and t.get("injection_time") and t.get("uptake_min") is None:
            parts.append(f"no scan time found: default {DEFAULT_UPTAKE_MIN:g} min, edit if needed")
        if self.uptakeCheck.checked:
            factor = mird.uptake_correction_factor(self.uptakeSpin.value, self.halfLifeMin())
            parts.append(f"factor e^(λΔt) = {factor:.3f}")
        else:
            parts.append("not applied (Ã = A/λ from the scan time)")
        self.uptakeSpin.enabled = self.uptakeCheck.checked
        self.uptakeLabel.text = "; ".join(parts) + "."

    # ------------------------------------------------------------ test phantom
    def onLoadTestPhantom(self):
        with slicer.util.tryWithErrorDisplay("Could not load the test phantom.", waitCursor=True):
            pet, ct, seg = self.logic.loadTestPhantom()
            self.petSelector.setCurrentNode(pet)
            self.ctSelector.setCurrentNode(ct)
            self.segSelector.setCurrentNode(seg)
            slicer.util.setSliceViewerLayers(background=ct, foreground=pet, foregroundOpacity=0.4)
            slicer.util.resetSliceViews()
            qt.QTimer.singleShot(50, self._fillPhantomCtdi)

    def _fillPhantomCtdi(self):
        self.fillFirstAcquisition()
        if self.seriesTable.rowCount:
            self.seriesTable.item(0, COL_NAME).setText("Test phantom CT")
            self.seriesTable.item(0, COL_CTDI).setText("5")

    # ----------------------------------------------------------- CT series
    def onCtChanged(self, node):
        # deferred: the selector may pick a volume as soon as it is added, before it has image data
        qt.QTimer.singleShot(0, lambda: self.fillFirstAcquisition())

    def fillFirstAcquisition(self):
        """Fill the first acquisition row from the CT volume (replaced if it was auto-filled)."""
        try:
            node = self.ctSelector.currentNode()
        except ValueError:
            return                  # panel already destroyed (application closing)
        if node is None or node.GetImageData() is None:
            return
        t = self.seriesTable
        try:
            firstMa = t.cellWidget(0, COL_MA).currentNode() if t.rowCount == 1 else None
        except (ValueError, AttributeError):
            firstMa = None          # row widget already deleted (table being rebuilt)
        replace = (t.rowCount == 1 and self._autoCtNode is not None
                   and firstMa is self._autoCtNode and self._autoCtNode is not node)
        if not (t.rowCount == 0 or replace):
            return
        if self._updatingGUI:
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
        sel.connect("currentNodeChanged(vtkMRMLNode*)",
                    lambda node: self.updateParameterNodeFromGUI())
        t.setCellWidget(row, COL_MA, sel)
        self._flagCtdi(row)
        self.updateParameterNodeFromGUI()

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
        self.updateParameterNodeFromGUI()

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
        usePet, useCt = self.usesPet(), self.usesCt()
        pet = self.petSelector.currentNode() if usePet else None
        ct = self.ctSelector.currentNode() if useCt else None
        seg = self.segSelector.currentNode()
        missing = [name for name, needed, node in (("PET volume", usePet, pet), ("CT volume", useCt, ct),
                                                   ("segmentation", True, seg)) if needed and not node]
        if missing:
            slicer.util.errorDisplay("Step 1: select the " + ", ".join(missing) + ".")
            return
        problems = self.logic.checkInputs(pet, ct)
        if problems:
            slicer.util.errorDisplay("Step 1: " + " ".join(problems))
            return
        targetSegId = self.targetCombo.currentData
        if targetSegId is None:
            slicer.util.errorDisplay("Step 3: choose the target (uterus) segment.")
            return
        targetEntry = phantomMass = None
        if usePet:
            if not self.sFactors:
                slicer.util.errorDisplay("Step 2: no S table for this radionuclide. Choose one under "
                                         "Advanced.")
                return
            targetEntry = self.targetEntry()
            if targetEntry is None:
                slicer.util.errorDisplay("Step 3: the target segment needs an S table entry.")
                return
            phantomMass = self.phantomMasses.get(mird.normalize_name(targetEntry))
            if phantomMass is None and self.correctSelf.checked:
                slicer.util.errorDisplay(f"Step 3: no phantom mass for '{targetEntry}'.")
                return
        series = []
        if useCt:
            self.fillFirstAcquisition()
            try:
                series = self.ctSeries()
            except ValueError:
                slicer.util.errorDisplay("Step 4: CTDIvol and z must be numbers.")
                return
            if not series:
                slicer.util.warningDisplay("Step 4: no CT acquisition entered, the CT component "
                                           "will be zero.")
        with slicer.util.tryWithErrorDisplay("Fetal dose computation failed.", waitCursor=True):
            self.lastPet = self.lastCt = None
            if usePet:
                self.lastPet = self.logic.computePet(
                    seg, pet, self.sourceMap(), self.sFactors, targetEntry, self.halfLifeMin(),
                    phantomMass[0] if phantomMass else 1.0, mird.SOFT_TISSUE_DENSITY_G_ML,
                    self.correctSelf.checked, self.uptakeTimeMin())
            if useCt:
                phantomCm = 32 if self.phantomCombo.currentIndex == 0 else 16
                self.lastCt = self.logic.computeCt(ct, seg, targetSegId, series, phantomCm, pet)
            zero = ([s.name for s in self.lastCt.series if s.covers and s.local.ctdivol_series <= 0]
                    if self.lastCt else [])
            self.logic.writeTables(self.lastPet, self.lastCt)
            self.showSummary(zero)
            self.exportCsvButton.enabled = self.exportPdfButton.enabled = True
            self.resultsBox.collapsed = False

    # ------------------------------------------------------------ results panel
    @staticmethod
    def _card(grid, col, title, main):
        """Caption over a value; the fetal dose in a larger bold font (no style sheet)."""
        caption = qt.QLabel(title)
        value = qt.QLabel("–")
        font = qt.QFont(value.font)
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * (1.6 if main else 1.2))
        value.setFont(font)
        value.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        grid.addWidget(caption, 0, col)
        grid.addWidget(value, 1, col)
        return value

    @staticmethod
    def _subtitle(text):
        label = qt.QLabel(text)
        font = qt.QFont(label.font)
        font.setBold(True)
        label.setFont(font)
        return label

    @staticmethod
    def _resultTable(headers):
        t = qt.QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().visible = False
        t.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(qt.QAbstractItemView.NoSelection)
        t.setAlternatingRowColors(True)
        t.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        t.verticalHeader().setSectionResizeMode(qt.QHeaderView.Fixed)
        t.verticalHeader().setDefaultSectionSize(22)
        t.setWordWrap(False)
        t.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, qt.QHeaderView.ResizeToContents)
        t.setFixedHeight(t.horizontalHeader().height + 4)
        return t

    @staticmethod
    def _fillResultTable(t, rows, boldLast=True):
        t.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                item = qt.QTableWidgetItem(str(value))
                item.setTextAlignment((qt.Qt.AlignLeft if c == 0 else qt.Qt.AlignRight)
                                      | qt.Qt.AlignVCenter)
                if boldLast and r == len(rows) - 1:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                t.setItem(r, c, item)
        h = t.horizontalHeader().height + 2 * t.frameWidth
        for r in range(t.rowCount):
            h += t.rowHeight(r)
        t.setFixedHeight(h)

    def showSummary(self, zeroCtdi=()):
        p, c = self.lastPet, self.lastCt
        petMgy = p.total_mgy if p else 0.0
        ctMgy = c.total_mgy if c else 0.0
        total = petMgy + ctMgy
        self.totalCard.text = f"{total:.2f} mGy"
        self.petCard.text = f"{petMgy:.2f} mGy" if p else "not computed"
        self.ctCard.text = f"{ctMgy:.2f} mGy" if c else "not computed"
        self.shareCard.text = f"{100 * ctMgy / total:.0f} %" if (p and c and total) else "–"

        d = self.details
        for value in d.values():
            value.text = "–"
        d["Target"].text = self.targetCombo.currentText or "–"
        d["Uptake time"].text = "not used (CT only)" if not p else "–"
        if p:
            d["Target"].text = f"{p.target}, {p.target_volume_ml:.1f} mL ({p.target_mass_g:.1f} g)"
            d["Uptake time"].text = (f"{p.uptake_time_min:.1f} min, factor ×{p.uptake_factor:.3f}"
                                     if p.uptake_time_min else "not applied")
        if c:
            we = c.water_eq_central
            d["Uterus extent (S)"].text = f"{c.target_range[1]:.1f} to {c.target_range[0]:.1f} mm"
            d["Central slice"].text = f"S = {c.central_s:.1f} mm"
            d["Body area / mean HU"].text = f"{we.area_cm2:.1f} cm² / {we.mean_hu:.1f} HU"
            d["Aw / Dw"].text = (f"{we.aw_cm2:.1f} cm² / {we.dw_cm:.2f} cm "
                                 f"(mean over uterus {c.dw_mean_cm:.2f} cm)")
            d["f (CTDI phantom)"].text = f"{c.conversion_factor:.3f} ({c.phantom_cm} cm)"

        petRows = []
        if p:
            petRows = [[r.source + (" *" if r.self_dose else ""), f"{r.volume_ml:.1f}",
                        f"{r.activity_injection_mbq:.3f}", f"{r.cumulated_mbq_s:,.0f}",
                        f"{r.s_used:.3e}", f"{r.dose_mgy:.4f}"] for r in p.sources]
            petRows.append(["Total", "", "", "", "", f"{p.total_mgy:.3f}"])
        self._fillResultTable(self.petResultTable, petRows)
        self.petResultTitle.visible = self.petResultTable.visible = p is not None
        ctRows = []
        if c:
            for s in c.series:
                loc = s.local
                ctRows.append([s.name, "yes" if s.covers else "no",
                               f"{loc.ctdivol_series:.2f}" if loc else "–",
                               (f"{loc.ma_mean_target:.0f}/{loc.ma_mean_series:.0f}"
                                if loc and loc.modulation_corrected else "n/a"),
                               f"{loc.ctdivol_local:.2f}" if loc else "–",
                               f"{s.ssde_mgy:.2f}" if s.covers else "–"])
            ctRows.append(["Total", "", "", "", "", f"{c.total_mgy:.2f}"])
        self._fillResultTable(self.ctResultTable, ctRows)
        self.ctResultTitle.visible = self.ctResultTable.visible = c is not None
        for key in ("Uterus extent (S)", "Central slice", "Body area / mean HU", "Aw / Dw",
                    "f (CTDI phantom)"):
            self.detailForm.labelForField(d[key]).visible = d[key].visible = c is not None

        warn = []
        if not (p and c):
            only, missing = ("PET", "CT (external)") if p else ("CT", "PET (internal)")
            warn.append(f"Partial estimate: only the {only} component was computed; the {missing} "
                        "dose is not included.")
        if c:
            warn.extend(c.warnings)
        if p and p.missing_s:
            warn.append("Sources without S value, not included: " + ", ".join(p.missing_s))
        if zeroCtdi:
            warn.append("CTDIvol is zero for: " + ", ".join(zeroCtdi) + " (type it in step 4)")
        if total >= 100:
            warn.append("At or above the ~100 mGy threshold for deterministic effects.")
        self.warnLabel.text = "\n".join("⚠ " + w for w in warn)
        self.warnLabel.visible = bool(warn)

    def reportMeta(self):
        nuclide = self.nuclideCombo.currentText
        mass = self.phantomMasses.get(mird.normalize_name(self.targetEntry() or ""))
        sources = sorted({e for e in self.sourceMap().values()})
        meta = {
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
            "_timing": (f"injection {self.petTiming['injection_time']} → scan "
                        f"{self.petTiming['reference_time']}" if self.petTiming and
                        self.petTiming.get("injection_time") else ""),
        }
        if self.lastPet is None:            # CT only: no PET inputs in the report
            for key in ("PET", "Radionuclide", "S values", "Source organs", "Phantom uterus mass"):
                meta.pop(key, None)
        if self.lastCt is None:             # PET only
            for key in ("CT", "CTDI phantom"):
                meta.pop(key, None)
        return meta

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
        self.delayDisplay("Reference values of the specification")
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

        # one component only: tables, CSV and PDF
        for petPart, ctPart, tag in ((petRes, None, "pet"), (None, ctRes, "ct")):
            petTable, ctTable = lg.writeTables(petPart, ctPart)
            self.assertEqual(petTable is None, petPart is None)
            self.assertEqual(ctTable is None, ctPart is None)
            lg.exportCsv(f"{out}_{tag}.csv", petPart, ctPart)
            lg.exportPdf(f"{out}_{tag}.pdf", petPart, ctPart, {"Date": "test"})
            self.assertTrue(os.path.getsize(f"{out}_{tag}.pdf") > 0)
            with open(f"{out}_{tag}.csv", encoding="utf-8") as f:
                self.assertIn("partial estimate", f.read())
        self.delayDisplay(f"Synthetic phantom OK: PET {petRes.total_mgy:.3f} mGy, "
                          f"CT {ctRes.total_mgy:.3f} mGy")
