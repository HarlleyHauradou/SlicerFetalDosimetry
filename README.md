# Fetal Dosimetry

**Fetal Dosimetry** is a 3D Slicer extension that estimates the radiation dose received by the
fetus when a pregnant patient undergoes a PET/CT scan. It adds the dose from the injected
radiotracer (PET) and from the CT, using the **uterus as a surrogate for the fetus**
(Russell et al. 1997; ICRP 84):

```math
D_\text{fetus} \approx D_\text{uterus} = \underbrace{D_\text{PET}}_\text{internal, MIRD} + \underbrace{D_\text{CT}}_\text{external, SSDE}
```

Modules:

- **Fetal Dosimetry**: computes the uterine dose from a PET (Bq/mL), a CT and an organ
  segmentation, and exports the result as CSV and as a PDF report.

License: Apache 2.0. Research and education tool, not a medical device.

![screenshot](docs/images/screenshot.png)

*Screenshot: the test phantom from Sample Data (see the tutorial below).*

## Installation (from this repository)

Requirements: [3D Slicer](https://download.slicer.org) 5.x (tested with 5.12.3). Nothing else
to install: the module only uses packages bundled with Slicer (numpy, scipy, pydicom).

### 1. Get the code

Either clone the repository:

```bash
git clone https://github.com/HarlleyHauradou/SlicerFetalDosimetry.git
```

or download it as a ZIP (**Code → Download ZIP** on GitHub) and extract it. The extracted
folder is called `SlicerFetalDosimetry-main`.

The folder to give to Slicer is the **inner `FetalDosimetry` folder**, the one that contains
`FetalDosimetry.py`:

```
SlicerFetalDosimetry/            (or SlicerFetalDosimetry-main/)
├── FetalDosimetry/              ← select this folder
│   ├── FetalDosimetry.py
│   ├── FetalDosimetryLib/
│   └── Resources/
├── docs/
└── tests/
```

Keep the folder in a permanent place (not in Downloads or a temporary folder): Slicer loads
the module from there every time it starts.

### 2. Add the module to Slicer

1. Open Slicer and go to **Edit → Application Settings** (on macOS it may be under the
   **Slicer** menu).
2. Choose **Modules** in the left list.
3. Next to **Additional module paths**, click **Add** (or drag the folder into the list)
   and select the `FetalDosimetry` folder shown above.
4. Click **OK** and **restart Slicer** when asked.

Alternative: drag the `FetalDosimetry` folder onto the Slicer main window and confirm
**Add Python scripted modules to the application**.

### 3. Open the module

After the restart the module is in the module list under **Nuclear Medicine → Fetal
Dosimetry** (or type *Fetal* in the module search box, the magnifier next to *Modules*).

To try it without patient data, open **Advanced → Load test phantom** and click
**Compute fetal dose**.

### Updating

With git, run `git pull` in the repository folder; with the ZIP, replace the folder with the
new one at the same place. Restart Slicer afterwards.

## Tutorial (test phantom, about 5 minutes)

The tutorial uses the synthetic phantom shipped with the extension: an elliptical body with a
fat layer and a table, a uterus, a urinary bladder and a gallbladder. No patient data is needed.

**1. Load the phantom.** Open the **Sample Data** module and click **FetalPhantom** in the
*Fetal Dosimetry* category. Slicer downloads the PET (Bq/mL), the CT (HU) and the segmentation.
(Offline: *Fetal Dosimetry → Advanced → Load test phantom* loads the same files from the
extension folder.)

![Sample Data: Fetal Dosimetry category](docs/images/tutorial_1_sample_data.png)

**2. Images and radiopharmaceutical.** Open **Fetal Dosimetry**. Keep **Dose components** on
*PET + CT*. The PET and the CT fields are filled automatically (by DICOM modality, or by the
values: a CT has air near −1000 HU). Keep *F-18*. The phantom has no DICOM header, so the uptake time Δt stays at the default 60 min;
with patient data it is read from the PET header.

![Steps 1 and 2](docs/images/tutorial_2_images_radiopharmaceutical.png)

**3. Target and source organs; CT acquisitions.** The uterus is the target and the urinary
bladder a source; the gallbladder has no S value and is left out. In step 4 the first row comes
from the CT volume: type its CTDIvol (5 mGy for the phantom) and add a second acquisition, for
example a thorax CT from 0 to −100 mm with CTDIvol 10 mGy, to see an acquisition that does not
cover the uterus.

![Steps 3 and 4](docs/images/tutorial_3_sources_ct.png)

**4. Compute.** Click **Compute fetal dose**. The results show the fetal dose and its PET and
CT parts, the size correction (A<sub>w</sub>, D<sub>w</sub>, f) and both tables; the thorax CT
is reported as not covering the uterus and is not summed.

![Results](docs/images/tutorial_4_results.png)

**5. Report.** Click **Export PDF report…** (or **Export CSV…**). The PDF lists the inputs,
both components, the central uterus slice with the PET/CT fusion and the outlines used, the
limitations and the references. See [docs/example_report.pdf](docs/example_report.pdf).

![PDF report, first page](docs/images/tutorial_5_report.png)

**6. One component only (optional).** Select *CT only* (for example a pregnant patient who had
a CT without PET) or *PET only* in **Dose components** and compute again. The panel shows only
the inputs that component needs, and the results, CSV and PDF report are marked as a partial
estimate. With the phantom, *CT only* gives the 6.45 mGy of the CT part above.

![CT only](docs/images/tutorial_6_ct_only.png)

**Saving the work.** *File → Save Data* stores the images, the results tables and the module's
choices (dose components, volumes, radionuclide, Δt, sources, CT acquisitions) in the scene. Loading the scene
later restores the panel as it was.

## Module: Fetal Dosimetry (category *Nuclear Medicine*)

### Workflow

The panel follows four numbered steps, then **Compute fetal dose**.

1. **Images**: choose the **dose components**: *PET + CT* (default), *PET only* (internal dose)
   or *CT only* (external dose, e.g. a CT without PET). Then the PET in activity concentration
   (**Bq/mL**, BQML series), the CT in HU that covers the uterus (e.g. the STANDARD
   reconstruction of the whole-body CT) and the segmentation (Segment Editor or
   TotalSegmentator). Only the inputs the chosen components need are shown; with one component
   the results, CSV and PDF are marked as a partial estimate.
2. **Radiopharmaceutical**: choose the radionuclide. The half-life comes from
   `Resources/Data/radionuclides.csv` (ICRP 107) and the S table from
   `Resources/Data/s_factors/<radionuclide>.csv`. Only **F-18** ships with S values; for
   other radionuclides choose a table under *Advanced*.
   **Uptake time $\Delta t$** (injection → PET reference time) is read from the PET header
   (Radiopharmaceutical Start Time/DateTime, Series Time, Decay Correction). When the scan time
   was removed (anonymised data), the scan start is estimated from the image creation times
   minus each bed's frame reference time and duration. 60 min when nothing is found; always
   editable. With *Back-correct to injection* the activity is taken back
   to the injection time, $A_0 = A\,e^{\lambda \Delta t}$, before integrating
   ($\tilde{A} = A_0/\lambda$).
3. **Target and source organs**: the uterus segment is picked automatically. Its phantom mass
   (ICRP 110 adult female, `phantom_icrp110_af.csv`) and the density (1.03 g/mL) are shown, not
   typed. Only segments named like an S table entry are listed, and they are included by
   default (uncheck to exclude). Segments with other names (gallbladder, helper segments) are
   left out; *Add segment … as …* includes one under a chosen S entry. Left and right kidney
   may both map to `kidneys`.
4. **CT acquisitions**: the first row is filled from the CT volume (z range, per-slice mA
   from DICOM tag 0018,1151 and CTDIvol if the scanner writes tag 0018,9345). Type the CTDIvol
   from the Dose Report when the cell is highlighted. Add one row per other acquisition
   (not per reconstruction); acquisitions that do not overlap the uterus are reported and
   not summed.

*Advanced*: custom S table, self-dose mass correction on/off, 32 or 16 cm CTDI phantom, and
**Load test phantom** (synthetic PET/CT/segmentation in `Resources/TestData`, to try the module
without patient data).

The water-equivalent area $A_w$ and diameter $D_w$ are computed automatically on
the central uterus slice; no helper segment is needed.

Results: summary, two table nodes (PET and CT), **Export CSV** and **Export PDF report**
(inputs, both components, the central uterus slice with the body outline used for $D_w$,
limitations and references). See [docs/example_report.pdf](docs/example_report.pdf).

### Method

**PET (MIRD).** For each source organ $h$, with Segment Statistics computed on the PET grid
(mean concentration $C_h$ in Bq/mL, volume $V_h$ in mL):

```math
A_h\,[\mathrm{MBq}] = \frac{C_h\,V_h}{10^{6}}
\qquad \text{(activity at the PET reference time)}
```

```math
A_{0,h} = A_h\, e^{\lambda \Delta t},
\qquad \lambda = \frac{\ln 2}{T_{1/2}}
\qquad \text{(back to injection, optional)}
```

```math
\tilde{A}_h\,[\mathrm{MBq\,s}] = \int_0^{\infty} A_{0,h}\, e^{-\lambda t}\,dt = \frac{A_{0,h}}{\lambda}
\qquad \text{(instantaneous uptake at injection, physical decay only)}
```

```math
D_\text{uterus} = \sum_h \tilde{A}_h \; S(\text{uterus} \leftarrow h)
```

Self-dose mass correction, with $m_\text{phantom} = 80.01$ g (ICRP 110 adult female uterus)
and $\rho = 1.03$ g/mL:

```math
S_\text{corr}(\text{uterus} \leftarrow \text{uterus}) = S_\text{phantom}\,
\frac{m_\text{phantom}}{m_\text{patient}},
\qquad m_\text{patient} = \rho\, V_\text{uterus}
```

**CT (SSDE, AAPM Reports 204 and 220).**

1. Coverage: only acquisitions whose $z$ range overlaps the uterus are included
   (DICOM $z$ = Slicer S; e.g. "I100" in a Dose Report = S −100 mm).
2. Local CTDIvol from the per-slice tube current $I$ (DICOM tag 0018,1151). Without
   per-slice mA the series CTDIvol is used.

   ```math
   \mathrm{CTDI}_\text{vol,local} = \mathrm{CTDI}_\text{vol}\,
   \frac{\overline{I}_\text{uterus slices}}{\overline{I}_\text{series}}
   ```

3. Water-equivalent area and diameter on the central uterus slice. The body mask is
   HU > −500, largest connected component (removes the table), holes filled:

   ```math
   A_w = \sum_{\text{body}} \left(\frac{\mathrm{HU}}{1000} + 1\right) A_\text{pixel},
   \qquad D_w = 2\sqrt{\frac{A_w}{\pi}}
   ```

4. Size conversion factor (AAPM 204 exponential fit):

   ```math
   f(D_w) =
   \begin{cases}
   3.704369\; e^{-0.03671937\, D_w} & \text{32 cm (body) phantom}\\
   1.874799\; e^{-0.03871313\, D_w} & \text{16 cm (head) phantom}
   \end{cases}
   \qquad (D_w \text{ in cm})
   ```

5. Size-specific dose estimate, taken as the uterine dose from the CT (±25 %, Hardy et al.
   2019):

   ```math
   \mathrm{SSDE} = f(D_w)\; \mathrm{CTDI}_\text{vol,local}
   ```

The physics is checked by unit tests (`tests/`) with generic values and synthetic images,
and by the module self-test on the built-in test phantom.

### Limitations

- Single time point: no time–activity curve.
- Urinary bladder without a voiding model (ICRP 128).
- S values from a non-pregnant phantom; "remainder of body" not included as a source.
- Scatter from CT acquisitions that do not cover the uterus is not included.
- The uterus is a surrogate for the fetus; a late-pregnancy uterus is not an early-pregnancy
  conceptus.

This software is for research and education. It is not a medical device.

## Data sources and licensing

| File | Content | Source | License |
|---|---|---|---|
| `s_factors/F-18.csv` | $S(\text{uterus} \leftarrow \text{source})$ for 18F | [OpenDose](https://opendose.org), ICRP 110 adult female (Chauvin et al., J Nucl Med 2020;61:1514) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `radionuclides.csv` | physical half-lives | ICRP Publication 107 | Apache 2.0 |
| `phantom_icrp110_af.csv` | organ masses | ICRP 89 reference adult female; uterus mass of the OpenDose phantom | Apache 2.0 |

The S values are reproduced unchanged from the OpenDose database, whose content is licensed
under [CC BY-SA 4.0](https://opendose.polsl.pl/licence/); `s_factors/F-18.csv` keeps that
license (the self-dose mass correction is applied by the module at run time and is not stored).
Please cite OpenDose (Chauvin et al., J Nucl Med 2020;61:1514,
[doi:10.2967/jnumed.119.240366](https://doi.org/10.2967/jnumed.119.240366)) when you publish
results. As stated by OpenDose, these data are intended for research and education, not for the
clinical management of patients.

## Tests

Pure-Python physics (no Slicer needed):

```bash
python -m pytest tests
```

Inside Slicer: Developer mode → module panel → *Reload and Test*.

## References

- Russell JR et al. Health Phys 1997;73:756–769.
- ICRP Publication 84 (Pregnancy and medical radiation); ICRP 110; ICRP 128.
- Bolch WE et al. MIRD Pamphlet No. 21. J Nucl Med 2009;50:477–484.
- Chauvin M et al. OpenDose. J Nucl Med 2020;61:1514–1519.
- Stabin MG. J Nucl Med 2004;45:634–635.
- Zanotti-Fregonara P et al. J Nucl Med 2016;57:1760–1763; J Nucl Med 2022;63:1592–1597.
- AAPM Report 204 (2011) and Report 220 (2014).
- Hardy AJ et al. Med Phys 2019;46(6).

## License

The code is licensed under Apache 2.0, see [LICENSE.txt](LICENSE.txt). The S-value table
`FetalDosimetry/Resources/Data/s_factors/F-18.csv` is licensed under CC BY-SA 4.0 (see
*Data sources and licensing*).
