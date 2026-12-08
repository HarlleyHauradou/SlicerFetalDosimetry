# SlicerFetalDosimetry

3D Slicer extension that estimates the absorbed dose to the fetus of a pregnant patient
undergoing **18F-FDG PET/CT**, using the **uterus as a surrogate for the fetus**
(Russell et al. 1997; ICRP 84):

```
D_fetus ≈ D_uterus = D_PET (internal, MIRD) + D_CT (external, SSDE)
```

![screenshot](docs/images/screenshot.png)

*Screenshot: synthetic water-cylinder phantom from the module self-test.*

## Module: Fetal Dosimetry (category *Nuclear Medicine*)

### Inputs

| Input | Notes |
|---|---|
| PET volume | Activity concentration in **Bq/mL** (BQML series) |
| CT volume | HU, used for the water-equivalent diameter (e.g. the STANDARD reconstruction of the whole-body CT) |
| Segmentation | Uterus plus the source organs (bladder, kidneys, liver, spleen, pancreas, …) |
| S factor table | CSV `source,S_mGy_per_MBq_s` with S(uterus ← source). Default: 18F, OpenDose, ICRP 110 adult female |
| CT acquisitions | One row per **acquisition** (not per reconstruction): CTDIvol and z range from the Dose Report, and optionally a volume of that acquisition loaded from DICOM to read the per-slice tube current |

### Workflow

1. Load the PET and CT series from the DICOM database and segment the organs
   (Segment Editor or TotalSegmentator).
2. Open **Fetal Dosimetry**, choose the PET, CT and segmentation. Check that each segment is
   mapped to the right S table entry (matched by name; several segments may map to one
   source, e.g. left and right kidney → `kidneys`).
3. Add every CT acquisition from the Dose Report. Selecting a DICOM-loaded volume of the
   acquisition in *mA from volume* fills the z range and enables the modulation correction.
   A reconstruction of the same acquisition (same Acquisition Number) has the same
   per-slice mA and can be used.
4. **Compute fetal dose**. Results appear as two table nodes (PET and CT) and a summary;
   **Export CSV report** writes everything, including the limitations.

### Method

**PET (MIRD).** For each source organ h, with Segment Statistics computed on the PET grid:

- A_h [MBq] = C_h [Bq/mL] × V_h [mL] / 10⁶
- Ã_h [MBq·s] = A_h / λ, λ = ln 2 / T½ (instantaneous uptake, physical decay only)
- D_uterus = Σ_h Ã_h · S(uterus ← h)
- Self-dose mass correction: S_corr = S_phantom × m_phantom / m_patient, with
  m_phantom = 80.01 g (ICRP 110 female uterus) and m_patient = V_uterus × 1.03 g/mL.

**CT (SSDE, AAPM Reports 204 and 220).**

1. Coverage: only acquisitions whose z range overlaps the uterus are included
   (DICOM z = Slicer S; e.g. "I100" in a Dose Report = S −100 mm).
2. Local CTDIvol = CTDIvol × mean mA over the uterus slices / mean mA over the series,
   from DICOM tag (0018,1151). Without per-slice mA the series CTDIvol is used.
3. Water-equivalent diameter on the central uterus slice: body = HU > −500, largest
   connected component (removes the table), holes filled; Aw = Σ (HU/1000 + 1) · pixel area;
   Dw = 2 √(Aw/π).
4. f = 3.704369 · exp(−0.03671937 · Dw) for the 32 cm phantom
   (1.874799 · exp(−0.03871313 · Dw) for 16 cm).
5. SSDE = f × local CTDIvol (±25 %, Hardy et al. 2019).

The physics is checked by unit tests (`tests/`) with generic values and synthetic images,
and by the module self-test.

### Limitations

- Single time point: no time–activity curve.
- Urinary bladder without a voiding model (ICRP 128).
- S values from a non-pregnant phantom; "remainder of body" not included as a source.
- Scatter from CT acquisitions that do not cover the uterus is not included.
- The uterus is a surrogate for the fetus; a late-pregnancy uterus is not an early-pregnancy
  conceptus.

This software is for research and education. It is not a medical device.

## Tests

Pure-Python physics (no Slicer needed):

```bash
python -m pytest tests
```

Inside Slicer: Developer mode → module panel → *Reload and Test*.

## Publishing to the Slicer Extensions Index

`docs/ExtensionsIndex/SlicerFetalDosimetry.json` is the catalog entry to add to
[Slicer/ExtensionsIndex](https://github.com/Slicer/ExtensionsIndex) in a pull request,
after the screenshot `docs/images/screenshot.png` is committed.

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

Apache 2.0, see [LICENSE.txt](LICENSE.txt).
