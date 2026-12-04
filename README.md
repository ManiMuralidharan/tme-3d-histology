# tme-3d-histology

3D reconstruction and spatial analysis of the tumour microenvironment (TME) from serial tissue sections.

A single 2D slide samples a thin plane through a tumour, so immune infiltration, vessel architecture and immune clusters can look very different depending on where the cut falls. This package aligns serial sections into a 3D volume, segments tumour, immune and vessel compartments, and measures TME features in true 3D. It also reports how often a single section would have given a different immune phenotype than the full volume.

Part of a four-repository framework for multimodal TME analysis:

| Repository | Role |
|---|---|
| **tme-3d-histology** (this) | Tissue architecture in 3D |
| [tme-liquid-biopsy](https://github.com/ManiMuralidharan/tme-liquid-biopsy) | ctDNA tumour fraction, fragmentomics, methylation cell-of-origin |
| [tme-multiomics-fusion](https://github.com/ManiMuralidharan/tme-multiomics-fusion) | Integration of omics layers with missing modalities |
| [tme-tissue-blood-bridge](https://github.com/ManiMuralidharan/tme-tissue-blood-bridge) | Predicting tissue TME state from blood |

All four share the identifiers `patient_id` and `sample_id`, so their outputs join directly.

## What it measures

| Feature | Meaning |
|---|---|
| `phenotype_3d` | Immune phenotype of the whole volume: `inflamed`, `excluded` or `desert` |
| `immune_density_{core,margin,stroma}_per_mm3` | Immune cells per mm³ in the tumour core, the invasive margin band (± `margin_um` around the boundary) and the stroma |
| `core_to_margin_ratio` | Core / margin density; low values mean immune cells are held at the boundary |
| `median_infiltration_depth_um` | How far inside the tumour the immune cells sit |
| `phenotype_2d_discordance` | Fraction of individual sections whose 2D phenotype differs from the 3D call (the sampling error of single slides) |
| `vessel_fraction_tumor`, `median_immune_to_vessel_um` | Vascular density and immune proximity to vessels |
| `n_tls_like_clusters` | Dense peritumoral immune clusters (tertiary-lymphoid-structure-like), from DBSCAN |
| `*_infiltration_profile.csv` | Immune density in distance bins from 200 µm inside to 200 µm outside the tumour boundary |

## Input

Serial sections of **multiplex immunofluorescence** (or per-marker probability maps from a classifier), with one channel each for:

- **tumour**, e.g. panCK (carcinoma) or SOX10 (melanoma)
- **immune**, e.g. CD8 or CD45
- **vessel** (optional), e.g. CD31

Provide either a folder of section images (one TIFF/PNG per section, sorted by file name) or one multi-page TIFF (`z, y, x, c` or `z, c, y, x`). Brightfield H&E needs marker channels first, from stain deconvolution or a virtual-staining model.

## Install

```bash
git clone https://github.com/ManiMuralidharan/tme-3d-histology.git
cd tme-3d-histology
pip install -e ".[dev]"
pytest -q
```

## Quick start

```bash
# Synthetic inflamed / excluded / desert tumours with known answers
tme3d demo --out demo_out

# One sample: 5 µm sections, 0.5 µm pixels
tme3d run --input data/patient01_sections/ --channels tumor=0,immune=1,vessel=2 \
          --voxel-size 5,0.5,0.5 --sample-id P01_T1 --patient-id P01 --out results/P01_T1

# A cohort: CSV with columns input,sample_id,patient_id,channels,voxel_size
tme3d batch --sheet samples.csv --out results/
```

`batch` writes `cohort_features.csv`, one row per sample, ready for the fusion and tissue-to-blood repositories.

In Python:

```python
from tme3d import load_stack, run_sample
res = run_sample(load_stack("sections/"), {"tumor": 0, "immune": 1, "vessel": 2},
                 voxel_size=(5, 0.5, 0.5), sample_id="P01_T1", patient_id="P01")
res["features"]       # one-row DataFrame
res["profile"]        # infiltration profile
res["registration"]   # per-section transforms, for QC
```

## Method

1. **Registration:** each section is rigidly aligned (optional in-plane rotation search, then sub-pixel translation by mean-subtracted cross-correlation) to the previously aligned section. `registration_min_ncc` flags poorly matching sections (torn, folded or missing).
2. **Segmentation:** anisotropic Gaussian smoothing (sigma in µm, so differing z and xy resolution is handled), Otsu threshold, hole filling and small-object removal for tumour and vessel. Immune cells are found as local maxima of a cell-sized Gaussian.
3. **Distances:** a signed Euclidean distance to the tumour boundary (negative inside), computed with true voxel spacing.
4. **Phenotype:** `desert` if core + margin immune density is below `--desert-density`; otherwise `inflamed` if core/margin density ≥ `--inflamed-ratio`, else `excluded`. Thresholds are parameters: calibrate them on your own cohort.

## Validation status

The test suite (`pytest`, 19 tests) checks the pipeline on synthetic serial sections with known ground truth:
- registration recovers applied shifts to sub-pixel accuracy and undoes in-plane rotations
- inflamed, excluded and desert tumours are classified correctly across random seeds
- cell counts, infiltration profiles, file input and the command line all behave as expected

It has **not yet been validated on real tissue**. Before scientific use, check registration QC and segmentation overlays on your own images, and calibrate the phenotype thresholds against pathologist calls.

## Limitations

- Rigid registration only. Strongly deformed sections need non-rigid registration (e.g. elastix) before this step.
- Threshold-based segmentation suits clean multiplex IF. For dense tissue, replace `detect_cells` with Cellpose or StarDist output (cell centroids as a `z, y, x` array).
- In-memory processing: whole-slide stacks should be tiled or downsampled first.

## Citation

See `CITATION.cff`, or use GitHub's "Cite this repository" button.

## License

MIT
