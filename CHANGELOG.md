# Changelog

## 0.2.0 (2026-12-06)
- Cell detection: peak suppression distance is now physical (micrometres per axis), so thick serial sections are no longer over-suppressed along z. More cells are resolved in dense regions.
- Simulation: `infiltration` (0 to 1) places a chosen fraction of immune cells inside the tumour for a continuous range of T-cell infiltration, and `n_tls` adds tertiary-lymphoid-structure-like aggregates in the peritumoral stroma.
- Tests for both simulation options.
- The spatial features in `cohort_features.csv` can now be tested directly against blood with `tmebridge spatial` (tme-tissue-blood-bridge 0.2.0).

## 0.1.0 (2026-12-04)
- First release: registration, segmentation, 3D spatial features, CLI.
