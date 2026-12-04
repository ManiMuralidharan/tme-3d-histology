import numpy as np
import pandas as pd
import pytest

from tme3d import (classify_phenotype, detect_cells, load_stack, make_synthetic_sample, parse_channels,
                   register_stack, run_sample, segment_compartment)
from tme3d.features import TMEParams, signed_distance, tme_features

CH = {"tumor": 0, "immune": 1, "vessel": 2}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_registration_recovers_applied_shifts(seed):
    stack, truth = make_synthetic_sample("inflamed", seed=seed, max_shift_px=8)
    _, reg = register_stack(stack)
    recovered = reg[["shift_y", "shift_x"]].to_numpy()
    err = np.abs(recovered + truth["applied_shifts"])          # registration undoes the applied shift
    assert np.median(err) < 0.5 and err.max() < 1.5
    assert reg["ncc_after"].iloc[1:].min() > 0.9


def test_registration_restores_alignment():
    stack, truth = make_synthetic_sample("excluded", seed=3, max_shift_px=10)
    aligned, _ = register_stack(stack)
    t_true, t_reg, t_raw = truth["aligned"][..., 0], aligned[..., 0], stack[..., 0]
    err_reg = np.abs(t_reg - t_true)[:, 15:-15, 15:-15].mean()   # ignore borders filled by the shift
    err_raw = np.abs(t_raw - t_true)[:, 15:-15, 15:-15].mean()
    assert err_reg < err_raw / 3


@pytest.mark.parametrize("phenotype", ["inflamed", "excluded", "desert"])
@pytest.mark.parametrize("seed", [0, 7])
def test_end_to_end_phenotype(phenotype, seed):
    stack, truth = make_synthetic_sample(phenotype, seed=seed)
    res = run_sample(stack, CH, truth["voxel_size"], sample_id="s", patient_id="p")
    f = res["features"].iloc[0]
    assert f["phenotype_3d"] == phenotype
    assert f["sample_id"] == "s" and f["patient_id"] == "p"
    assert 0 <= f["phenotype_2d_discordance"] <= 1
    if phenotype == "inflamed":
        assert f["core_to_margin_ratio"] > 1 and f["median_infiltration_depth_um"] > 20
    if phenotype == "excluded":
        assert f["immune_n_margin"] > 5 * max(1, f["immune_n_core"])


def test_cell_detection_counts():
    stack, truth = make_synthetic_sample("inflamed", seed=4, max_shift_px=0)
    cells = detect_cells(truth["aligned"][..., 1], truth["voxel_size"])
    assert 0.6 * truth["n_cells_placed"] <= len(cells) <= 1.2 * truth["n_cells_placed"]


def test_profile_is_consistent():
    stack, truth = make_synthetic_sample("excluded", seed=5)
    res = run_sample(stack, CH, truth["voxel_size"])
    prof = res["profile"]
    assert prof["cells"].sum() <= res["features"]["n_immune_cells"].iloc[0]
    inside = prof.loc[prof["distance_um"] < -60, "density_per_mm3"].fillna(0).mean()
    shell = prof.loc[prof["distance_um"].between(0, 40), "density_per_mm3"].fillna(0).mean()
    assert shell > 5 * inside                     # excluded: cells pile up just outside the boundary


def test_classify_phenotype_rules():
    p = TMEParams(desert_density=100, inflamed_ratio=0.5)
    assert classify_phenotype(10, 20, p) == "desert"
    assert classify_phenotype(300, 400, p) == "inflamed"
    assert classify_phenotype(50, 400, p) == "excluded"


def test_signed_distance_sign_and_empty_mask():
    m = np.zeros((5, 20, 20), bool); m[:, 5:15, 5:15] = True
    sd = signed_distance(m, (1, 1, 1))
    assert sd[2, 10, 10] < 0 and sd[2, 0, 0] > 0
    with pytest.raises(ValueError):
        signed_distance(np.zeros_like(m), (1, 1, 1))


def test_segment_removes_specks():
    vol = np.zeros((6, 40, 40), np.float32); vol[:, 10:30, 10:30] = 1; vol[2, 2, 2] = 1
    mask = segment_compartment(vol, (1, 1, 1), sigma_um=0.5, min_volume_um3=20)
    assert mask[3, 20, 20] and not mask[2, 2, 2]


def test_load_stack_folder_and_multipage(tmp_path):
    import tifffile
    stack, _ = make_synthetic_sample("inflamed", shape=(4, 32, 32), seed=1)
    folder = tmp_path / "sections"; folder.mkdir()
    for k in range(4):
        tifffile.imwrite(str(folder / f"sec_{k:02d}.tif"), stack[k])
    assert load_stack(folder).shape == (4, 32, 32, 3)
    tifffile.imwrite(str(tmp_path / "multi.tif"), np.moveaxis(stack, -1, 1))   # (z, c, y, x)
    assert load_stack(tmp_path / "multi.tif").shape == (4, 32, 32, 3)
    with pytest.raises(FileNotFoundError):
        load_stack(tmp_path / "empty_dir_missing")


def test_parse_channels():
    assert parse_channels("tumor=0, immune=2,vessel=1") == {"tumor": 0, "immune": 2, "vessel": 1}
    with pytest.raises(ValueError):
        parse_channels("immune=1")


def test_cli_demo(tmp_path):
    from tme3d.cli import main
    main(["demo", "--out", str(tmp_path)])
    cohort = pd.read_csv(tmp_path / "cohort_features.csv")
    assert (cohort["phenotype_3d"] == cohort["true_phenotype"]).all()
    assert {"sample_id", "patient_id"} <= set(cohort.columns)


def test_rotation_search_improves_alignment():
    from skimage.transform import rotate
    stack, truth = make_synthetic_sample("inflamed", seed=9, max_shift_px=0)
    rotated = stack.copy()
    for k in range(1, stack.shape[0]):
        for c in range(3):
            rotated[k, ..., c] = rotate(stack[k, ..., c], 4.0 * (-1) ** k, preserve_range=True, order=1)
    _, reg_t = register_stack(rotated, max_angle=0)
    _, reg_r = register_stack(rotated, max_angle=6, angle_step=2)
    assert reg_r["ncc_after"].iloc[1:].mean() > reg_t["ncc_after"].iloc[1:].mean()
    assert np.allclose(np.abs(reg_r["rotation_deg"].iloc[1:]), 4.0, atol=2.0)
