"""Command line: tme3d run | batch | demo."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import TMEParams
from .io import load_stack, parse_channels
from .pipeline import run_sample, write_outputs
from .synthetic import make_synthetic_sample


def _voxel(s: str):
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 3:
        raise argparse.ArgumentTypeError("voxel size is z,y,x in micrometres, e.g. 5,0.5,0.5")
    return v


def _params(a) -> TMEParams:
    return TMEParams(margin_um=a.margin_um, desert_density=a.desert_density, inflamed_ratio=a.inflamed_ratio)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tme3d", description="3D histology TME features from serial sections")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--margin-um", type=float, default=50.0)
    common.add_argument("--desert-density", type=float, default=2000.0)
    common.add_argument("--inflamed-ratio", type=float, default=0.5)
    common.add_argument("--max-angle", type=float, default=0.0, help="rotation search range in degrees (0 = translation only)")

    r = sub.add_parser("run", parents=[common], help="process one sample")
    r.add_argument("--input", required=True, help="folder of section images or a multi-page TIFF")
    r.add_argument("--channels", required=True, help="e.g. tumor=0,immune=1,vessel=2")
    r.add_argument("--voxel-size", type=_voxel, required=True, help="z,y,x micrometres, e.g. 5,0.5,0.5")
    r.add_argument("--sample-id", required=True); r.add_argument("--patient-id")
    r.add_argument("--out", required=True); r.add_argument("--save-aligned", action="store_true")

    b = sub.add_parser("batch", parents=[common], help="process a sample sheet")
    b.add_argument("--sheet", required=True, help="CSV: input,sample_id,patient_id,channels,voxel_size")
    b.add_argument("--out", required=True)

    d = sub.add_parser("demo", parents=[common], help="run on synthetic inflamed / excluded / desert samples")
    d.add_argument("--out", default="tme3d_demo")
    a = p.parse_args(argv)

    if a.cmd == "run":
        res = run_sample(load_stack(a.input), parse_channels(a.channels), a.voxel_size, a.sample_id,
                         a.patient_id, max_angle=a.max_angle, params=_params(a))
        write_outputs(res, a.out, a.save_aligned)
        print(res["features"][["sample_id", "phenotype_3d", "core_to_margin_ratio", "phenotype_2d_discordance"]].to_string(index=False))
    elif a.cmd == "batch":
        sheet = pd.read_csv(a.sheet)
        need = {"input", "sample_id", "channels", "voxel_size"}
        if not need <= set(sheet.columns):
            raise SystemExit(f"Sample sheet needs columns {sorted(need)}")
        rows = []
        for _, s in sheet.iterrows():
            res = run_sample(load_stack(s["input"]), parse_channels(s["channels"]), _voxel(str(s["voxel_size"])),
                             str(s["sample_id"]), str(s.get("patient_id", s["sample_id"])),
                             max_angle=a.max_angle, params=_params(a))
            write_outputs(res, Path(a.out) / str(s["sample_id"]))
            rows.append(res["features"])
            print(f"{s['sample_id']}: {res['features']['phenotype_3d'].iloc[0]}")
        pd.concat(rows).to_csv(Path(a.out) / "cohort_features.csv", index=False)
    else:
        rows = []
        for i, ph in enumerate(["inflamed", "excluded", "desert"]):
            stack, truth = make_synthetic_sample(ph, seed=i)
            res = run_sample(stack, {"tumor": 0, "immune": 1, "vessel": 2}, truth["voxel_size"],
                             f"synthetic_{ph}", f"P{i + 1}", params=_params(a))
            write_outputs(res, Path(a.out) / ph)
            f = res["features"]; f["true_phenotype"] = ph; rows.append(f)
        out = pd.concat(rows)
        out.to_csv(Path(a.out) / "cohort_features.csv", index=False)
        print(out[["sample_id", "true_phenotype", "phenotype_3d", "core_to_margin_ratio",
                   "phenotype_2d_discordance"]].to_string(index=False))


if __name__ == "__main__":
    main()
