"""Run the paper pipeline at reduced cost on a fresh synthetic cohort."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "output",
        type=Path,
        help="New or empty folder for synthetic data and short-run weights",
    )
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error(
            "Choose a new or empty folder to keep checkpoints from different runs separate"
        )
    root = Path(__file__).resolve().parents[1]
    manifest, run = out / "data/manifest.csv", out / "weights"

    def call(module, *values):
        env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
        subprocess.run(
            [sys.executable, "-m", module, *map(str, values)],
            check=True,
            cwd=root,
            env=env,
        )

    call("spatial_scale", "example", out / "data")
    for stage in ("B0", "B2", "G", "D4", "D16", "D32", "selector", "gate"):
        call(
            "spatial_scale.training",
            stage,
            manifest,
            run,
            "--device",
            "cpu",
            "--width",
            8,
            "--groups",
            1,
            "--blocks",
            1,
            "--crop",
            24,
            "--batch",
            3,
            "--pretrain",
            1,
            "--steps",
            1,
            "--validate-every",
            1,
        )
    call(
        "spatial_scale",
        "evaluate",
        manifest,
        out / "diagnostics",
        "--checkpoint",
        run / "B2.pt",
        "--device",
        "cpu",
    )
    call(
        "spatial_scale.studies",
        "policies",
        manifest,
        out / "policies",
        "--run",
        run,
        "--device",
        "cpu",
    )
    call(
        "spatial_scale",
        "restore",
        out / "data/synthetic-test-haze-0-A-x.npy",
        out / "restored.png",
        run,
        "--device",
        "cpu",
        "--action",
        "routed",
    )
    call("spatial_scale.report", out / "summary", out / "diagnostics/per_view.csv")
    print(f"Synthetic functional check completed in {out}")


if __name__ == "__main__":
    main()
