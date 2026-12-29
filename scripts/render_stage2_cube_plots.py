"""Render Stage 2 OGBench Cube mechanistic localization figures into our_Research_viz_res/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icwm.plots import (
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)

CUBE_2610_REF = {
    "0.001": {"D_G": 0.508, "theta1_deg": 41.52, "wape_model_pct": 56.4},
    "0.01": {"D_G": 0.271, "theta1_deg": 20.96},
}

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 2 Cube figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    artifacts = REPO_ROOT / "artifacts"
    if args.smoke:
        prefix = "smoke_"
        out_dir = REPO_ROOT / "our_Research_viz_res" / "smoke"
        repro_path = artifacts / "smoke_cube_2610_repro.json"
        enc_path = artifacts / "smoke_cube_stage2_encoder.json"
        pred_path = artifacts / "smoke_cube_stage2_predictor.json"
        patch_path = artifacts / "patching" / "smoke_cube_adaln_patch.json"
        tag = "OGBench Cube (Smoke)"
    elif args.quick:
        prefix = "quick_"
        out_dir = REPO_ROOT / "our_Research_viz_res" / "quick"
        repro_path = artifacts / "quick_cube_2610_repro.json"
        enc_path = artifacts / "quick_cube_stage2_encoder.json"
        pred_path = artifacts / "quick_cube_stage2_predictor.json"
        patch_path = artifacts / "patching" / "quick_cube_adaln_patch.json"
        tag = "OGBench Cube (Quick)"
    else:
        prefix = ""
        out_dir = REPO_ROOT / "our_Research_viz_res"
        repro_path = artifacts / "cube_2610_repro_n500.json"
        enc_path = artifacts / "cube_stage2_encoder.json"
        pred_path = artifacts / "cube_stage2_predictor.json"
        patch_path = artifacts / "patching" / "cube_adaln_patch.json"
        tag = "OGBench Cube"

    out_dir.mkdir(parents=True, exist_ok=True)
    repro = json.loads(repro_path.read_text(encoding="utf-8"))
    enc = json.loads(enc_path.read_text(encoding="utf-8"))
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    patch = json.loads(patch_path.read_text(encoding="utf-8"))

    figs = [
        (
            f"{prefix}05_cube_stage2_executive_dashboard.png",
            plot_stage1_mechanistic_dashboard(
                repro, enc, pred, patch, env_name=tag,
                output_path=out_dir / f"{prefix}05_cube_stage2_executive_dashboard.png",
                save_pdf=True,
            ),
        ),
        (
            f"{prefix}06_cube_baseline_reproduction_2610.png",
            plot_baseline_reproduction(
                repro, reference_targets=CUBE_2610_REF, env_name=tag,
                output_path=out_dir / f"{prefix}06_cube_baseline_reproduction_2610.png",
                save_pdf=True,
            ),
        ),
        (
            f"{prefix}07_cube_ext1_encoder_scale_curvature.png",
            plot_encoder_scale_curvature(
                enc, env_name=tag,
                output_path=out_dir / f"{prefix}07_cube_ext1_encoder_scale_curvature.png",
                save_pdf=True,
            ),
        ),
        (
            f"{prefix}08_cube_ext2_ext3_predictor_depth_signed.png",
            plot_predictor_depth_localization(
                pred, env_name=tag,
                output_path=out_dir / f"{prefix}08_cube_ext2_ext3_predictor_depth_signed.png",
                save_pdf=True,
            ),
        ),
        (
            f"{prefix}09_cube_ext4_adaln_patching_circuit.png",
            plot_adaln_patching_circuit(
                patch, env_name=tag,
                output_path=out_dir / f"{prefix}09_cube_ext4_adaln_patching_circuit.png",
                save_pdf=True,
            ),
        ),
    ]

    for fname, fig in figs:
        plt.close(fig)
        print(f"Saved: {out_dir / fname} (+ .pdf)")


if __name__ == "__main__":
    main()
