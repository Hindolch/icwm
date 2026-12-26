"""Render all Stage 1 Reacher mechanistic localization figures into our_Research_viz_res/."""

from __future__ import annotations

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

# arXiv:2610.31716 Reacher reference targets (Tables 1, 2, 3)
REACHER_2610_REF = {
    "0.001": {"D_G": 0.465, "theta1_deg": 36.03, "wape_model_pct": 33.2},
    "0.003": {"D_G": 0.308, "theta1_deg": 20.70, "wape_model_pct": 20.6},
    "0.01": {"D_G": 0.141, "theta1_deg": 8.89, "wape_model_pct": 10.3},
}


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    artifacts = REPO_ROOT / "artifacts"
    out_dir = REPO_ROOT / "our_Research_viz_res"
    out_dir.mkdir(parents=True, exist_ok=True)

    repro = json.loads((artifacts / "reacher_2610_repro_n458.json").read_text(encoding="utf-8"))
    enc = json.loads((artifacts / "reacher_stage1_encoder.json").read_text(encoding="utf-8"))
    pred = json.loads((artifacts / "reacher_stage1_predictor.json").read_text(encoding="utf-8"))
    patch = json.loads((artifacts / "patching" / "reacher_adaln_patch.json").read_text(encoding="utf-8"))

    figs = [
        (
            "00_reacher_stage1_executive_dashboard.png",
            plot_stage1_mechanistic_dashboard(
                repro, enc, pred, patch, env_name="Reacher",
                output_path=out_dir / "00_reacher_stage1_executive_dashboard.png",
                save_pdf=True,
            ),
        ),
        (
            "01_reacher_baseline_reproduction_2610.png",
            plot_baseline_reproduction(
                repro, reference_targets=REACHER_2610_REF, env_name="Reacher",
                output_path=out_dir / "01_reacher_baseline_reproduction_2610.png",
                save_pdf=True,
            ),
        ),
        (
            "02_reacher_ext1_encoder_scale_curvature.png",
            plot_encoder_scale_curvature(
                enc, env_name="Reacher",
                output_path=out_dir / "02_reacher_ext1_encoder_scale_curvature.png",
                save_pdf=True,
            ),
        ),
        (
            "03_reacher_ext2_ext3_predictor_depth_signed.png",
            plot_predictor_depth_localization(
                pred, env_name="Reacher",
                output_path=out_dir / "03_reacher_ext2_ext3_predictor_depth_signed.png",
                save_pdf=True,
            ),
        ),
        (
            "04_reacher_ext4_adaln_patching_circuit.png",
            plot_adaln_patching_circuit(
                patch, env_name="Reacher",
                output_path=out_dir / "04_reacher_ext4_adaln_patching_circuit.png",
                save_pdf=True,
            ),
        ),
    ]

    for fname, fig in figs:
        plt.close(fig)
        print(f"Saved: {out_dir / fname} (+ .pdf)")


if __name__ == "__main__":
    main()
