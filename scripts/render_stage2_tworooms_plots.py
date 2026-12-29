"""Render Stage 2 Two-Rooms mechanistic localization figures (16_-21_) into our_Research_viz_res/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from icwm.plots import (
    PALETTE,
    _apply_pub_style,
    _save_figure,
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def plot_tworooms_freespace_vs_collision(
    repro: dict, patch: dict, output_path: Path, save_pdf: bool = True
) -> plt.Figure | None:
    """Side-by-side Free-Space vs. Wall-Contact diagnostic figure (Fig. 21)."""
    free_r, cont_r = repro["regimes"]["free_space"], repro["regimes"]["contact"]
    free_p, cont_p = patch["regimes"]["free_space"], patch["regimes"]["contact"]
    if free_r.get("skipped") or cont_r.get("skipped"):
        print("[Skip] Fig. 21 skipped because one regime has <3 anchors.")
        return None

    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0))
    fig.suptitle(
        f"Two-Rooms Stratified Analysis: Free-Space (n={free_r['n_anchors']}) vs. Wall-Contact (n={cont_r['n_anchors']})",
        fontsize=13.5, fontweight="bold", y=0.99,
    )

    ax = axes[0, 0]
    spaces = ["Physical pose", "Pose + velocity", "Pixels", "Embedding (env)", "Embedding (model)"]
    labels = ["Phys\nPose", "Pose+\nDisp", "RGB\nPix", "Env\nEmb", "Model\nEmb"]
    fv = [free_r["table6_output_spaces"][s]["gram_change_median"] for s in spaces]
    cv = [cont_r["table6_output_spaces"][s]["gram_change_median"] for s in spaces]
    x, w = np.arange(len(spaces)), 0.36
    ax.bar(x - w / 2, fv, width=w, color=PALETTE["teal"], label="Free-Space")
    ax.bar(x + w / 2, cv, width=w, color=PALETTE["orange"], label="Wall-Contact")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Cross-Scale $\\|\\tilde{G}_{10^{-3}} - \\tilde{G}_{10^{-2}}\\|_F$")
    ax.set_title("A. Cross-Scale Gram Change by Output Space")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    sk = ["0.001", "0.003", "0.01"]
    xl = np.arange(len(sk))
    ax.plot(xl, [free_r["scales"][k]["D_G_median"] for k in sk], "-o", color=PALETTE["teal"], lw=2.2, label="Free-Space $D_G$")
    ax.plot(xl, [cont_r["scales"][k]["D_G_median"] for k in sk], "-s", color=PALETTE["orange"], lw=2.2, label="Wall-Contact $D_G$")
    ax.set_xticks(xl); ax.set_xticklabels(["ε = 1e-3", "ε = 3e-3", "ε = 1e-2"])
    ax.set_ylabel("Median $D_G$ ↓")
    ax.set_title("B. Gram Discrepancy & Held-Out WAPE Across Scales")
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False); ax2.grid(False)
    ax2.plot(xl, [free_r["scales"][k]["wape_model_pct"] for k in sk], "--^", color=PALETTE["blue"], lw=1.9, label="Free-Space WAPE (%)")
    ax2.plot(xl, [cont_r["scales"][k]["wape_model_pct"] for k in sk], "--d", color=PALETTE["crimson"], lw=1.9, label="Wall-Contact WAPE (%)")
    ax2.set_ylabel("Model WAPE (%) ↓")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)

    ax = axes[1, 0]
    ax.plot(xl, [free_r["scales"][k]["gain_ratio_median"] for k in sk], "-o", color=PALETTE["teal"], lw=2.2, label="Free-Space Gain")
    ax.plot(xl, [cont_r["scales"][k]["gain_ratio_median"] for k in sk], "-s", color=PALETTE["orange"], lw=2.2, label="Wall-Contact Gain")
    ax.plot(xl, [free_r["scales"][k]["cos_signed_median"] for k in sk], "--^", color=PALETTE["blue"], lw=2.0, label="Free-Space $\\cos_{\\mathrm{signed}}$")
    ax.plot(xl, [cont_r["scales"][k]["cos_signed_median"] for k in sk], "--d", color=PALETTE["crimson"], lw=2.0, label="Wall-Contact $\\cos_{\\mathrm{signed}}$")
    ax.axhline(1.0, color=PALETTE["gray"], linestyle=":", lw=1.2)
    ax.set_xticks(xl); ax.set_xticklabels(["ε = 1e-3", "ε = 3e-3", "ε = 1e-2"])
    ax.set_ylabel("Gain Ratio / Signed Cosine")
    ax.set_title("C. Gain Attenuation & Signed Jacobian Alignment")
    ax.legend(loc="lower right", fontsize=8.2)

    ax = axes[1, 1]
    if free_p.get("skipped") or cont_p.get("skipped"):
        ax.text(0.5, 0.5, "Insufficient anchors per regime", ha="center", va="center")
    else:
        nl = len(free_p["single_layer_sufficiency"])
        xa = np.arange(nl)
        fs = [free_p["single_layer_sufficiency"][f"L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(nl)]
        cs = [cont_p["single_layer_sufficiency"][f"L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(nl)]
        ax.bar(xa - w / 2, fs, width=w, color=PALETTE["teal"], label=f"Free-Space (Σ={sum(fs):.2f})")
        ax.bar(xa + w / 2, cs, width=w, color=PALETTE["orange"], label=f"Wall-Contact (Σ={sum(cs):.2f})")
        ax.set_xticks(xa); ax.set_xticklabels([f"L{i}" for i in range(nl)])
        ax.set_ylabel("Sufficiency $\\|J_l^{\\mathrm{suff}}\\| / \\|J_{\\mathrm{full}}\\|$")
        ax.set_title("D. AdaLN Single-Layer Sufficiency (ε = 1e-2)")
        ax.set_ylim(0, max(max(fs), max(cs)) * 1.24)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 2 Two-Rooms figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    artifacts = REPO_ROOT / "artifacts"
    if args.smoke:
        prefix, out_dir, tag = "smoke_", REPO_ROOT / "our_Research_viz_res" / "smoke", "Two-Rooms (Smoke)"
        repro_path = artifacts / "smoke_tworooms_repro.json"
        enc_path = artifacts / "smoke_tworooms_stage2_encoder.json"
        pred_path = artifacts / "smoke_tworooms_stage2_predictor.json"
        patch_path = artifacts / "patching" / "smoke_tworooms_adaln_patch.json"
    elif args.quick:
        prefix, out_dir, tag = "quick_", REPO_ROOT / "our_Research_viz_res" / "quick", "Two-Rooms (Quick)"
        repro_path = artifacts / "quick_tworooms_repro.json"
        enc_path = artifacts / "quick_tworooms_stage2_encoder.json"
        pred_path = artifacts / "quick_tworooms_stage2_predictor.json"
        patch_path = artifacts / "patching" / "quick_tworooms_adaln_patch.json"
    else:
        prefix, out_dir, tag = "", REPO_ROOT / "our_Research_viz_res", "Two-Rooms"
        repro_path = artifacts / "tworooms_repro_n500.json"
        enc_path = artifacts / "tworooms_stage2_encoder.json"
        pred_path = artifacts / "tworooms_stage2_predictor.json"
        patch_path = artifacts / "patching" / "tworooms_adaln_patch.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    repro = json.loads(repro_path.read_text(encoding="utf-8"))
    enc = json.loads(enc_path.read_text(encoding="utf-8"))
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    patch = json.loads(patch_path.read_text(encoding="utf-8"))

    figs = [
        (f"{prefix}16_tworooms_stage2_executive_dashboard.png", plot_stage1_mechanistic_dashboard(repro, enc, pred, patch, env_name=tag, output_path=out_dir / f"{prefix}16_tworooms_stage2_executive_dashboard.png", save_pdf=True)),
        (f"{prefix}17_tworooms_baseline_geometry.png", plot_baseline_reproduction(repro, reference_targets=None, env_name=tag, output_path=out_dir / f"{prefix}17_tworooms_baseline_geometry.png", save_pdf=True)),
        (f"{prefix}18_tworooms_ext1_encoder_scale_curvature.png", plot_encoder_scale_curvature(enc, env_name=tag, output_path=out_dir / f"{prefix}18_tworooms_ext1_encoder_scale_curvature.png", save_pdf=True)),
        (f"{prefix}19_tworooms_ext2_ext3_predictor_depth_signed.png", plot_predictor_depth_localization(pred, env_name=tag, output_path=out_dir / f"{prefix}19_tworooms_ext2_ext3_predictor_depth_signed.png", save_pdf=True)),
        (f"{prefix}20_tworooms_ext4_adaln_patching_circuit.png", plot_adaln_patching_circuit(patch, env_name=tag, output_path=out_dir / f"{prefix}20_tworooms_ext4_adaln_patching_circuit.png", save_pdf=True)),
    ]
    fig21 = plot_tworooms_freespace_vs_collision(repro, patch, output_path=out_dir / f"{prefix}21_tworooms_freespace_vs_collision.png", save_pdf=True)
    if fig21 is not None:
        figs.append((f"{prefix}21_tworooms_freespace_vs_collision.png", fig21))

    for fname, fig in figs:
        plt.close(fig)
        print(f"Saved: {out_dir / fname} (+ .pdf)")


if __name__ == "__main__":
    main()
