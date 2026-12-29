"""Render Stage 2 Push-T mechanistic localization figures (10_-15_) into our_Research_viz_res/."""

from __future__ import annotations

import argparse
import copy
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


def _alias_scale_keys(obj, mapping: dict[str, str]):
    """Deep-copy report dict renaming scale keys (e.g. '0.003'->'0.001', '0.03'->'0.01') for icwm.plots."""
    if isinstance(obj, dict):
        return {mapping.get(k, k): _alias_scale_keys(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_alias_scale_keys(v, mapping) for v in obj]
    return obj


def _relabel_eps_text(fig: plt.Figure, sm: str, lg: str) -> None:
    """Replace hardcoded 1e-3 / 1e-2 strings on figure text objects with true Push-T scales."""
    if sm == "0.001" and lg == "0.01":
        return
    sm_sci = f"{float(sm):.0e}".replace("e-0", "e-")
    lg_sci = f"{float(lg):.0e}".replace("e-0", "e-")
    sm_tex = f"{sm_sci[0]}\\times 10^{{-{sm_sci[-1]}}}" if sm_sci[0] != "1" else f"10^{{-{sm_sci[-1]}}}"
    lg_tex = f"{lg_sci[0]}\\times 10^{{-{lg_sci[-1]}}}" if lg_sci[0] != "1" else f"10^{{-{lg_sci[-1]}}}"
    # Replace large scale BEFORE small scale so no substring collides
    pairs = [
        ("10^{-2}", lg_tex), ("1e-2", lg_sci),
        ("10^{-3}", sm_tex), ("1e-3", sm_sci),
    ]

    def _fix(s: str) -> str:
        for old, new in pairs:
            s = s.replace(old, new)
        return s

    if fig._suptitle is not None:
        fig._suptitle.set_text(_fix(fig._suptitle.get_text()))
    for ax in fig.axes:
        ax.set_title(_fix(ax.get_title()))
        ax.set_xlabel(_fix(ax.get_xlabel()))
        ax.set_ylabel(_fix(ax.get_ylabel()))
        for t in ax.texts:
            t.set_text(_fix(t.get_text()))
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_text(_fix(t.get_text()))


def plot_pusht_freespace_vs_contact(
    repro: dict, patch: dict, output_path: Path, save_pdf: bool = True
) -> plt.Figure | None:
    free_r = repro["regimes"]["free_space"]
    cont_r = repro["regimes"]["contact"]
    free_p = patch["regimes"]["free_space"]
    cont_p = patch["regimes"]["contact"]
    if free_r.get("skipped") or cont_r.get("skipped"):
        print("[Skip] Fig. 15 skipped because one regime has <3 anchors.")
        return None

    eps_vals = repro["meta"]["eps_grid"]
    sk = [f"{e:g}" for e in eps_vals]
    slbl = [f"ε = {e:.0e}".replace("e-0", "e-") for e in eps_vals]

    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0))
    fig.suptitle(
        f"Push-T Stratified Analysis: Free-Space (n={free_r['n_anchors']}) vs. Contact (n={cont_r['n_anchors']})",
        fontsize=13.5, fontweight="bold", y=0.99,
    )

    ax = axes[0, 0]
    spaces = ["Physical pose", "Pose + velocity", "Pixels", "Embedding (env)", "Embedding (model)"]
    labels = ["Phys\nPose", "Pose+\nVel", "RGB\nPix", "Env\nEmb", "Model\nEmb"]
    fv = [free_r["table6_output_spaces"][s]["gram_change_median"] for s in spaces]
    cv = [cont_r["table6_output_spaces"][s]["gram_change_median"] for s in spaces]
    x = np.arange(len(spaces))
    w = 0.36
    ax.bar(x - w / 2, fv, width=w, color=PALETTE["teal"], label="Free-Space")
    ax.bar(x + w / 2, cv, width=w, color=PALETTE["orange"], label="Contact")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel(f"Cross-Scale $\\|\\tilde{{G}}_{{{slbl[0].split('= ')[1]}}} - \\tilde{{G}}_{{{slbl[2].split('= ')[1]}}}\\|_F$")
    ax.set_title("A. Cross-Scale Gram Change by Output Space")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    xl = np.arange(len(sk))
    ax.plot(xl, [free_r["scales"][k]["D_G_median"] for k in sk], "-o", color=PALETTE["teal"], lw=2.2, label="Free-Space $D_G$")
    ax.plot(xl, [cont_r["scales"][k]["D_G_median"] for k in sk], "-s", color=PALETTE["orange"], lw=2.2, label="Contact $D_G$")
    dg_vals_b = [free_r["scales"][k]["D_G_median"] for k in sk] + [cont_r["scales"][k]["D_G_median"] for k in sk]
    ax.set_ylim(min(dg_vals_b) * 0.85, max(dg_vals_b) * 1.18)
    ax.set_xticks(xl); ax.set_xticklabels(slbl)
    ax.set_ylabel("Median $D_G$ ↓")
    ax.set_title("B. Gram Discrepancy & Held-Out WAPE Across Scales")
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False); ax2.grid(False)
    ax2.plot(xl, [free_r["scales"][k]["wape_model_pct"] for k in sk], "--^", color=PALETTE["blue"], lw=1.9, label="Free-Space WAPE (%)")
    ax2.plot(xl, [cont_r["scales"][k]["wape_model_pct"] for k in sk], "--d", color=PALETTE["crimson"], lw=1.9, label="Contact WAPE (%)")
    ax2.set_ylabel("Model WAPE (%) ↓")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)

    ax = axes[1, 0]
    ax.plot(xl, [free_r["scales"][k]["gain_ratio_median"] for k in sk], "-o", color=PALETTE["teal"], lw=2.2, label="Free-Space Gain")
    ax.plot(xl, [cont_r["scales"][k]["gain_ratio_median"] for k in sk], "-s", color=PALETTE["orange"], lw=2.2, label="Contact Gain")
    ax.plot(xl, [free_r["scales"][k]["cos_signed_median"] for k in sk], "--^", color=PALETTE["blue"], lw=2.0, label="Free-Space $\\cos_{\\mathrm{signed}}$")
    ax.plot(xl, [cont_r["scales"][k]["cos_signed_median"] for k in sk], "--d", color=PALETTE["crimson"], lw=2.0, label="Contact $\\cos_{\\mathrm{signed}}$")
    ax.axhline(1.0, color=PALETTE["gray"], linestyle=":", lw=1.2)
    ax.set_xticks(xl); ax.set_xticklabels(slbl)
    ax.set_ylabel("Gain Ratio / Signed Cosine")
    ax.set_title("C. Gain Attenuation & Signed Jacobian Alignment")
    ax.legend(loc="lower right", fontsize=8.2)

    ax = axes[1, 1]
    if free_p.get("skipped") or cont_p.get("skipped"):
        ax.text(0.5, 0.5, "Insufficient anchors per regime", ha="center", va="center")
    else:
        nl = len(free_p["single_layer_sufficiency"])
        xa = np.arange(nl)
        fs = [free_p["single_layer_sufficiency"][f"L{i}"]["metrics"][sk[2]]["norm_frac_of_full_median"] for i in range(nl)]
        cs = [cont_p["single_layer_sufficiency"][f"L{i}"]["metrics"][sk[2]]["norm_frac_of_full_median"] for i in range(nl)]
        ax.bar(xa - w / 2, fs, width=w, color=PALETTE["teal"], label=f"Free-Space (Σ={sum(fs):.2f})")
        ax.bar(xa + w / 2, cs, width=w, color=PALETTE["orange"], label=f"Contact (Σ={sum(cs):.2f})")
        ax.set_xticks(xa); ax.set_xticklabels([f"L{i}" for i in range(nl)])
        ax.set_ylabel("Sufficiency $\\|J_l^{\\mathrm{suff}}\\| / \\|J_{\\mathrm{full}}\\|$")
        ax.set_title(f"D. AdaLN Single-Layer Sufficiency ({slbl[2]})")
        ax.set_ylim(0, max(max(fs), max(cs)) * 1.28)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 2 Push-T figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    artifacts = REPO_ROOT / "artifacts"
    if args.smoke:
        prefix, out_dir, tag = "smoke_", REPO_ROOT / "our_Research_viz_res" / "smoke", "Push-T (Smoke)"
        repro_path = artifacts / "smoke_pusht_repro.json"
        enc_path = artifacts / "smoke_pusht_stage2_encoder.json"
        pred_path = artifacts / "smoke_pusht_stage2_predictor.json"
        patch_path = artifacts / "patching" / "smoke_pusht_adaln_patch.json"
    elif args.quick:
        prefix, out_dir, tag = "quick_", REPO_ROOT / "our_Research_viz_res" / "quick", "Push-T (Quick)"
        repro_path = artifacts / "quick_pusht_repro.json"
        enc_path = artifacts / "quick_pusht_stage2_encoder.json"
        pred_path = artifacts / "quick_pusht_stage2_predictor.json"
        patch_path = artifacts / "patching" / "quick_pusht_adaln_patch.json"
    else:
        prefix, out_dir, tag = "", REPO_ROOT / "our_Research_viz_res", "Push-T"
        repro_path = artifacts / "pusht_repro_n500.json"
        enc_path = artifacts / "pusht_stage2_encoder.json"
        pred_path = artifacts / "pusht_stage2_predictor.json"
        patch_path = artifacts / "patching" / "pusht_adaln_patch.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    repro = json.loads(repro_path.read_text(encoding="utf-8"))
    enc = json.loads(enc_path.read_text(encoding="utf-8"))
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    patch = json.loads(patch_path.read_text(encoding="utf-8"))

    eps_vals = repro["meta"]["eps_grid"]
    sm, mid, lg = [f"{e:g}" for e in eps_vals]
    alias = {sm: "0.001", mid: "0.003", lg: "0.01"}
    repro_a = _alias_scale_keys(repro, alias)
    enc_a = _alias_scale_keys(enc, alias)
    pred_a = _alias_scale_keys(pred, alias)
    patch_a = _alias_scale_keys(patch, alias)

    def _emit(fname: str, fig: plt.Figure, relabel: bool = True) -> None:
        if relabel:
            _relabel_eps_text(fig, sm, lg)
        _save_figure(fig, out_dir / fname, save_pdf=True)
        plt.close(fig)
        print(f"Saved: {out_dir / fname} (+ .pdf)")

    _emit(f"{prefix}10_pusht_stage2_executive_dashboard.png",
          plot_stage1_mechanistic_dashboard(repro_a, enc_a, pred_a, patch_a, env_name=tag))
    _emit(f"{prefix}11_pusht_baseline_geometry.png",
          plot_baseline_reproduction(repro, reference_targets=None, env_name=tag), relabel=False)
    _emit(f"{prefix}12_pusht_ext1_encoder_scale_curvature.png",
          plot_encoder_scale_curvature(enc_a, env_name=tag))
    _emit(f"{prefix}13_pusht_ext2_ext3_predictor_depth_signed.png",
          plot_predictor_depth_localization(pred_a, env_name=tag))
    _emit(f"{prefix}14_pusht_ext4_adaln_patching_circuit.png",
          plot_adaln_patching_circuit(patch_a, env_name=tag))

    fig15 = plot_pusht_freespace_vs_contact(
        repro, patch, output_path=out_dir / f"{prefix}15_pusht_freespace_vs_contact.png", save_pdf=True
    )
    if fig15 is not None:
        plt.close(fig15)
        print(f"Saved: {out_dir / f'{prefix}15_pusht_freespace_vs_contact.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
