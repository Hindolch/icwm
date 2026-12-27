"""Publication-grade visualizations for Local Action Geometry & Mechanistic Localization.

Environment-agnostic plotting utilities for WorldModelLens supporting Reacher,
OGBench Cube, Push-T, and any action-conditioned JEPA world model:

* :func:`plot_baseline_reproduction` — Baseline ``D_G``, ``theta_1`` (+ optional ``Top-k``),
  signed alignment, and held-out WAPE across perturbation scales vs. null references / paper targets.
* :func:`plot_encoder_scale_curvature` — Depth-wise cross-scale Gram fragility from
  physical pose & RGB pixels through ViT patch tokens, CLS blocks, SIGReg projector,
  and sub-pixel blur diagnostics.
* :func:`plot_predictor_depth_localization` — Predictor raw hidden-state Gram,
  Logit-Lens gain integration, signed Jacobian alignment, condition number ``kappa``,
  and WAPE across ``act.embed -> L0..L5 -> norm -> out_proj``.
* :func:`plot_adaln_patching_circuit` — AdaLN single-layer sufficiency vs. necessity
  (additive superposition), prefix/suffix write curves, directional alignment, gate
  ablation, and non-oracle calibration-split steering.
* :func:`plot_stage1_mechanistic_dashboard` — Single 4-panel executive summary figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
except ImportError:  # pragma: no cover
    matplotlib = None
    plt = None
    Figure = Any  # type: ignore[misc, assignment]


# Colorblind-safe publication palette (Okabe-Ito / Paul Tol inspired)
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "teal": "#009E73",
    "purple": "#7E57C2",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "crimson": "#C62828",
    "slate": "#455A64",
    "gray": "#90A4AE",
    "light_gray": "#ECEFF1",
}


def _apply_pub_style() -> None:
    if plt is None:
        raise ImportError("matplotlib is required for action_geometry_plots.")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CFD8DC",
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_figure(
    fig: Figure,
    output_path: Optional[Union[str, Path]],
    save_pdf: bool = False,
    dpi: int = 300,
) -> None:
    if output_path is None:
        return
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    if save_pdf and p.suffix.lower() != ".pdf":
        fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")


def _ci_err(meds: Sequence[float], cis: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.asarray(meds, dtype=np.float64)
    lo = np.array([c[0] for c in cis], dtype=np.float64)
    hi = np.array([c[1] for c in cis], dtype=np.float64)
    return np.vstack([np.maximum(m - lo, 0.0), np.maximum(hi - m, 0.0)])


# ---------------------------------------------------------------------------
# 1. Baseline Reproduction (arXiv:2610.31716 Parity)
# ---------------------------------------------------------------------------


def plot_baseline_reproduction(
    repro_report: Dict[str, Any],
    reference_targets: Optional[Dict[str, Dict[str, float]]] = None,
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """Plot reproduced Local Action Geometry metrics across perturbation scales.

    Args:
        repro_report: Parsed JSON from ``reproduce_reacher_2610.py`` (or Cube equivalent).
        reference_targets: Optional dict mapping scale key (e.g. ``'0.001'``) to paper
            reference values (``D_G``, ``theta1_deg``, ``wape_model_pct``).
        env_name: Environment label for titles.
        output_path: Optional PNG/PDF output path.
        save_pdf: Also save a sibling ``.pdf`` alongside PNG.
    """
    _apply_pub_style()
    scales_dict = repro_report["scales"]
    scale_keys = sorted(scales_dict.keys(), key=lambda k: float(k))
    scale_labels = [f"{float(k):g}" for k in scale_keys]
    x = np.arange(len(scale_keys))
    n_anc = repro_report.get("meta", {}).get("n_anchors", "?")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    fig.suptitle(
        f"Baseline Reproduction of Local Action Geometry on {env_name} (N={n_anc})",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: D_G + null calibration references
    ax = axes[0]
    dg = [scales_dict[k]["D_G_median"] for k in scale_keys]
    dg_ci = [scales_dict[k]["D_G_ci95"] for k in scale_keys]
    d_iso = [scales_dict[k]["D_iso_median"] for k in scale_keys]
    d_shuf = [scales_dict[k]["D_shuffle_median"] for k in scale_keys]
    d_rot = [scales_dict[k]["D_rot_median"] for k in scale_keys]

    ax.errorbar(
        x, dg, yerr=_ci_err(dg, dg_ci), fmt="-o", color=PALETTE["blue"],
        linewidth=2.3, markersize=7, capsize=4, label="LeWM (ours, 95% CI)", zorder=5,
    )
    ax.plot(x, d_iso, "--s", color=PALETTE["amber"], linewidth=1.6, markersize=5.5, label="Isotropic null")
    ax.plot(x, d_shuf, ":^", color=PALETTE["slate"], linewidth=1.6, markersize=5.5, label="Shuffle null")
    ax.plot(x, d_rot, "-.d", color=PALETTE["gray"], linewidth=1.5, markersize=5, label="Haar rotation null")
    if reference_targets:
        rx = [i for i, k in enumerate(scale_keys) if k in reference_targets and "D_G" in reference_targets[k]]
        ry = [reference_targets[scale_keys[i]]["D_G"] for i in rx]
        if rx:
            ax.scatter(
                rx, ry, marker="*", s=130, color=PALETTE["crimson"], zorder=6,
                label="2610.31716 target",
            )
    for xi, yi in zip(x, dg):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, -17),
                    ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {lbl}" for lbl in scale_labels])
    ax.set_ylabel("Normalized Gram Discrepancy  $D_G$  ↓")
    ax.set_ylim(0, max(0.1, max(d_rot), max(d_shuf), max(dg)) * 1.18)
    ax.set_title("A. Gram Discrepancy vs. Null Baselines")
    ax.legend(loc="lower left", fontsize=8.2)

    # Panel B: Top-1 Principal Angle (+ optional Top-2) & Signed Jacobian Alignment
    ax = axes[1]
    th = [scales_dict[k]["theta1_median_deg"] for k in scale_keys]
    th_ci = [scales_dict[k]["theta1_ci95_deg"] for k in scale_keys]
    cos_s = [scales_dict[k]["cos_signed_median"] for k in scale_keys]
    c1_s = [scales_dict[k]["c1_signed_median"] for k in scale_keys]

    l1 = ax.errorbar(
        x, th, yerr=_ci_err(th, th_ci), fmt="-o", color=PALETTE["orange"],
        linewidth=2.3, markersize=7, capsize=4, label="Top-1 angle $\\theta_1$ (°) ↓",
    )
    has_topk = all(
        "topk_angle_median_deg" in scales_dict[k] and scales_dict[k]["topk_angle_median_deg"] is not None
        for k in scale_keys
    )
    if has_topk:
        tk = [scales_dict[k]["topk_angle_median_deg"] for k in scale_keys]
        ax.plot(x, tk, "-.^", color=PALETTE["amber"], linewidth=1.8, markersize=5.5, label="Top-2 max angle (°) ↓")
    if reference_targets:
        rx = [i for i, k in enumerate(scale_keys) if k in reference_targets and "theta1_deg" in reference_targets[k]]
        ry = [reference_targets[scale_keys[i]]["theta1_deg"] for i in rx]
        if rx:
            ax.scatter(rx, ry, marker="*", s=130, color=PALETTE["crimson"], zorder=6, label="2610.31716 $\\theta_1$")
    for xi, yi in zip(x, th):
        ax.annotate(f"{yi:.1f}°", (xi, yi), textcoords="offset points", xytext=(0, -17),
                    ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["orange"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {lbl}" for lbl in scale_labels])
    ax.set_ylabel("Principal Angle (°) ↓", color=PALETTE["orange"])
    ax.set_ylim(0, max(1.0, max(th)) * 1.32)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(x, cos_s, "--s", color=PALETTE["teal"], linewidth=2.0, markersize=6, label="Signed $\\cos_{\\mathrm{signed}}$ ↑")
    l3 = ax2.plot(x, c1_s, ":^", color=PALETTE["purple"], linewidth=2.0, markersize=6, label="Top-eig signed $c_1$ ↑")
    ax2.set_ylabel("Signed Jacobian Cosine ↑", color=PALETTE["teal"])
    min_c = min(min(cos_s), min(c1_s))
    ax2.set_ylim(min(-0.1, min_c - 0.15) if min_c < 0.55 else 0.55, 1.05)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="lower center", fontsize=8.0)
    ax.set_title("B. Principal Angle & Signed Alignment")

    # Panel C: Held-out WAPE grouped bars
    ax = axes[2]
    w_env = [scales_dict[k]["wape_env_pct"] for k in scale_keys]
    w_iso = [scales_dict[k]["wape_iso_pct"] for k in scale_keys]
    w_mod = [scales_dict[k]["wape_model_pct"] for k in scale_keys]
    w_ora = [scales_dict[k]["wape_oracle_pct"] for k in scale_keys]

    w = 0.19
    ax.bar(x - 1.5 * w, w_env, width=w, color=PALETTE["teal"], label="Env Gram (floor)")
    ax.bar(x - 0.5 * w, w_iso, width=w, color=PALETTE["amber"], label="Isotropic")
    ax.bar(x + 0.5 * w, w_mod, width=w, color=PALETTE["blue"], label="LeWM Model")
    ax.bar(x + 1.5 * w, w_ora, width=w, color=PALETTE["sky"], label="Oracle Gain")
    if reference_targets:
        rx = [i + 0.5 * w for i, k in enumerate(scale_keys) if k in reference_targets and "wape_model_pct" in reference_targets[k]]
        ry = [reference_targets[scale_keys[i]]["wape_model_pct"] for i, k in enumerate(scale_keys) if k in reference_targets and "wape_model_pct" in reference_targets[k]]
        if rx:
            ax.scatter(rx, ry, marker="*", s=110, color=PALETTE["crimson"], zorder=6, label="2610.31716 Model")

    for xi, ym in zip(x, w_mod):
        ax.text(xi + 0.5 * w, ym + 0.8, f"{ym:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {lbl}" for lbl in scale_labels])
    ax.set_ylabel("Held-Out Directional WAPE (%) ↓")
    ax.set_ylim(0, max(1.0, max(w_mod), max(w_iso)) * 1.25)
    ax.set_title("C. Held-Out 8-Direction Response WAPE")
    ax.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 2. Extension 1 — Encoder-Depth Scale-Curvature Localization
# ---------------------------------------------------------------------------


def plot_encoder_scale_curvature(
    enc_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """Plot Extension 1 encoder-depth cross-scale fragility (Patch vs CLS + Blur)."""
    _apply_pub_style()
    n_anc = enc_report.get("provenance", {}).get("n_anchors", "?")
    pre = {r["stage"]: r for r in enc_report["pre_encoder"]}
    patch_rows = enc_report["patch_tokens"]
    cls_rows = enc_report["cls_tokens"]
    blur_rows = enc_report["blur_diagnostic"]

    # Unified x-axis: 0=Pose, 1=Pixels, 2=PatchEmb, 3..14=L0..L11, 15=Norm, 16=Proj
    labels = ["Pose", "Pix", "PE"] + [f"L{i}" for i in range(12)] + ["Norm", "Proj"]
    x_all = np.arange(len(labels))

    # Patch-token curve: x = 2..15 (14 stages)
    x_patch = np.arange(2, 2 + len(patch_rows))
    dg_patch = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in patch_rows]
    dg_patch_ci = [r["cross_scale_1e3_to_1e2"]["gram_change_ci95"] for r in patch_rows]
    rot_patch = [r["cross_scale_1e3_to_1e2"]["top1_rot_median_deg"] for r in patch_rows]
    mod12_patch = [r["per_eps"]["0.01"]["D_G_vs_model_median"] for r in patch_rows]

    # CLS-token curve: x = 3..16 (14 stages: L0..L11, Norm, enc.proj)
    x_cls = np.arange(3, 3 + len(cls_rows))
    dg_cls = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in cls_rows]
    dg_cls_ci = [r["cross_scale_1e3_to_1e2"]["gram_change_ci95"] for r in cls_rows]
    rot_cls = [r["cross_scale_1e3_to_1e2"]["top1_rot_median_deg"] for r in cls_rows]
    mod12_cls = [r["per_eps"]["0.01"]["D_G_vs_model_median"] for r in cls_rows]
    mod13_cls = [r["per_eps"]["0.001"]["D_G_vs_model_median"] for r in cls_rows]
    kap13_cls = [r["per_eps"]["0.001"]["kappa_median"] for r in cls_rows]
    kap12_cls = [r["per_eps"]["0.01"]["kappa_median"] for r in cls_rows]

    fig = plt.figure(figsize=(17.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.36, wspace=0.26)
    fig.suptitle(
        f"Extension 1: Localizing Cross-Scale Curvature Jump Inside LeWM's ViT-tiny Encoder ({env_name}, N={n_anc})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A (top-left): Cross-Scale Gram Change ||G(1e-3) - G(1e-2)||_F
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(11.5, 16.4, color=PALETTE["orange"], alpha=0.09, label="Late-CLS + SIGReg region")
    pose_dg = pre["phys.pose"]["cross_scale_1e3_to_1e2"]["gram_change_median"]
    pix_dg = pre["rgb.pixels"]["cross_scale_1e3_to_1e2"]["gram_change_median"]
    ax.scatter([0, 1], [pose_dg, pix_dg],
               color=PALETTE["slate"], s=65, zorder=6, label="Physical pose / RGB pixels")
    ax.plot(x_patch, dg_patch, "-s", color=PALETTE["teal"], linewidth=2.1, markersize=5,
            label="Patch tokens (256×192)")
    ax.fill_between(x_patch, [c[0] for c in dg_patch_ci], [c[1] for c in dg_patch_ci],
                    color=PALETTE["teal"], alpha=0.16)
    ax.plot(x_cls, dg_cls, "-o", color=PALETTE["orange"], linewidth=2.4, markersize=5.5,
            label="CLS token → SIGReg proj (192-d)")
    ax.fill_between(x_cls, [c[0] for c in dg_cls_ci], [c[1] for c in dg_cls_ci],
                    color=PALETTE["orange"], alpha=0.18)

    y_max_a = max(max(dg_cls), max(dg_patch), pix_dg) * 1.22
    ax.annotate(f"Patch tokens\n({dg_patch[0]:.2f} → {dg_patch[-1]:.2f})",
                xy=(10, dg_patch[min(8, len(dg_patch) - 1)]),
                xytext=(4.5, max(0.02, min(dg_patch) * 0.4)),
                fontsize=8.6, color=PALETTE["teal"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
    ax.annotate(f"SIGReg Proj\n{dg_cls[-1]:.3f}", xy=(16, dg_cls[-1]), xytext=(12.3, dg_cls[-1] * 0.94),
                fontsize=8.8, color=PALETTE["orange"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.2))
    ax.set_xticks(x_all)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Cross-Scale Gram Change $\\|\\tilde{G}_{10^{-3}} - \\tilde{G}_{10^{-2}}\\|_F$")
    ax.set_ylim(-0.02, max(0.48, y_max_a))
    ax.set_title("A. Cross-Scale Gram Change Across Encoder Depth")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel B (top-right): Cross-Scale Rotation vs Pixel-to-Pose Handoff (D_G vs Model)
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(11.5, 16.4, color=PALETTE["orange"], alpha=0.09)
    ax.plot(x_patch, rot_patch, "-s", color=PALETTE["teal"], linewidth=1.9, markersize=4.8,
            label="Patch tokens: cross-scale rot (°)")
    ax.plot(x_cls, rot_cls, "-o", color=PALETTE["crimson"], linewidth=2.3, markersize=5.5,
            label="CLS token: cross-scale rot (°)")
    peak_rot_idx = int(np.argmax(rot_cls))
    peak_rot_x = x_cls[peak_rot_idx]
    peak_rot_lbl = labels[int(peak_rot_x)]
    ax.annotate(f"Peak {rot_cls[peak_rot_idx]:.1f}°\n({peak_rot_lbl})",
                xy=(peak_rot_x, rot_cls[peak_rot_idx]),
                xytext=(max(3.5, peak_rot_x - 4.5), rot_cls[peak_rot_idx] * 0.96),
                fontsize=8.6, color=PALETTE["crimson"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2))
    ax.set_xticks(x_all)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Cross-Scale Top-1 Rotation (°)", color=PALETTE["crimson"])
    ax.set_ylim(0, max(1.0, max(rot_cls), max(rot_patch)) * 1.20)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x_cls, mod12_cls, "--^", color=PALETTE["blue"], linewidth=2.1, markersize=5.5,
             label="$D_G$(Model, Stage) at ε=1e-2 ↓")
    pose_vs_mod = pre["phys.pose"]["per_eps"]["0.01"]["D_G_vs_model_median"]
    ax2.axhline(pose_vs_mod, color=PALETTE["blue"],
                linestyle=":", linewidth=1.4, label=f"$D_G$(Model, Phys Pose) = {pose_vs_mod:.3f}")
    ax2.set_ylabel("$D_G$ vs. Frozen Model (ε=1e-2) ↓", color=PALETTE["blue"])
    ax2.set_ylim(0.0, max(1.0, max(mod12_cls) * 1.12))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.9)
    ax.set_title("B. Late-CLS Pixel-to-Pose Handoff & Scale Rotation")

    # Panel C (bottom-left): Condition number kappa across CLS depth
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(14.5, 16.4, color=PALETTE["purple"], alpha=0.10, label="SIGReg Proj stage")
    ax.plot(x_cls, kap13_cls, "-o", color=PALETTE["purple"], linewidth=2.2, markersize=5.5, label="CLS κ (ε = 1e-3)")
    ax.plot(x_cls, kap12_cls, "--s", color=PALETTE["sky"], linewidth=2.0, markersize=5.0, label="CLS κ (ε = 1e-2)")
    pose_kap = pre["phys.pose"]["per_eps"]["0.001"]["kappa_median"]
    ax.axhline(pose_kap, color=PALETTE["slate"],
               linestyle=":", linewidth=1.5, label=f"Physical pose κ = {pose_kap:.2g}")
    ax.annotate(f"Proj: {kap13_cls[-2]:.2g} → {kap13_cls[-1]:.2g}", xy=(16, kap13_cls[-1]),
                xytext=(10.5, max(kap13_cls[-1], kap12_cls[-1]) * 1.05),
                fontsize=8.6, color=PALETTE["purple"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.2))
    ax.set_xticks(x_cls)
    ax.set_xticklabels(labels[3:], fontsize=8.2)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$")
    if max(max(kap13_cls), max(kap12_cls)) > 50.0:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, max(1.0, max(kap13_cls), max(kap12_cls), pose_kap) * 1.22)
    ax.set_title("C. Condition Number Across CLS Depth & SIGReg Projector")
    ax.legend(loc="best", fontsize=8.2)

    # Panel D (bottom-right): Sub-Pixel Gaussian Blur Diagnostic
    ax = fig.add_subplot(gs[1, 1])
    proj_row = cls_rows[-1]
    sigmas = ["Raw\n(σ=0)"] + [f"Blur\nσ={r['stage'].split('=')[1].split(')')[0]} px" for r in blur_rows]
    b_dg_cs = [proj_row["cross_scale_1e3_to_1e2"]["gram_change_median"]] + [
        r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in blur_rows
    ]
    b_dg_mod13 = [proj_row["per_eps"]["0.001"]["D_G_vs_model_median"]] + [
        r["per_eps"]["0.001"]["D_G_vs_model_median"] for r in blur_rows
    ]
    b_dg_mod12 = [proj_row["per_eps"]["0.01"]["D_G_vs_model_median"]] + [
        r["per_eps"]["0.01"]["D_G_vs_model_median"] for r in blur_rows
    ]
    xb = np.arange(len(sigmas))
    w = 0.25
    ax.bar(xb - w, b_dg_cs, width=w, color=PALETTE["orange"], label="Cross-scale $\\Delta \\tilde{G}$ (1e-3→1e-2)")
    ax.bar(xb, b_dg_mod13, width=w, color=PALETTE["blue"], label="$D_G$(Model, Env) at ε=1e-3")
    ax.bar(xb + w, b_dg_mod12, width=w, color=PALETTE["teal"], label="$D_G$(Model, Env) at ε=1e-2")
    for xi, v1, v2 in zip(xb, b_dg_cs, b_dg_mod13):
        ax.text(xi - w, v1 + 0.008, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["orange"], fontweight="bold")
        ax.text(xi, v2 + 0.008, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue"], fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(sigmas)
    ax.set_ylabel("Gram Discrepancy")
    ax.set_ylim(0, max(0.1, max(b_dg_mod13), max(b_dg_cs)) * 1.34)
    pct_drop = (b_dg_cs[0] - min(b_dg_cs[1:])) / max(b_dg_cs[0], 1e-12) * 100.0
    ax.set_title(f"D. Sub-Pixel Blur Removes Up to {pct_drop:.0f}% of Scale Fragility")
    ax.legend(loc="upper right", fontsize=8.0)

    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 3. Extensions 2 & 3 — Predictor-Depth Localization & Signed Alignment
# ---------------------------------------------------------------------------


def plot_predictor_depth_localization(
    pred_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """Plot Extensions 2 & 3 predictor-depth raw Gram, Logit-Lens gain, signed alignment, kappa & WAPE."""
    _apply_pub_style()
    n_anc = pred_report.get("provenance", {}).get("n_anchors", "?")
    raw = pred_report["raw_hidden"]
    logit = pred_report["logit_lens_all"]

    raw_keys = list(raw.keys())
    raw_labels = [
        k.replace("pred.blocks.", "L").replace(".resid_post", "")
        .replace("act.embed", "Act\nEmb").replace("pred.norm", "Pred\nNorm").replace("pred.out_proj", "Pred\nProj")
        for k in raw_keys
    ]
    xr = np.arange(len(raw_keys))

    logit_keys = [k for k in logit.keys() if k != "pred.out_proj"]  # L0..L5 (L5 logit_lens == out_proj)
    logit_labels = [f"L{i}" for i in range(len(logit_keys))]
    xl = np.arange(len(logit_keys))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    fig.suptitle(
        f"Extensions 2 & 3: Predictor-Depth Action Geometry, Gain Integration & Signed Alignment ({env_name}, N={n_anc})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Raw hidden-state Gram D_G vs Env(1e-3), Env(1e-2), and Phys Pose
    ax = axes[0, 0]
    dg13 = [raw[k]["per_eps"]["0.001"]["D_G_median"] for k in raw_keys]
    dg12 = [raw[k]["per_eps"]["0.01"]["D_G_median"] for k in raw_keys]
    dg_pose = [raw[k]["per_eps"]["0.01"]["D_G_vs_pose_median"] for k in raw_keys]
    ax.plot(xr, dg13, "-o", color=PALETTE["orange"], linewidth=2.2, markersize=6, label="Raw vs Env (ε=1e-3)")
    ax.plot(xr, dg12, "-s", color=PALETTE["blue"], linewidth=2.2, markersize=6, label="Raw vs Env (ε=1e-2)")
    ax.plot(xr, dg_pose, "--^", color=PALETTE["teal"], linewidth=2.2, markersize=6, label="Raw vs Phys Pose")
    drop_l0 = (dg_pose[0] - dg_pose[1]) / max(dg_pose[0], 1e-12) * 100.0
    ax.annotate(f"L0 pose change:\n{dg_pose[0]:.3f} → {dg_pose[1]:.3f}\n({drop_l0:+.0f}%)",
                xy=(1, dg_pose[1]), xytext=(2.0, max(dg_pose[0], dg13[0]) * 0.55),
                fontsize=8.6, color=PALETTE["teal"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.3))
    ax.set_xticks(xr)
    ax.set_xticklabels(raw_labels, fontsize=8.8)
    ax.set_ylabel("Raw Hidden-State $D_G$ ↓")
    ax.set_ylim(0, max(0.1, max(dg13), max(dg12), max(dg_pose)) * 1.22)
    ax.set_title("A. Raw Hidden-State Discrepancy Across Predictor Depth")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel B: Logit-Lens Linear Gain Integration & Signed Jacobian Alignment
    ax = axes[0, 1]
    g12 = [logit[k]["per_eps"]["0.01"]["gain_ratio_median"] for k in logit_keys]
    g13 = [logit[k]["per_eps"]["0.001"]["gain_ratio_median"] for k in logit_keys]
    cos12 = [logit[k]["per_eps"]["0.01"]["cos_signed_median"] for k in logit_keys]
    c1_12 = [logit[k]["per_eps"]["0.01"]["c1_signed_median"] for k in logit_keys]
    cos13 = [logit[k]["per_eps"]["0.001"]["cos_signed_median"] for k in logit_keys]

    ax.plot(xl, g12, "-o", color=PALETTE["blue"], linewidth=2.4, markersize=6.5, label="Gain $S^{(l)}/S^{env}$ (ε=1e-2)")
    ax.plot(xl, g13, "--o", color=PALETTE["sky"], linewidth=2.0, markersize=5.5, label="Gain $S^{(l)}/S^{env}$ (ε=1e-3)")
    ax.plot(xl, cos12, "-s", color=PALETTE["teal"], linewidth=2.3, markersize=6, label="Signed $\\cos_{\\mathrm{signed}}$ (ε=1e-2)")
    ax.plot(xl, c1_12, ":^", color=PALETTE["purple"], linewidth=2.2, markersize=6, label="Top-eig signed $c_1$ (ε=1e-2)")
    ax.plot(xl, cos13, "-.d", color=PALETTE["orange"], linewidth=1.9, markersize=5.5, label="Signed $\\cos_{\\mathrm{signed}}$ (ε=1e-3)")
    ax.axhline(1.0, color=PALETTE["gray"], linestyle=":", linewidth=1.2)
    ax.axhline(0.0, color=PALETTE["slate"], linestyle=":", linewidth=0.9, alpha=0.5)
    for xi, gi in zip(xl, g12):
        ax.annotate(f"{gi:.2f}", (xi, gi), textcoords="offset points", xytext=(-13, 6),
                    ha="center", fontsize=8.2, color=PALETTE["blue"], fontweight="bold")
    ax.set_xticks(xl)
    ax.set_xticklabels(logit_labels)
    ax.set_xlabel("Predictor Residual Block (via Frozen Logit-Lens)")
    ax.set_ylabel("Gain Ratio / Signed Cosine ↑")
    min_y_b = min(min(cos12), min(c1_12), min(cos13), 0.0)
    max_y_b = max(max(g12), max(g13), 1.0)
    ax.set_ylim(min(0.0, min_y_b - 0.1), max(1.08, max_y_b * 1.12))
    ax.set_title("B. Gain Integration & Signed Jacobian Alignment")
    ax.legend(loc="best", fontsize=8.0)

    # Panel C: Condition Number kappa across predictor depth
    ax = axes[1, 0]
    kap_raw = [raw[k]["per_eps"]["0.01"]["kappa_median"] for k in raw_keys]
    ax.axvspan(len(raw_keys) - 1.5, len(raw_keys) - 0.6, color=PALETTE["purple"], alpha=0.12,
               label=f"pred_proj ({kap_raw[-2]:.2g} → {kap_raw[-1]:.2g})")
    ax.bar(xr, kap_raw, color=[PALETTE["gray"]] + [PALETTE["blue"]] * (len(raw_keys) - 3) + [PALETTE["sky"], PALETTE["purple"]], width=0.62)
    for xi, ki in zip(xr, kap_raw):
        lbl = f"{ki:.2f}" if ki < 100 else f"{ki:.0f}"
        ax.text(xi, ki * 1.03 if max(kap_raw) > 50 else ki + 0.09, lbl,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(raw_labels, fontsize=8.8)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$")
    if max(kap_raw) > 50.0:
        ax.set_yscale("log")
        ax.set_ylim(1.0, max(kap_raw) * 2.2)
    else:
        ax.set_ylim(0, max(1.0, max(kap_raw)) * 1.22)
    ax.set_title("C. Condition Number Across Predictor Depth & Out-Proj")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel D: Held-Out WAPE (Raw vs Oracle-Gain) across Logit-Lens depth
    ax = axes[1, 1]
    w12_raw = [logit[k]["per_eps"]["0.01"]["wape_raw_pct"] for k in logit_keys]
    w12_ora = [logit[k]["per_eps"]["0.01"]["wape_oracle_pct"] for k in logit_keys]
    w13_raw = [logit[k]["per_eps"]["0.001"]["wape_raw_pct"] for k in logit_keys]
    w13_ora = [logit[k]["per_eps"]["0.001"]["wape_oracle_pct"] for k in logit_keys]

    ax.plot(xl, w12_raw, "-o", color=PALETTE["blue"], linewidth=2.3, markersize=6.5, label="Raw WAPE (ε=1e-2)")
    ax.plot(xl, w12_ora, "--o", color=PALETTE["teal"], linewidth=2.1, markersize=6, label="Oracle-Gain WAPE (ε=1e-2)")
    ax.plot(xl, w13_raw, "-s", color=PALETTE["orange"], linewidth=2.1, markersize=6, label="Raw WAPE (ε=1e-3)")
    ax.plot(xl, w13_ora, "--s", color=PALETTE["amber"], linewidth=1.9, markersize=5.5, label="Oracle-Gain WAPE (ε=1e-3)")
    best_ora_i = int(np.argmin(w12_ora))
    ax.annotate(f"Best Oracle ε=1e-2\nL{best_ora_i}: {w12_ora[best_ora_i]:.1f}% (L{len(logit_keys)-1}: {w12_ora[-1]:.1f}%)",
                xy=(best_ora_i, w12_ora[best_ora_i]),
                xytext=(max(0.5, best_ora_i), max(w12_ora[best_ora_i] + 10.0, 14.5)),
                fontsize=8.3, color=PALETTE["teal"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
    ax.set_xticks(xl)
    ax.set_xticklabels(logit_labels)
    ax.set_xlabel("Predictor Residual Block (via Frozen Logit-Lens)")
    ax.set_ylabel("Held-Out Directional WAPE (%) ↓")
    ax.set_ylim(0, max(max(w12_raw), max(w13_raw), 100.0) * 1.05)
    ax.set_title("D. Held-Out WAPE Across Depth (Raw vs. Oracle-Gain)")
    ax.legend(loc="upper right", fontsize=8.1)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 4. Extension 4 — Causal AdaLN Action-Path Patching Circuit
# ---------------------------------------------------------------------------


def plot_adaln_patching_circuit(
    patch_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """Plot Extension 4 AdaLN necessity/sufficiency superposition, prefix/suffix, and steering."""
    _apply_pub_style()
    n_anc = patch_report.get("provenance", {}).get("n_anchors", "?")
    suff = patch_report["single_layer_sufficiency"]
    nec = patch_report["single_layer_necessity"]
    pref = patch_report["cumulative_prefix"]
    sufx = patch_report["cumulative_suffix"]
    gabl = patch_report["single_layer_gate_ablation"]
    full = patch_report["full_model"]["metrics"]
    steer = patch_report["non_oracle_adaln_steering"]

    n_layers = len(suff)
    layers = [f"L{i}" for i in range(n_layers)]
    x = np.arange(n_layers)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    fig.suptitle(
        f"Extension 4: Causal AdaLN Action-Path Patching Circuit ({env_name}, N={n_anc})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Sufficiency norm fraction vs Necessity loss (1 - drop_L)
    ax = axes[0, 0]
    suff_norm = [suff[f"L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(n_layers)]
    nec_loss = [1.0 - nec[f"drop_L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(n_layers)]
    w = 0.35
    ax.bar(x - w / 2, suff_norm, width=w, color=PALETTE["blue"], label="Sufficiency: $\\|J_l^{\\mathrm{suff}}\\| / \\|J_{\\mathrm{full}}\\|$")
    ax.bar(x + w / 2, nec_loss, width=w, color=PALETTE["orange"], label="Necessity loss: $1 - \\|J_{-l}\\| / \\|J_{\\mathrm{full}}\\|$")
    for xi, s_v, n_v in zip(x, suff_norm, nec_loss):
        ax.text(xi - w / 2 - 0.03, s_v + 0.005, f"{s_v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["blue"])
        ax.text(xi + w / 2 + 0.03, n_v + 0.005, f"{n_v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["orange"])
    top2 = sorted(range(n_layers), key=lambda i: suff_norm[i], reverse=True)[:2]
    for idx_t in top2:
        ax.axvspan(idx_t - 0.45, idx_t + 0.45, color=PALETTE["amber"], alpha=0.12)
    top2_lbl = "+".join(f"L{i}" for i in sorted(top2))
    top2_pct = sum(suff_norm[i] for i in top2) * 100.0
    ax.text(
        0.03, 0.84,
        f"Σ Sufficiency = {sum(suff_norm):.3f}\nΣ Necessity   = {sum(nec_loss):.3f}\nTop-2 ({top2_lbl}) = {top2_pct:.1f}%",
        transform=ax.transAxes, fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E1", edgecolor=PALETTE["amber"]),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Fraction of Full Action Jacobian Norm")
    ax.set_ylim(0, max(0.1, max(suff_norm), max(nec_loss)) * 1.38)
    ax.set_title(f"A. Layer-Wise Sufficiency vs. Necessity (Peak: {top2_lbl})")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Cumulative Prefix (0..k) & Suffix (k..n_layers-1) Gain and WAPE
    ax = axes[0, 1]
    pref_norm = [pref[f"0..{k}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for k in range(n_layers)]
    sufx_norm = [sufx[f"{k}..{n_layers-1}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for k in range(n_layers)]
    pref_w12 = [pref[f"0..{k}"]["metrics"]["0.01"]["wape_raw_pct"] for k in range(n_layers)]
    sufx_w12 = [sufx[f"{k}..{n_layers-1}"]["metrics"]["0.01"]["wape_raw_pct"] for k in range(n_layers)]

    ax.plot(x, pref_norm, "-o", color=PALETTE["blue"], linewidth=2.3, markersize=6.5, label="Prefix {0..k}: $\\|J\\|/\\|J_{\\mathrm{full}}\\|$ ↑")
    ax.plot(x, sufx_norm, "--s", color=PALETTE["teal"], linewidth=2.3, markersize=6, label=f"Suffix {{k..{n_layers-1}}}: $\\|J\\|/\\|J_{{\\mathrm{{full}}}}\\|$ ↑")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in range(n_layers)])
    ax.set_ylabel("Cumulative Jacobian Norm Fraction ↑", color=PALETTE["blue"])
    ax.set_ylim(0, max(1.12, max(max(pref_norm), max(sufx_norm)) * 1.12))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, pref_w12, "-^", color=PALETTE["orange"], linewidth=1.9, markersize=5.5, alpha=0.85, label="Prefix {0..k}: WAPE % (ε=1e-2) ↓")
    ax2.plot(x, sufx_w12, ":d", color=PALETTE["crimson"], linewidth=1.9, markersize=5.5, alpha=0.85, label=f"Suffix {{k..{n_layers-1}}}: WAPE % (ε=1e-2) ↓")
    ax2.set_ylabel("Held-Out WAPE (%) ↓", color=PALETTE["orange"])
    ax2.set_ylim(0, max(100.0, max(max(pref_w12), max(sufx_w12)) * 1.08))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.9)
    ax.set_title("B. Cumulative Prefix & Suffix Action-Write Curves")

    # Panel C: Directional Alignment (cos_vs_full) & Leave-One-Out WAPE Impact
    ax = axes[1, 0]
    nec_w12 = [nec[f"drop_L{i}"]["metrics"]["0.01"]["wape_raw_pct"] for i in range(n_layers)]
    gabl_w12 = [gabl[f"ablate_gate_L{i}"]["metrics"]["0.01"]["wape_raw_pct"] for i in range(n_layers)]
    full_w12 = full["0.01"]["wape_raw_pct"]
    cos_full_suff = [suff[f"L{i}"]["metrics"]["0.01"]["cos_signed_vs_full_median"] for i in range(n_layers)]

    ax.bar(x - w / 2, nec_w12, width=w, color=PALETTE["crimson"], alpha=0.85, label="Clamp AdaLN action at $L_i$ (WAPE %)")
    ax.bar(x + w / 2, gabl_w12, width=w, color=PALETTE["purple"], alpha=0.85, label="Zero AdaLN gate at $L_i$ (WAPE %)")
    ax.axhline(full_w12, color=PALETTE["slate"], linestyle="--", linewidth=1.5, label=f"Full model WAPE ({full_w12:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Held-Out WAPE (%) at ε=1e-2 ↓")
    ax.set_ylim(0, max(1.0, max(nec_w12), max(gabl_w12), full_w12) * 1.48)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, cos_full_suff, "-o", color=PALETTE["teal"], linewidth=2.2, markersize=6.5, label="Sufficiency $\\cos(J_l, J_{\\mathrm{full}})$ ↑")
    ax2.set_ylabel("Single-Layer Signed Cosine vs. Full Model ↑", color=PALETTE["teal"])
    min_cf = min(cos_full_suff)
    ax2.set_ylim(min(0.90, min_cf - 0.08), 1.045)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.6)
    ax.set_title("C. Leave-One-Out WAPE Impact & Per-Layer Direction Alignment")

    # Panel D: Non-Oracle Calibration-Split AdaLN Gate Steering (Sweep on Train + Test Eval)
    ax = axes[1, 1]
    peak_key = [k for k in steer.keys() if k.startswith("peak_layer")][0]
    peak_lbl = peak_key.replace("peak_layer_", "")
    for m_key, col, mk, lbl in [
        (peak_key, PALETTE["orange"], "o", f"Steer {peak_lbl} only"),
        ("all_layers", PALETTE["blue"], "s", f"Steer all {n_layers} layers"),
    ]:
        sw = steer[m_key]["sweep_train"]
        etas = [r["eta"] for r in sw]
        tr13 = [r["train_wape_1e3_pct"] for r in sw]
        tr12 = [r["train_wape_1e2_pct"] for r in sw]
        ax.plot(etas, tr13, f"-{mk}", color=col, linewidth=2.1, markersize=5.5, label=f"{lbl} (train ε=1e-3)")
        ax.plot(etas, tr12, f"--{mk}", color=col, linewidth=1.7, markersize=4.8, alpha=0.75, label=f"{lbl} (train ε=1e-2)")

    # Annotate strictly held-out test-set improvement box
    b13 = steer["all_layers"]["test_baseline_eta_1.0"]["0.001"]["wape_raw_pct"]
    s13_all = steer["all_layers"]["test_at_best_eta_1e3"]["0.001"]["wape_raw_pct"]
    s13_pk = steer[peak_key]["test_at_best_eta_1e3"]["0.001"]["wape_raw_pct"]
    ax.text(
        0.03, 0.05,
        f"Held-Out 50% Test Episodes (ε=1e-3):\n"
        f"  Baseline (η=1.0): {b13:.2f}%\n"
        f"  Peak {peak_lbl} (η={steer[peak_key]['best_eta_by_train_1e3']}): {s13_pk:.2f}%\n"
        f"  All layers (η={steer['all_layers']['best_eta_by_train_1e3']}): {s13_all:.2f}%",
        transform=ax.transAxes, fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor=PALETTE["teal"]),
    )
    ax.axvline(1.0, color=PALETTE["gray"], linestyle=":", linewidth=1.3)
    ax.set_xlabel("AdaLN Gate Scale Factor  $\\eta$  ($\\alpha_l \\leftarrow \\eta \\alpha_l$)")
    ax.set_ylabel("Calibration-Split WAPE (%) ↓")
    ax.set_title("D. Non-Oracle Calibration-Split AdaLN Gate Steering")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 5. Executive 4-Panel Stage 1 Mechanistic Dashboard
# ---------------------------------------------------------------------------


def plot_stage1_mechanistic_dashboard(
    repro_report: Dict[str, Any],
    enc_report: Dict[str, Any],
    pred_report: Dict[str, Any],
    patch_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """Single 2x2 executive dashboard summarizing all four mechanistic findings."""
    _apply_pub_style()
    n_anc = repro_report.get("meta", {}).get("n_anchors", "?")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0))
    fig.suptitle(
        f"Mechanistic Localization of Local Action Geometry in Frozen LeWM — {env_name} Overview (N={n_anc})",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )

    # 1. Encoder scale-curvature jump (Patch vs CLS)
    ax = axes[0, 0]
    patch_rows = enc_report["patch_tokens"]
    cls_rows = enc_report["cls_tokens"]
    dg_patch = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in patch_rows]
    dg_cls = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in cls_rows]
    xp = np.arange(len(patch_rows))  # PatchEmb, L0..L11, Norm
    xc = np.arange(1, 1 + len(cls_rows))  # L0..L11, Norm, Proj
    ax.axvspan(9.5, 14.4, color=PALETTE["orange"], alpha=0.10)
    ax.plot(xp, dg_patch, "-s", color=PALETTE["teal"], lw=2.1, ms=5,
            label=f"Patch tokens ({dg_patch[0]:.2f}→{dg_patch[-1]:.2f})")
    ax.plot(xc, dg_cls, "-o", color=PALETTE["orange"], lw=2.3, ms=5.5,
            label=f"CLS → SIGReg Proj (to {dg_cls[-1]:.3f})")
    ax.set_xticks([0, 1, 4, 7, 10, 12, 13, 14])
    ax.set_xticklabels(["PE", "L0", "L3", "L6", "L9", "L11", "Norm", "Proj"], fontsize=8.5)
    ax.set_ylabel("Cross-Scale $\\Delta \\tilde{G}$ (1e-3 → 1e-2)")
    ax.set_title("1. Encoder: Patch Tokens vs. Late-CLS + SIGReg Proj")
    ax.legend(loc="upper left", fontsize=8.3)

    # 2. Predictor ODE gain & signed alignment
    ax = axes[0, 1]
    logit = pred_report["logit_lens_all"]
    lk = [k for k in logit.keys() if k != "pred.out_proj"]
    xl = np.arange(len(lk))
    g12 = [logit[k]["per_eps"]["0.01"]["gain_ratio_median"] for k in lk]
    cos12 = [logit[k]["per_eps"]["0.01"]["cos_signed_median"] for k in lk]
    c1_12 = [logit[k]["per_eps"]["0.01"]["c1_signed_median"] for k in lk]
    cos13 = [logit[k]["per_eps"]["0.001"]["cos_signed_median"] for k in lk]
    ax.plot(xl, g12, "-o", color=PALETTE["blue"], lw=2.3, ms=6, label="Gain $S^{(l)}/S^{env}$ (ε=1e-2)")
    ax.plot(xl, cos12, "-s", color=PALETTE["teal"], lw=2.3, ms=6, label="Signed $\\cos_{\\mathrm{signed}}$ (ε=1e-2)")
    ax.plot(xl, c1_12, ":^", color=PALETTE["purple"], lw=2.1, ms=6, label="Top-eig signed $c_1$ (ε=1e-2)")
    ax.plot(xl, cos13, "--d", color=PALETTE["orange"], lw=1.9, ms=5.5, label="Signed $\\cos_{\\mathrm{signed}}$ (ε=1e-3)")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L{i}" for i in range(len(lk))])
    ax.set_ylabel("Gain Ratio / Signed Cosine ↑")
    min_y2 = min(min(cos12), min(c1_12), min(cos13), 0.0)
    ax.set_ylim(min(0.0, min_y2 - 0.1), max(1.08, max(g12) * 1.12))
    ax.set_title("2. Predictor: Gain Integration & Signed Alignment")
    ax.legend(loc="best", fontsize=8.2)

    # 3. AdaLN Additive Superposition
    ax = axes[1, 0]
    suff = patch_report["single_layer_sufficiency"]
    nec = patch_report["single_layer_necessity"]
    nl = len(suff)
    xa = np.arange(nl)
    s_n = [suff[f"L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(nl)]
    n_l = [1.0 - nec[f"drop_L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for i in range(nl)]
    top2 = sorted(range(nl), key=lambda i: s_n[i], reverse=True)[:2]
    for idx_t in top2:
        ax.axvspan(idx_t - 0.45, idx_t + 0.45, color=PALETTE["amber"], alpha=0.12)
    w = 0.36
    ax.bar(xa - w / 2, s_n, width=w, color=PALETTE["blue"], label=f"Sufficiency (Σ={sum(s_n):.2f})")
    ax.bar(xa + w / 2, n_l, width=w, color=PALETTE["orange"], label=f"Necessity loss (Σ={sum(n_l):.2f})")
    ax.set_xticks(xa)
    ax.set_xticklabels([f"L{i}" for i in range(nl)])
    ax.set_ylabel("Fraction of Full Action Jacobian")
    ax.set_ylim(0, max(0.1, max(s_n), max(n_l)) * 1.32)
    top2_lbl = "+".join(f"L{i}" for i in sorted(top2))
    ax.set_title(f"3. Causal AdaLN Circuit (Top-2: {top2_lbl})")
    ax.legend(loc="upper left", fontsize=8.3)

    # 4. Matched Projector Eccentricity Jump (enc.proj & pred.out_proj)
    ax = axes[1, 1]
    pre = {r["stage"]: r for r in enc_report["pre_encoder"]}
    raw = pred_report["raw_hidden"]
    k_stages = ["Phys\nPose", "RGB\nPix", "Enc L11\n(CLS)", "Enc\nProj", "Act\nEmb", "Pred L5\n(raw)", "Pred\nNorm", "Pred\nProj"]
    k_vals = [
        pre["phys.pose"]["per_eps"]["0.001"]["kappa_median"],
        pre["rgb.pixels"]["per_eps"]["0.001"]["kappa_median"],
        cls_rows[-3]["per_eps"]["0.001"]["kappa_median"],
        cls_rows[-1]["per_eps"]["0.001"]["kappa_median"],
        raw["act.embed"]["per_eps"]["0.001"]["kappa_median"],
        raw["pred.blocks.5.resid_post"]["per_eps"]["0.001"]["kappa_median"],
        raw["pred.norm"]["per_eps"]["0.001"]["kappa_median"],
        raw["pred.out_proj"]["per_eps"]["0.001"]["kappa_median"],
    ]
    cols = [
        PALETTE["slate"], PALETTE["gray"], PALETTE["sky"], PALETTE["orange"],
        PALETTE["gray"], PALETTE["sky"], PALETTE["sky"], PALETTE["purple"],
    ]
    xk = np.arange(len(k_stages))
    ax.bar(xk, k_vals, color=cols, width=0.62)
    for xi, kv in zip(xk, k_vals):
        lbl = f"{kv:.2f}" if kv < 100 else f"{kv:.0f}"
        ax.text(xi, kv * 1.04 if max(k_vals) > 50 else kv + 0.08, lbl,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_stages, fontsize=8.5)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$ (ε=1e-3)")
    if max(k_vals) > 50.0:
        ax.set_yscale("log")
        ax.set_ylim(1.0, max(k_vals) * 2.4)
    else:
        ax.set_ylim(0, max(1.0, max(k_vals)) * 1.24)
    ax.set_title("4. Condition Number $\\kappa(G)$ Across Encoder & Predictor Bottlenecks")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


__all__ = [
    "plot_baseline_reproduction",
    "plot_encoder_scale_curvature",
    "plot_predictor_depth_localization",
    "plot_adaln_patching_circuit",
    "plot_stage1_mechanistic_dashboard",
]
