"""Publication-grade visualizations for Local Action Geometry & Mechanistic Localization.

Environment-agnostic plotting utilities for WorldModelLens supporting Reacher,
OGBench Cube, Push-T, Two-Rooms, and any action-conditioned JEPA world model:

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
    from matplotlib.ticker import LogLocator
except ImportError:  # pragma: no cover
    matplotlib = None
    plt = None
    Figure = Any  # type: ignore[misc, assignment]
    LogLocator = None  # type: ignore[misc, assignment]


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
        raise ImportError("matplotlib is required for icwm.plots.")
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


def _format_log_kappa_axis(ax: Any, vals: Sequence[float]) -> None:
    """Ensure log-scale condition-number axes always show >= 2 major ticks cleanly."""
    v_pos = [float(v) for v in vals if np.isfinite(v) and v > 0]
    lo = max(0.8, min(v_pos) * 0.55) if v_pos else 1.0
    hi = max(v_pos) * 2.4 if v_pos else 100.0
    # Guarantee at least two powers of 10 fall inside [lo, hi] when span is narrow
    if np.floor(np.log10(hi)) <= np.ceil(np.log10(lo)):
        lo = min(lo, 10.0 ** (np.floor(np.log10(min(v_pos))) - 0.08))
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    if LogLocator is not None:
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))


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
    """Plot reproduced Local Action Geometry metrics across perturbation scales."""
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
    for i, (xi, yi) in enumerate(zip(x, dg)):
        # If D_G[0] is low (e.g., Two-Rooms 0.205), place label above the dot away from bottom-left legend
        if i == 0 and yi < 0.28 and (d_iso[0] - yi) > 0.12:
            y_off = 12
        else:
            y_off = -18
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, y_off),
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

    ax.errorbar(
        x, th, yerr=_ci_err(th, th_ci), fmt="-o", color=PALETTE["orange"],
        linewidth=2.3, markersize=7, capsize=4, label="Top-1 angle $\\theta_1$ (°) ↓", zorder=4,
    )
    has_topk = all(
        "topk_angle_median_deg" in scales_dict[k] and scales_dict[k]["topk_angle_median_deg"] is not None
        for k in scale_keys
    )
    tk = [scales_dict[k]["topk_angle_median_deg"] for k in scale_keys] if has_topk else []
    if has_topk:
        ax.plot(x, tk, "-.^", color=PALETTE["amber"], linewidth=1.8, markersize=5.5, label="Top-2 max angle (°) ↓", zorder=3)
    if reference_targets:
        rx = [i for i, k in enumerate(scale_keys) if k in reference_targets and "theta1_deg" in reference_targets[k]]
        ry = [reference_targets[scale_keys[i]]["theta1_deg"] for i in rx]
        if rx:
            ax.scatter(rx, ry, marker="*", s=130, color=PALETTE["crimson"], zorder=6, label="2610.31716 $\\theta_1$")

    th_ylim = max(1.0, max(th)) * 1.32
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {lbl}" for lbl in scale_labels])
    ax.set_ylabel("Top-1 Eigenvector Angle  $\\theta_1$ (°) ↓", color=PALETTE["orange"])
    ax.set_ylim(0, th_ylim)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, cos_s, "--s", color=PALETTE["teal"], linewidth=2.0, markersize=6, label="Signed $\\cos_{\\mathrm{signed}}$ ↑", zorder=2)
    ax2.plot(x, c1_s, ":^", color=PALETTE["purple"], linewidth=2.0, markersize=6, label="Top-eig signed $c_1$ ↑", zorder=2)
    ax2.set_ylabel("Signed Jacobian Cosine ↑", color=PALETTE["teal"])
    min_c = min(min(cos_s), min(c1_s))
    c_lo = min(-0.1, min_c - 0.15) if min_c < 0.55 else 0.55
    c_hi = 1.05
    ax2.set_ylim(c_lo, c_hi)

    # Smart collision-free placement of theta1 labels relative to Top-2, CI caps, and cos_signed
    for i, (xi, yi) in enumerate(zip(x, th)):
        # Map cos_signed[i] into left-axis coordinates to detect overlap at mid scale
        cos_on_left = (cos_s[i] - c_lo) / (c_hi - c_lo) * th_ylim
        if has_topk:
            # Put label safely above the upper CI cap (avoids Top-2 below it)
            y_anchor = max(yi, th_ci[i][1])
            ax.annotate(f"{yi:.1f}°", (xi, y_anchor), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["orange"])
        elif abs(yi - cos_on_left) < th_ylim * 0.12 or i == 1:
            # If cos_signed passes right below theta1 (e.g., Push-T mid scale), place above dot/CI
            y_anchor = max(yi, th_ci[i][1]) if cos_on_left <= yi else th_ci[i][0]
            y_off = 6 if cos_on_left <= yi else -14
            ax.annotate(f"{yi:.1f}°", (xi, y_anchor), textcoords="offset points", xytext=(0, y_off),
                        ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["orange"])
        else:
            y_anchor = th_ci[i][0]
            ax.annotate(f"{yi:.1f}°", (xi, y_anchor), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["orange"])

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="lower center", fontsize=7.9)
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
    ref_map: Dict[int, float] = {}
    if reference_targets:
        for i, k in enumerate(scale_keys):
            if k in reference_targets and "wape_model_pct" in reference_targets[k]:
                ref_map[i] = float(reference_targets[k]["wape_model_pct"])
        if ref_map:
            ax.scatter(
                [i + 0.5 * w for i in ref_map],
                list(ref_map.values()),
                marker="*", s=110, color=PALETTE["crimson"], zorder=6, label="2610.31716 Model",
            )

    for i, (xi, ym) in enumerate(zip(x, w_mod)):
        top_y = max(ym, ref_map.get(i, ym))
        pad = 2.0 if i in ref_map else 0.9
        ax.text(xi + 0.5 * w, top_y + pad, f"{ym:.1f}%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {lbl}" for lbl in scale_labels])
    ax.set_ylabel("Held-Out Directional WAPE (%) ↓")
    ax.set_ylim(0, max(1.0, max(w_mod), max(w_iso), max(ref_map.values(), default=0.0)) * 1.26)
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

    labels = ["Pose", "Pix", "PE"] + [f"L{i}" for i in range(12)] + ["Norm", "Proj"]
    x_all = np.arange(len(labels))

    x_patch = np.arange(2, 2 + len(patch_rows))
    dg_patch = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in patch_rows]
    dg_patch_ci = [r["cross_scale_1e3_to_1e2"]["gram_change_ci95"] for r in patch_rows]
    rot_patch = [r["cross_scale_1e3_to_1e2"]["top1_rot_median_deg"] for r in patch_rows]

    x_cls = np.arange(3, 3 + len(cls_rows))
    dg_cls = [r["cross_scale_1e3_to_1e2"]["gram_change_median"] for r in cls_rows]
    dg_cls_ci = [r["cross_scale_1e3_to_1e2"]["gram_change_ci95"] for r in cls_rows]
    rot_cls = [r["cross_scale_1e3_to_1e2"]["top1_rot_median_deg"] for r in cls_rows]
    mod12_cls = [r["per_eps"]["0.01"]["D_G_vs_model_median"] for r in cls_rows]
    kap13_cls = [r["per_eps"]["0.001"]["kappa_median"] for r in cls_rows]
    kap12_cls = [r["per_eps"]["0.01"]["kappa_median"] for r in cls_rows]

    pose_dg = pre["phys.pose"]["cross_scale_1e3_to_1e2"]["gram_change_median"]
    pix_dg = pre["rgb.pixels"]["cross_scale_1e3_to_1e2"]["gram_change_median"]
    jump_ratio = dg_cls[-1] / max(pix_dg, 1e-6)
    suptitle = (
        f"Extension 1: Localizing the {jump_ratio:.0f}× Cross-Scale Curvature Jump Inside LeWM's ViT-tiny Encoder ({env_name}, N={n_anc})"
        if jump_ratio >= 3.0
        else f"Extension 1: Localizing Cross-Scale Curvature Jump Inside LeWM's ViT-tiny Encoder ({env_name}, N={n_anc})"
    )

    fig = plt.figure(figsize=(17.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.36, wspace=0.26)
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.99)

    # Panel A (top-left): Cross-Scale Gram Change ||G(1e-3) - G(1e-2)||_F
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(11.5, 16.4, color=PALETTE["orange"], alpha=0.09, label="Late-CLS + SIGReg region")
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

    # Guarantee generous headroom above L0..L3 so top-left legend never covers early CLS dots
    early_hi = max(max(dg_cls[:4]), max([c[1] for c in dg_cls_ci[:4]]))
    overall_hi = max(max(dg_cls), max(dg_patch), pix_dg)
    y_max_a = max(overall_hi * 1.24, early_hi * 1.38)
    ax.set_ylim(-0.02, max(0.32, y_max_a))

    # Smart placement for Patch tokens & SIGReg Proj labels (handles Two-Rooms where Patch > Proj)
    if dg_patch[-1] > dg_cls[-1]:
        ax.annotate(f"Patch tokens\n({dg_patch[0]:.2f} → {dg_patch[-1]:.2f})",
                    xy=(4, dg_patch[2]), xytext=(2.8, 0.015),
                    fontsize=8.6, color=PALETTE["teal"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
        ax.annotate(f"SIGReg Proj\n{dg_cls[-1]:.3f}",
                    xy=(16, dg_cls[-1]), xytext=(12.6, dg_cls[-1] * 0.45),
                    fontsize=8.8, color=PALETTE["orange"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.2))
    else:
        patch_lbl = "Patch tokens flat" if max(dg_patch) < 0.17 else "Patch tokens"
        ax.annotate(f"{patch_lbl}\n({dg_patch[0]:.2f} → {dg_patch[-1]:.2f})",
                    xy=(8, dg_patch[min(6, len(dg_patch) - 1)]),
                    xytext=(4.3, max(0.015, min(dg_patch) * 0.32)),
                    fontsize=8.6, color=PALETTE["teal"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
        ax.annotate(f"SIGReg Proj\n{dg_cls[-1]:.3f}",
                    xy=(16, dg_cls[-1]), xytext=(12.2, dg_cls[-1] * 0.94),
                    fontsize=8.8, color=PALETTE["orange"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.2))

    ax.set_xticks(x_all)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Cross-Scale Gram Change $\\|\\tilde{G}_{10^{-3}} - \\tilde{G}_{10^{-2}}\\|_F$")
    ax.set_title("A. Cross-Scale Gram Change Across Encoder Depth")
    ax.legend(loc="upper left", fontsize=8.0)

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
    peak_text_x = peak_rot_x + 1.4 if peak_rot_x <= 5 else max(3.5, peak_rot_x - 4.5)
    ax.annotate(f"Peak {rot_cls[peak_rot_idx]:.1f}°\n({peak_rot_lbl})",
                xy=(peak_rot_x, rot_cls[peak_rot_idx]),
                xytext=(peak_text_x, rot_cls[peak_rot_idx] * 0.96),
                fontsize=8.6, color=PALETTE["crimson"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2))
    ax.set_xticks(x_all)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Cross-Scale Top-1 Rotation (°)", color=PALETTE["crimson"])
    rot_max = max(1.0, max(rot_cls), max(rot_patch))
    # Give extra top headroom when D_G is small (e.g. Two-Rooms) so legend sits in pure open top space
    low_dg_regime = max(mod12_cls[:5]) < 0.45   # Push-T / Two-Rooms
    mid_dg_regime = min(mod12_cls[:5]) < 0.60   # Cube (D_G sits in mid-band 0.38..0.50)
    ax.set_ylim(0, rot_max * (1.42 if (low_dg_regime or mid_dg_regime) else 1.22))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x_cls, mod12_cls, "--^", color=PALETTE["blue"], linewidth=2.1, markersize=5.5,
             label="$D_G$(Model, Stage) at ε=1e-2 ↓")
    pose_vs_mod = pre["phys.pose"]["per_eps"]["0.01"]["D_G_vs_model_median"]
    ax2.axhline(pose_vs_mod, color=PALETTE["blue"],
                linestyle=":", linewidth=1.4, label=f"$D_G$(Model, Phys Pose) = {pose_vs_mod:.3f}")
    ax2.set_ylabel("$D_G$ vs. Frozen Model (ε=1e-2) ↓", color=PALETTE["blue"])
    ax2.set_ylim(0.0, max(1.0, max(mod12_cls) * 1.15))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if low_dg_regime:
        ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.6)
    elif mid_dg_regime:
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)
    else:
        ax.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.42), fontsize=7.9)
    b_title = (
        "B. Late-CLS Pixel-to-Pose Handoff Coincides With Scale Rotation"
        if peak_rot_x >= 11
        else "B. Encoder Scale Rotation & Pixel-to-Pose Handoff"
    )
    ax.set_title(b_title)

    # Panel C (bottom-left): Condition number kappa across CLS depth
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(14.5, 16.4, color=PALETTE["purple"], alpha=0.10, label="SIGReg Proj stage")
    ax.plot(x_cls, kap13_cls, "-o", color=PALETTE["purple"], linewidth=2.2, markersize=5.5, label="CLS κ (ε = 1e-3)")
    ax.plot(x_cls, kap12_cls, "--s", color=PALETTE["sky"], linewidth=2.0, markersize=5.0, label="CLS κ (ε = 1e-2)")
    pose_kap = pre["phys.pose"]["per_eps"]["0.001"]["kappa_median"]
    ax.axhline(pose_kap, color=PALETTE["slate"],
               linestyle=":", linewidth=1.5, label=f"Physical pose κ = {pose_kap:.3g}")
    if max(max(kap13_cls), max(kap12_cls)) > 50.0:
        _format_log_kappa_axis(ax, kap13_cls + kap12_cls + [pose_kap])
        proj_txt_y = max(kap13_cls[-1], kap12_cls[-1]) * 1.15
    else:
        ax.set_ylim(0, max(1.0, max(kap13_cls), max(kap12_cls), pose_kap) * 1.24)
        proj_txt_y = max(kap13_cls[-1], kap12_cls[-1]) * 1.05
    ax.annotate(f"SIGReg jump:\n{kap13_cls[-2]:.3g} → {kap13_cls[-1]:.3g}", xy=(16, kap13_cls[-1]),
                xytext=(10.6, proj_txt_y),
                fontsize=8.6, color=PALETTE["purple"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.2))
    ax.set_xticks(x_cls)
    ax.set_xticklabels(labels[3:], fontsize=8.2)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$")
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
    w = 0.26
    ax.bar(xb - w, b_dg_cs, width=w, color=PALETTE["orange"], label="Cross-scale $\\Delta \\tilde{G}$ (1e-3→1e-2)")
    ax.bar(xb, b_dg_mod13, width=w, color=PALETTE["blue"], label="$D_G$(Model, Env) at ε=1e-3")
    ax.bar(xb + w, b_dg_mod12, width=w, color=PALETTE["teal"], label="$D_G$(Model, Env) at ε=1e-2")
    y_max_d = max(0.1, max(b_dg_mod13), max(b_dg_cs)) * 1.38
    for xi, v1, v2 in zip(xb, b_dg_cs, b_dg_mod13):
        # Slightly separate adjacent bar labels horizontally so 0.489/0.505 never touch
        if abs(v1 - v2) < y_max_d * 0.05:
            ax.text(xi - w - 0.03, v1 + y_max_d * 0.012, f"{v1:.3f}", ha="center", va="bottom",
                    fontsize=7.2, color=PALETTE["orange"], fontweight="bold")
            ax.text(xi + 0.04, v2 + y_max_d * 0.012, f"{v2:.3f}", ha="center", va="bottom",
                    fontsize=7.2, color=PALETTE["blue"], fontweight="bold")
        else:
            ax.text(xi - w, v1 + y_max_d * 0.012, f"{v1:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=PALETTE["orange"], fontweight="bold")
            ax.text(xi, v2 + y_max_d * 0.012, f"{v2:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=PALETTE["blue"], fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(sigmas)
    ax.set_ylabel("Gram Discrepancy")
    ax.set_ylim(0, y_max_d)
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

    logit_keys = [k for k in logit.keys() if k != "pred.out_proj"]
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
    y_max_a = max(0.1, max(dg13), max(dg12), max(dg_pose)) * 1.24
    if drop_l0 > 25.0:
        # Reacher: sharp drop at L0 leaves clean mid-space between dg12 and dg_pose
        pose_msg = f"L0 forms {drop_l0:.0f}% of\npose geometry!\n({dg_pose[0]:.3f} → {dg_pose[1]:.3f})"
        pose_xytext = (1.9, max(dg12[1], dg_pose[1]) + 0.04)
        a_title = "A. Raw Hidden-State Geometry (act.embed Isotropic → L0 Pose Lock)"
    else:
        # Cube/Push-T/Two-Rooms: place cleanly in empty space below all 3 curves
        delta_p = dg_pose[1] - dg_pose[0]
        pose_msg = f"ActEmb → L0 vs Pose:\n{dg_pose[0]:.3f} → {dg_pose[1]:.3f} ({delta_p:+.3f})"
        pose_xytext = (1.5, min(dg_pose[0], dg_pose[1], dg12[1]) * 0.25)
        a_title = "A. Raw Hidden-State Discrepancy Across Predictor Depth"
    ax.annotate(pose_msg, xy=(1, dg_pose[1]), xytext=pose_xytext,
                fontsize=8.6, color=PALETTE["teal"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.3))
    ax.set_xticks(xr)
    ax.set_xticklabels(raw_labels, fontsize=8.8)
    ax.set_ylabel("Raw Hidden-State $D_G$ ↓")
    ax.set_ylim(0, y_max_a)
    ax.set_title(a_title)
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
        # Dodge cos_signed if it sits right above the gain dot
        near_above = 0.0 < (cos12[xi] - gi) < 0.14
        xy_off = (6, -13) if near_above else (-12, 7)
        ax.annotate(f"{gi:.2f}", (xi, gi), textcoords="offset points", xytext=xy_off,
                    ha="center", fontsize=8.2, color=PALETTE["blue"], fontweight="bold")
    ax.set_xticks(xl)
    ax.set_xticklabels(logit_labels)
    ax.set_xlabel("Predictor Residual Block (via Frozen Logit-Lens)")
    ax.set_ylabel("Gain Ratio / Signed Cosine ↑")
    min_y_b = min(min(cos12), min(c1_12), min(cos13), 0.0)
    max_y_b = max(max(g12), max(g13), 1.0)
    ax.set_ylim(min(0.0, min_y_b - 0.1), max(1.10, max_y_b * 1.12))
    b_title = (
        "B. Linear ODE-Like Gain Integration & Zero Sign Flips"
        if min_y_b >= 0.0
        else "B. Gain Integration & Signed Jacobian Alignment"
    )
    ax.set_title(b_title)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: Condition Number kappa across predictor depth
    ax = axes[1, 0]
    kap_raw = [raw[k]["per_eps"]["0.01"]["kappa_median"] for k in raw_keys]
    proj_mult = kap_raw[-1] / max(kap_raw[-2], 1e-12)
    ax.axvspan(len(raw_keys) - 1.5, len(raw_keys) - 0.6, color=PALETTE["purple"], alpha=0.12,
               label=f"pred_proj ({kap_raw[-2]:.3g} → {kap_raw[-1]:.3g})")
    ax.bar(xr, kap_raw, color=[PALETTE["gray"]] + [PALETTE["blue"]] * (len(raw_keys) - 3) + [PALETTE["sky"], PALETTE["purple"]], width=0.62)
    is_log_c = max(kap_raw) > 50.0
    for xi, ki in zip(xr, kap_raw):
        lbl = f"{ki:.2f}" if ki < 100 else f"{ki:.0f}"
        ax.text(xi, ki * 1.08 if is_log_c else ki + max(kap_raw) * 0.025, lbl,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(raw_labels, fontsize=8.8)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$")
    if is_log_c:
        _format_log_kappa_axis(ax, kap_raw)
    else:
        ax.set_ylim(0, max(1.0, max(kap_raw)) * 1.24)
    if proj_mult >= 3.0:
        c_title = f"C. Out-Proj Drives {proj_mult:.1f}× Condition-Number Amplification"
    elif 1.3 <= proj_mult <= 1.8:
        c_title = f"C. Condition Number Stays ~{np.median(kap_raw[1:-1]):.1f} Until pred_proj (Mirrors enc.proj)"
    else:
        c_title = "C. Condition Number Across Predictor Depth & Out-Proj"
    ax.set_title(c_title)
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
    if best_ora_i == len(logit_keys) - 1:
        ora_lbl = f"Best Oracle (ε=1e-2)\nL{best_ora_i}: {w12_ora[best_ora_i]:.1f}%"
    else:
        ora_lbl = f"Best Oracle (ε=1e-2)\nL{best_ora_i}: {w12_ora[best_ora_i]:.1f}% (L{len(logit_keys)-1}: {w12_ora[-1]:.1f}%)"

    # Place safely in empty space: between dashed curves if well separated, else cleanly below Oracle-Gain (1e-2)
    if (w13_ora[1] - w12_ora[1]) > 13.0 and w12_ora[1] < 12.0:
        ora_xytext = (1.6, 0.5 * (w12_ora[1] + w13_ora[1]) - 2.0)
    else:
        ora_xytext = (2.1, max(1.5, min(w12_ora) * 0.22))
    ax.annotate(ora_lbl, xy=(best_ora_i, w12_ora[best_ora_i]), xytext=ora_xytext,
                fontsize=8.3, color=PALETTE["teal"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
    ax.set_xticks(xl)
    ax.set_xticklabels(logit_labels)
    ax.set_xlabel("Predictor Residual Block (via Frozen Logit-Lens)")
    ax.set_ylabel("Held-Out Directional WAPE (%) ↓")
    ax.set_ylim(0, max(max(w12_raw), max(w13_raw), 100.0) * 1.06)
    ax.set_title("D. Directional Geometry Converges Early; Raw WAPE Tracks Gain")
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
    top2_dash = "–".join(f"L{i}" for i in sorted(top2))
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
    ax.set_title(f"A. Near-Exact Additive Superposition Peaking at {top2_dash}")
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
    c_title = (
        f"C. Every Block Writes Same Direction (cos ≥ {min_cf:.2f}); {top2_dash} Dominate WAPE"
        if min_cf >= 0.94
        else f"C. Leave-One-Out WAPE Impact & Per-Layer Alignment ({top2_dash} Peak)"
    )
    ax.set_title(c_title)

    # Panel D: Non-Oracle Calibration-Split AdaLN Gate Steering (Sweep on Train + Test Eval)
    ax = axes[1, 1]
    peak_key = [k for k in steer.keys() if k.startswith("peak_layer")][0]
    peak_lbl = peak_key.replace("peak_layer_", "")
    all_tr13, all_tr12 = [], []
    all_etas: List[float] = []
    for m_key, col, mk, lbl in [
        (peak_key, PALETTE["orange"], "o", f"Steer {peak_lbl} only"),
        ("all_layers", PALETTE["blue"], "s", f"Steer all {n_layers} layers"),
    ]:
        sw = steer[m_key]["sweep_train"]
        etas = [r["eta"] for r in sw]
        tr13 = [r["train_wape_1e3_pct"] for r in sw]
        tr12 = [r["train_wape_1e2_pct"] for r in sw]
        all_etas = etas
        all_tr13.extend(tr13)
        all_tr12.extend(tr12)
        ax.plot(etas, tr13, f"-{mk}", color=col, linewidth=2.1, markersize=5.5, label=f"{lbl} (train ε=1e-3)")
        ax.plot(etas, tr12, f"--{mk}", color=col, linewidth=1.7, markersize=4.8, alpha=0.75, label=f"{lbl} (train ε=1e-2)")

    b13 = steer["all_layers"]["test_baseline_eta_1.0"]["0.001"]["wape_raw_pct"]
    s13_all = steer["all_layers"]["test_at_best_eta_1e3"]["0.001"]["wape_raw_pct"]
    s13_pk = steer[peak_key]["test_at_best_eta_1e3"]["0.001"]["wape_raw_pct"]
    box_txt = (
        f"Held-Out 50% Test Episodes (ε=1e-3):\n"
        f"  Baseline (η=1.0): {b13:.2f}%\n"
        f"  Peak {peak_lbl} (η={steer[peak_key]['best_eta_by_train_1e3']}): {s13_pk:.2f}%\n"
        f"  All layers (η={steer['all_layers']['best_eta_by_train_1e3']}): {s13_all:.2f}%"
    )

    # Smart placement: middle-left gap for Reacher (small eta range), top-left headroom for Cube/Push-T/Two-Rooms
    y_lo_data = min(min(all_tr13), min(all_tr12))
    y_hi_data = max(max(all_tr13), max(all_tr12))
    if max(all_etas) <= 2.0 and (min(steer["all_layers"]["sweep_train"][0]["train_wape_1e3_pct"], steer[peak_key]["sweep_train"][0]["train_wape_1e3_pct"]) - max(steer["all_layers"]["sweep_train"][0]["train_wape_1e2_pct"], steer[peak_key]["sweep_train"][0]["train_wape_1e2_pct"])) > 12.0:
        ax.set_ylim(max(0.0, y_lo_data * 0.85), y_hi_data * 1.08)
        ax.text(0.03, 0.43, box_txt, transform=ax.transAxes, fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor=PALETTE["teal"]))
        leg_loc = "upper right"
    else:
        # Place legend top-center/right or upper-left? Left side has lower curve height than right tail (all-layers 1e-2 overshoot)
        cap_hi = min(y_hi_data * 1.15, max(all_tr13) * 2.8)
        ax.set_ylim(max(0.0, y_lo_data * 0.78), cap_hi)
        ax.text(0.03, 0.96, box_txt, transform=ax.transAxes, va="top", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor=PALETTE["teal"]))
        leg_loc = "upper right" if cap_hi > max(all_tr13) * 1.8 else "center right"

    ax.axvline(1.0, color=PALETTE["gray"], linestyle=":", linewidth=1.3)
    ax.set_xlabel("AdaLN Gate Scale Factor  $\\eta$  ($\\alpha_l \\leftarrow \\eta \\alpha_l$)")
    ax.set_ylabel("Calibration-Split WAPE (%) ↓")
    ax.set_title("D. Non-Oracle Calibration-Split AdaLN Gate Steering")
    ax.legend(loc=leg_loc, fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 5. Executive 4-Panel Stage 1/2 Mechanistic Dashboard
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
    xp = np.arange(len(patch_rows))
    xc = np.arange(1, 1 + len(cls_rows))
    ax.axvspan(9.5, 14.4, color=PALETTE["orange"], alpha=0.10)
    ax.plot(xp, dg_patch, "-s", color=PALETTE["teal"], lw=2.1, ms=5,
            label=f"Patch tokens ({dg_patch[0]:.2f}→{dg_patch[-1]:.2f})")
    ax.plot(xc, dg_cls, "-o", color=PALETTE["orange"], lw=2.3, ms=5.5,
            label=f"CLS → SIGReg Proj (to {dg_cls[-1]:.3f})")
    ax.set_xticks([0, 1, 4, 7, 10, 12, 13, 14])
    ax.set_xticklabels(["PE", "L0", "L3", "L6", "L9", "L11", "Norm", "Proj"], fontsize=8.5)
    ax.set_ylabel("Cross-Scale $\\Delta \\tilde{G}$ (1e-3 → 1e-2)")
    ax.set_ylim(min(min(dg_patch), min(dg_cls)) * 0.85, max(max(dg_cls[:4]) * 1.32, max(max(dg_cls), max(dg_patch)) * 1.15))
    if max(dg_patch) < 0.17 and dg_cls[-1] > 2.0 * dg_patch[-1]:
        t1 = "1. Encoder: Scale Fragility Localizes to Late CLS (L9–L11) + Proj"
    elif max(dg_patch) > dg_cls[-1]:
        t1 = "1. Encoder: Patch Tokens Jump Mid-Depth (L6–L9) Above Proj"
    else:
        t1 = "1. Encoder: Patch Tokens (L6) & Late-CLS + Proj Drive Scale Jump"
    ax.set_title(t1)
    ax.legend(loc="upper left", fontsize=8.2)

    # 2. Predictor gain & signed alignment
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
    ax.set_title("2. Predictor: Linear Gain Integration & Zero Sign Flips" if min_y2 >= 0.0 else "2. Predictor: Gain Integration & Signed Alignment")
    ax.legend(loc="lower right", fontsize=8.1)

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
    top2_dash = "–".join(f"L{i}" for i in sorted(top2))
    ax.set_title(f"3. Causal AdaLN Circuit: Additive Integrator Peaking at {top2_dash}")
    ax.legend(loc="upper left", fontsize=8.3)

    # 4. Condition Number Across Encoder & Predictor Bottlenecks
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
    is_log_4 = max(k_vals) > 50.0
    for xi, kv in zip(xk, k_vals):
        lbl = f"{kv:.2f}" if kv < 100 else f"{kv:.0f}"
        ax.text(xi, kv * 1.08 if is_log_4 else kv + max(k_vals) * 0.025, lbl,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_stages, fontsize=8.5)
    ax.set_ylabel("Median Condition Number  $\\kappa(G)$ (ε=1e-3)")
    if is_log_4:
        _format_log_kappa_axis(ax, k_vals)
    else:
        ax.set_ylim(0, max(1.0, max(k_vals)) * 1.24)
    enc_amp = k_vals[3] / max(k_vals[2], 1e-12)
    pred_amp = k_vals[7] / max(k_vals[6], 1e-12)
    if pred_amp >= 3.0:
        t4 = f"4. Out-Proj Bottleneck Drives {pred_amp:.1f}× κ Amplification (to {k_vals[7]:.0f})"
    elif 1.3 <= enc_amp <= 1.8 and 1.3 <= pred_amp <= 1.8:
        t4 = "4. Both BN-MLP Projectors Apply Identical ~1.5× κ Amplification"
    else:
        t4 = "4. Condition Number $\\kappa(G)$ Across Encoder & Predictor Bottlenecks"
    ax.set_title(t4)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


# ---------------------------------------------------------------------------
# 6. Stage 3 — Closed-Loop CEM Causal Dissociation & Dose-Response Figures
# ---------------------------------------------------------------------------


def plot_stage3_cem_dissociation(
    stage3_report: Dict[str, Any],
    patch_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """4-panel Stage 3 causal dissociation figure: Manipulation Check, 6-Layer Correlation,
    and Matched-Subset Pair/Triple Closed-Loop CEM Separation."""
    _apply_pub_style()
    conds = stage3_report["conditions"]
    mchk = stage3_report["manipulation_check"]["conditions"]
    corrs = stage3_report.get("offline_online_correlations") or {}
    n_eval = stage3_report.get("provenance", {}).get("num_eval", 50)
    layers = [f"L{i}" for i in range(6)]
    x = np.arange(6)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6))
    fig.suptitle(
        f"Stage 3: Closed-Loop CEM Causal Dissociation — Action Processing vs. General Computation ({env_name}, N={n_eval} Locked Eps)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Manipulation Check — Neutral State Drift vs Real-Action 5-Step MSE
    ax = axes[0, 0]
    true5_ac = [mchk[f"action_clamp_L{i}"]["true_act_5step_mse"] for i in range(6)]
    true5_ba = [mchk[f"block_ablate_L{i}"]["true_act_5step_mse"] for i in range(6)]
    neut5_ba = [mchk[f"block_ablate_L{i}"]["neutral_drift_5step_mse"] * 1e3 for i in range(6)]
    base_t5 = mchk["baseline"]["true_act_5step_mse"]

    w = 0.36
    ax.bar(x - w / 2, true5_ac, width=w, color=PALETTE["blue"], label="Action Clamp: Real-Act 5-Step MSE")
    ax.bar(x + w / 2, true5_ba, width=w, color=PALETTE["purple"], alpha=0.85, label="Block Ablate: Real-Act 5-Step MSE")
    ax.axhline(base_t5, color=PALETTE["slate"], linestyle="--", lw=1.4, label=f"Baseline 5-Step MSE ({base_t5:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Real-Trajectory 5-Step Rollout MSE ↓")
    ax.set_ylim(0, max(true5_ac) * 1.36)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, neut5_ba, "-o", color=PALETTE["orange"], lw=2.3, ms=6.5, label="Block Ablate: Neutral State Drift (×10⁻³)")
    ax2.axhline(0.0, color=PALETTE["teal"], linestyle=":", lw=1.8, label="Action Clamp: Neutral Drift (~3×10⁻¹⁴ ≈ 0)")
    ax2.set_ylabel("Neutral-Action State Drift (×10⁻³ MSE)", color=PALETTE["orange"])
    ax2.set_ylim(-1.0, max(neut5_ba) * 1.38)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6)
    ax.set_title("A. Manipulation Check: L3–L4 Are Action-Specialized; L5 Is State-Specialized")

    # Panel B: 6-Layer Offline Necessity vs Closed-Loop Mean qpos L2
    ax = axes[0, 1]
    off_nec = [
        1.0 - patch_report["single_layer_necessity"][f"drop_L{i}"]["metrics"]["0.01"]["norm_frac_of_full_median"]
        for i in range(6)
    ]
    ac_l2 = [conds[f"action_clamp_L{i}"]["final_qpos_l2_mean"] for i in range(6)]
    ba_l2 = [conds[f"block_ablate_L{i}"]["final_qpos_l2_mean"] for i in range(6)]
    base_l2 = conds["baseline"]["final_qpos_l2_mean"]

    ax.axvspan(1.6, 4.4, color=PALETTE["amber"], alpha=0.10, label="Mid control core (L2–L4)")
    ax.plot(x, ac_l2, "-o", color=PALETTE["blue"], lw=2.4, ms=7, label="Action Clamp: Closed-Loop Mean qpos L2 ↑error")
    ax.plot(x, ba_l2, "--s", color=PALETTE["purple"], lw=2.2, ms=6.5, label="Block Ablate: Closed-Loop Mean qpos L2 ↑error")
    ax.axhline(base_l2, color=PALETTE["slate"], linestyle=":", lw=1.4, label=f"Baseline Mean qpos L2 ({base_l2:.4f} rad)")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Closed-Loop Mean Final qpos L2 Error (rad)")
    ax.set_ylim(0.048, max(max(ac_l2), max(ba_l2)) * 1.18)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, off_nec, ":^", color=PALETTE["teal"], lw=2.1, ms=6.5, label="Offline Action Necessity (1 − ‖J₋ₗ‖/‖J‖)")
    ax2.set_ylabel("Offline Action Necessity Loss", color=PALETTE["teal"])
    ax2.set_ylim(0.08, max(off_nec) * 1.28)

    if corrs:
        c_ac = corrs["corr_offline_nec_vs_action_clamp_qpos_l2"]
        c_ba = corrs["corr_offline_nec_vs_block_ablate_qpos_l2"]
        ax.text(
            0.03, 0.05,
            f"6-Layer Offline ↔ Closed-Loop Error:\n"
            f"  Action Clamp: ρ = {c_ac['spearman']:+.2f}, r = {c_ac['pearson']:+.2f}\n"
            f"  Block Ablate: ρ = {c_ba['spearman']:+.2f}, r = {c_ba['pearson']:+.2f}",
            transform=ax.transAxes, fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor=PALETTE["teal"]),
        )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6)
    ax.set_title("B. Offline Action Sensitivity Strongly Predicts Closed-Loop Control Error")

    # Panel C: Matched Pair & Triple Success Rate (%) with 95% CI
    ax = axes[1, 0]
    subset_labels = ["Baseline\n(Full 6L)", "Low Pair\n{L0, L5}", "Peak Pair\n{L3, L4}", "Bot-3\n{L0,L1,L5}", "Top-3\n{L2,L3,L4}"]
    ac_keys = ["baseline", "action_clamp_low_L0_L5", "action_clamp_peak_L3_L4", "action_clamp_bot3_L0_L1_L5", "action_clamp_top3_L2_L3_L4"]
    ba_keys = ["baseline", "block_ablate_low_L0_L5", "block_ablate_peak_L3_L4", "block_ablate_bot3_L0_L1_L5", "block_ablate_top3_L2_L3_L4"]
    xs = np.arange(len(subset_labels))
    w = 0.36

    ac_sr = [conds[k]["success_rate"] for k in ac_keys]
    ba_sr = [conds[k]["success_rate"] for k in ba_keys]
    ac_ci = _ci_err(ac_sr, [conds[k]["success_rate_ci95"] for k in ac_keys])
    ba_ci = _ci_err(ba_sr, [conds[k]["success_rate_ci95"] for k in ba_keys])

    # Baseline single centered bar; pairs/triples side-by-side
    ax.bar(0, ac_sr[0], width=0.52, color=PALETTE["slate"], yerr=ac_ci[:, :1], capsize=4, label="Baseline (80.0%)")
    ax.bar(xs[1:] - w / 2, ac_sr[1:], width=w, color=PALETTE["blue"], yerr=ac_ci[:, 1:], capsize=3.5, label="Action Clamp (action path only)")
    ax.bar(xs[1:] + w / 2, ba_sr[1:], width=w, color=PALETTE["purple"], alpha=0.88, yerr=ba_ci[:, 1:], capsize=3.5, label="Block Ablate (full block gate=0)")

    ax.text(0, ac_sr[0] + ac_ci[1, 0] + 2.0, f"{ac_sr[0]:.0f}%", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["slate"])
    for i in range(1, len(xs)):
        ax.text(xs[i] - w / 2, ac_sr[i] + ac_ci[1, i] + 1.8, f"{ac_sr[i]:.0f}%", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["blue"])
        ax.text(xs[i] + w / 2, ba_sr[i] + ba_ci[1, i] + 1.8, f"{ba_sr[i]:.0f}%", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["purple"])

    ax.axhline(ac_sr[0], color=PALETTE["slate"], linestyle=":", lw=1.2, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(subset_labels, fontsize=8.8)
    ax.set_ylabel("Closed-Loop CEM Success Rate (%) ↑")
    ax.set_ylim(0, 108)
    ax.set_title("C. Matched Pairs & Triples: Pure Action Clamp Hurts Peak {L3,L4} Harder Than Gate=0")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel D: Matched Pair & Triple Mean qpos L2 Error
    ax = axes[1, 1]
    ac_err = [conds[k]["final_qpos_l2_mean"] for k in ac_keys]
    ba_err = [conds[k]["final_qpos_l2_mean"] for k in ba_keys]

    ax.bar(0, ac_err[0], width=0.52, color=PALETTE["slate"], label="Baseline (0.057 rad)")
    ax.bar(xs[1:] - w / 2, ac_err[1:], width=w, color=PALETTE["blue"], label="Action Clamp: Mean qpos L2")
    ax.bar(xs[1:] + w / 2, ba_err[1:], width=w, color=PALETTE["purple"], alpha=0.88, label="Block Ablate: Mean qpos L2")

    ax.text(0, ac_err[0] + 0.010, f"{ac_err[0]:.3f}", ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["slate"])
    for i in range(1, len(xs)):
        ax.text(xs[i] - w / 2, ac_err[i] + 0.010, f"{ac_err[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["blue"])
        ax.text(xs[i] + w / 2, ba_err[i] + 0.010, f"{ba_err[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["purple"])

    ax.annotate("3.0× worse error\nthan Low Pair!", xy=(2 - w / 2, ac_err[2]), xytext=(1.35, 0.29),
                fontsize=8.6, fontweight="bold", color=PALETTE["crimson"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3))
    ax.set_xticks(xs)
    ax.set_xticklabels(subset_labels, fontsize=8.8)
    ax.set_ylabel("Closed-Loop Mean Final qpos L2 Error (rad) ↓")
    ax.set_ylim(0, max(max(ac_err), max(ba_err)) * 1.22)
    ax.set_title("D. Continuous Joint Error Amplifies Peak vs. Low Separation (3.0×–3.3×)")
    ax.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def plot_stage3_cem_dose_response(
    stage3_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """2-panel Stage 3 intervention-strength dose-response & steering figure."""
    _apply_pub_style()
    conds = stage3_report["conditions"]
    n_eval = stage3_report.get("provenance", {}).get("num_eval", 50)
    base = conds["baseline"]

    # Collect all-layer pure action-scale points (including baseline at lam=1.0)
    lam_pts: List[Tuple[float, Dict[str, Any]]] = [(1.0, base)]
    for k, v in conds.items():
        if v.get("spec", {}).get("group") == "dose_action_all":
            lam_pts.append((float(v["spec"]["strength"]), v))
    lam_pts.sort(key=lambda t: t[0])

    # Collect all-layer gate-scale points (including baseline at eta=1.0)
    eta_pts: List[Tuple[float, Dict[str, Any]]] = [(1.0, base)]
    for k, v in conds.items():
        if v.get("spec", {}).get("group") == "dose_gate_all":
            eta_pts.append((float(v["spec"]["strength"]), v))
    eta_pts.sort(key=lambda t: t[0])

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    fig.suptitle(
        f"Stage 3: Closed-Loop CEM Dose-Response — Action-Path Strength (λ) & AdaLN Gate Steering (η) ({env_name}, N={n_eval})",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Pure Action-Path Strength lambda in [0, 1.5]
    ax = axes[0]
    lams = [p[0] for p in lam_pts]
    l_sr = [p[1]["success_rate"] for p in lam_pts]
    l_ci = _ci_err(l_sr, [p[1]["success_rate_ci95"] for p in lam_pts])
    l_l2 = [p[1]["final_qpos_l2_mean"] for p in lam_pts]

    ax.axvline(1.0, color=PALETTE["gray"], linestyle="--", lw=1.4, label="Unperturbed baseline (λ = 1.0)")
    ax.errorbar(
        lams, l_sr, yerr=l_ci, fmt="-o", color=PALETTE["blue"], lw=2.4, ms=7, capsize=4,
        label="Closed-Loop CEM Success % (95% CI) ↑", zorder=5,
    )
    for lx, sy in zip(lams, l_sr):
        off = (-18, 8) if lx in (0.0, 0.25) else (0, 14)
        ax.annotate(f"{sy:.0f}%", (lx, sy), textcoords="offset points", xytext=off,
                    ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["blue"])
    ax.set_xlabel("Action-Path Interpolation Strength  $\\lambda$  ($c_l \\leftarrow (1-\\lambda)c_l(0) + \\lambda c_l(a)$)")
    ax.set_ylabel("Closed-Loop CEM Success Rate (%) ↑", color=PALETTE["blue"])
    ax.set_ylim(-5, 112)
    ax.set_xlim(-0.10, max(lams) + 0.14)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(lams, l_l2, "--s", color=PALETTE["orange"], lw=2.2, ms=6.2, label="Mean Final qpos L2 Error (rad) ↓")
    ax2.set_ylabel("Mean Final qpos L2 Error (rad) ↓", color=PALETTE["orange"])
    ax2.set_ylim(-0.08, max(l_l2) * 1.25)

    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8.0)
    ax.set_title("A. Pure Action-Path Dose-Response (All 6 Predictor Blocks)")

    # Panel B: Gate Steering (eta) vs Pure Action Scaling (lambda) on matched range [0.5, 1.5]
    ax = axes[1]
    etas = [p[0] for p in eta_pts]
    e_sr = [p[1]["success_rate"] for p in eta_pts]
    e_ci = _ci_err(e_sr, [p[1]["success_rate_ci95"] for p in eta_pts])
    e_l2 = [p[1]["final_qpos_l2_mean"] for p in eta_pts]

    lam_sub = [p for p in lam_pts if p[0] >= 0.5]
    ls_x = [p[0] for p in lam_sub]
    ls_sr = [p[1]["success_rate"] for p in lam_sub]
    ls_ci = _ci_err(ls_sr, [p[1]["success_rate_ci95"] for p in lam_sub])

    ax.axvline(1.0, color=PALETTE["gray"], linestyle="--", lw=1.4, label="Baseline (scale = 1.0)")
    ax.errorbar(
        ls_x, ls_sr, yerr=ls_ci, fmt="-o", color=PALETTE["blue"], lw=2.3, ms=6.8, capsize=4,
        label="Pure Action Scaling λ (state gates intact) ↑",
    )
    ax.errorbar(
        etas, e_sr, yerr=e_ci, fmt="-s", color=PALETTE["purple"], lw=2.3, ms=6.8, capsize=4,
        label="AdaLN Gate Steering η (scales state + action) ↑",
    )
    lam_map = dict(zip(ls_x, ls_sr))
    eta_map = dict(zip(etas, e_sr))
    for ex, ey in zip(etas, e_sr):
        ly = lam_map.get(ex, ey)
        y_off = 13 if ey > ly else (-17 if ey < ly else -18)
        ax.annotate(f"{ey:.0f}%", (ex, ey), textcoords="offset points", xytext=(0, y_off),
                    ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["purple"])
    for lx, ly in zip(ls_x, ls_sr):
        if lx == 1.0:
            continue
        ey = eta_map.get(lx, ly)
        y_off = -17 if ly < ey else 13
        ax.annotate(f"{ly:.0f}%", (lx, ly), textcoords="offset points", xytext=(0, y_off),
                    ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["blue"])

    ax.set_xlabel("Intervention Strength  ($\\lambda$ or $\\eta$, All 6 Predictor Blocks)")
    ax.set_ylabel("Closed-Loop CEM Success Rate (%) ↑")
    ax.set_ylim(0, 108)
    ax.set_xlim(0.42, max(max(etas), max(ls_x)) + 0.10)
    ax.set_title("B. Pure Action Scaling (λ) vs. AdaLN Gate Steering (η)")
    ax.legend(loc="lower center", fontsize=8.2)

    fig.tight_layout()
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def plot_stage4_adaln_anatomy_and_pruning(
    diag_report: Dict[str, Any],
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """3-panel Stage 4 figure: AdaLN channel anatomy, heavy-tail pathology & DP bounding, and offline pruning Pareto."""
    _apply_pub_style()
    anatomy = diag_report["adaln_anatomy"]
    bench = {r["name"]: r for r in diag_report["pruning_benchmark"]}
    layers = [f"L{l}" for l in range(6)]
    x = np.arange(6)

    ch_names = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
    ch_labels = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
    ch_colors = [
        "#8ECAE6",  # shift_msa (light blue)
        PALETTE["blue"],  # scale_msa (deep blue)
        "#48CAE4",  # gate_msa (cyan)
        "#F4A261",  # shift_mlp (peach)
        PALETTE["orange"],  # scale_mlp (strong orange)
        PALETTE["purple"],  # gate_mlp (purple)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    fig.suptitle(
        f"Stage 4 (Offline): Inside-the-Skull AdaLN Anatomy, DP-Aware Bounding & Zero-Retraining Pruning ({env_name}, N={diag_report['provenance'].get('n_anchors_total', 458)})",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Stacked AdaLN channel action-sensitivity energy share across L0..L5
    ax = axes[0]
    bottoms = np.zeros(6)
    tot_sens = np.array([anatomy[lk]["total_param_action_sens_norm"] for lk in layers])
    for cname, clab, col in zip(ch_names, ch_labels, ch_colors):
        vals = np.array([
            (anatomy[lk]["channels"][cname]["action_sens_norm_median"] ** 2)
            / max(tot_sens[i] ** 2, 1e-12) * 100.0
            for i, lk in enumerate(layers)
        ])
        ax.bar(x, vals, bottom=bottoms, width=0.62, color=col, edgecolor="white", lw=0.6, label=clab)
        for i, v in enumerate(vals):
            if v >= 22.0:
                ax.text(
                    x[i], bottoms[i] + v / 2.0, f"{v:.0f}%",
                    ha="center", va="center", fontsize=8.0, fontweight="bold", color="white",
                )
        bottoms += vals

    ax.axvline(3.5, color="#222222", linestyle="--", lw=1.3, alpha=0.8)
    ax.text(1.5, 103.5, "MLP-dominated (L0–L3)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["orange"])
    ax.text(4.5, 103.5, "MSA handoff\n(L4–L5)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Action Sensitivity Energy Share (%)")
    ax.set_ylim(0, 118)
    ax.set_title("A. AdaLN Channel Handoff: scale_mlp → scale_msa")
    ax.legend(loc="lower left", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel B: Heavy-tail pathology (p99/p50) & DP-aware tanh vs soft_clamp_band
    ax = axes[1]
    shift_msa_tail = [anatomy[lk]["channels"]["shift_msa"]["tail_ratio_p99_p50"] for lk in layers]
    scale_msa_tail = [anatomy[lk]["channels"]["scale_msa"]["tail_ratio_p99_p50"] for lk in layers]
    scale_mlp_tail = [anatomy[lk]["channels"]["scale_mlp"]["tail_ratio_p99_p50"] for lk in layers]
    gate_mlp_tail = [anatomy[lk]["channels"]["gate_mlp"]["tail_ratio_p99_p50"] for lk in layers]

    ax.plot(x, shift_msa_tail, "-o", color=PALETTE["crimson"], lw=2.4, ms=6.8, label="shift_msa (p99/p50)")
    ax.plot(x, scale_msa_tail, "-s", color=PALETTE["blue"], lw=2.0, ms=5.8, label="scale_msa (p99/p50)")
    ax.plot(x, scale_mlp_tail, "-^", color=PALETTE["orange"], lw=2.0, ms=5.8, label="scale_mlp (p99/p50)")
    ax.plot(x, gate_mlp_tail, "--d", color=PALETTE["purple"], lw=1.8, ms=5.2, label="gate_mlp (p99/p50)")
    ax.annotate(
        f"L5 shift_msa\n{shift_msa_tail[5]:.1f}× tail!",
        xy=(5, shift_msa_tail[5]),
        xytext=(3.1, shift_msa_tail[5] - 2.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3),
        fontsize=8.6, fontweight="bold", color=PALETTE["crimson"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Heavy-Tail Ratio  (|p99| / |p50|)")
    ax.set_ylim(0, max(shift_msa_tail) * 1.15)
    ax.set_title("B. Heavy-Tail AdaLN Excursions Peak at L5")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel C: Offline Zero-Retraining Pruning + DP Bounding (5-step MSE & WAPE%)
    ax = axes[2]
    show_specs = [
        ("base_6L_vanilla", "6L Vanilla", PALETTE["gray"]),
        ("base_6L_dp_tanh99", "6L DP-tanh", PALETTE["crimson"]),
        ("base_6L_dp_soft99", "6L DP-soft", PALETTE["blue"]),
        ("prune4L_keep1234_raw", "4L Raw", "#ADB5BD"),
        ("prune4L_keep1234_eta1p35_soft", "4L η1.35+soft", PALETTE["sky"]),
        ("prune3L_keep234_raw", "3L Core Raw", "#CED4DA"),
        ("prune3L_keep234_eta1p75_soft", "3L Core+soft", PALETTE["teal"]),
        ("prune3L_ctrl015_eta2p20", "3L Outer Ctrl", PALETTE["orange"]),
    ]
    present = [(k, lb, c) for (k, lb, c) in show_specs if k in bench]
    y_pos = np.arange(len(present))
    wapes = [bench[k]["wape_1e2_pct"] for k, _, _ in present]
    mses = [bench[k]["mse_5step"] for k, _, _ in present]
    cols = [c for _, _, c in present]
    lbs = [lb for _, lb, _ in present]

    bars = ax.barh(y_pos, wapes, height=0.62, color=cols, edgecolor="#333333", lw=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbs, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out WAPE @ ε=1e-2 (%) ↓  [annotated with 5-step MSE]")
    ax.set_xlim(0, max(wapes) * 1.38)
    for bar, wv, mv in zip(bars, wapes, mses):
        ax.text(
            wv + 0.7, bar.get_y() + bar.get_height() / 2.0,
            f"{wv:.1f}%  (MSE {mv:.3f})",
            va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222",
        )
    ax.set_title("C. Zero-Retraining Offline Recovery (Disjoint Eval)")

    fig.tight_layout()
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def plot_stage4_pruned_cem_pareto(
    stage4_report: Dict[str, Any],
    stats_summary: Optional[Dict[str, Any]] = None,
    env_name: str = "Reacher",
    output_path: Optional[Union[str, Path]] = None,
    save_pdf: bool = False,
) -> Figure:
    """3-panel Stage 4 closed-loop CEM figure (500 eps x 2 seeds = 1,000 eps/condition):
      A. Pareto Frontier: Closed-Loop CEM Success% (95% CI + per-seed markers) vs Real CEM Speedup
      B. Continuous Final qpos L2 Error (95% CI) across all 8 conditions
      C. DP-Aware `soft_clamp_band` Paired Delta vs Unbounded AdaLN across depths (6L, 4L, 3L)
    """
    _apply_pub_style()
    pooled = stage4_report["pooled_summary"]
    prov = stage4_report.get("provenance", {})
    n_per_seed = prov.get("num_eval_per_seed", 500)
    n_seeds = len(prov.get("seeds", [42, 123]))

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8))
    fig.suptitle(
        f"Stage 4: Zero-Retraining Depth Pruning & DP-Aware AdaLN-Zero in Closed-Loop CEM "
        f"({env_name}, {n_per_seed} eps × {n_seeds} seeds = {n_per_seed * n_seeds:,} eps/condition)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Closed-Loop CEM Pareto Frontier (Success% vs Real Speedup)
    ax = axes[0]
    pareto_meta = {
        "base_6L_vanilla": ("6L Vanilla (81.3%)", PALETTE["slate"], "o", (12, 16)),
        "base_6L_dp_soft": ("6L DP-soft (79.3%)", PALETTE["gray"], "D", (6, -30)),
        "prune4L_keep1234_eta1p35": ("4L η=1.35 (79.2%)", PALETTE["sky"], "^", (12, 18)),
        "prune4L_keep1234_eta1p35_soft": ("4L+DP-soft (76.3%)", PALETTE["blue"], "s", (-58, -28)),
        "prune3L_keep234_raw": ("3L Raw (50.8%)", PALETTE["crimson"], "X", (-88, -2)),
        "prune3L_ctrl015_eta2p20": ("3L Outer Ctrl\n{0,1,5} (63.5%)", PALETTE["orange"], "v", (-12, -36)),
        "prune3L_keep234_eta1p75": ("3L η=1.75 (75.6%)", "#52B788", "^", (8, -28)),
        "prune3L_keep234_eta1p75_soft": ("3L Core+DP-soft\n(76.4%, 1.57×)", PALETTE["teal"], "*", (14, 14)),
    }

    if "base_6L_vanilla" in pooled:
        ax.axhline(
            pooled["base_6L_vanilla"]["success_rate"],
            color=PALETTE["gray"], linestyle="--", lw=1.2, alpha=0.7, zorder=1,
        )

    for cname, (lbl, col, mk, offset) in pareto_meta.items():
        if cname not in pooled:
            continue
        p = pooled[cname]
        sx = p["cem_speedup_x"] if p["cem_speedup_x"] is not None else 1.0
        sy = p["success_rate"]
        ci = p["success_rate_ci95"]
        yerr = [[max(0.0, sy - ci[0])], [max(0.0, ci[1] - sy)]]
        ms = 12.5 if mk == "*" else 8.0
        ax.errorbar(
            [sx], [sy], yerr=yerr, fmt=mk, color=col, ms=ms, capsize=3.5, lw=1.7,
            markeredgecolor="#222222", markeredgewidth=0.7, zorder=5,
        )
        for s_sr in p.get("per_seed_success_rates", []):
            ax.scatter([sx], [s_sr], color=col, s=16, alpha=0.45, zorder=4)
        ax.annotate(
            lbl,
            (sx, sy),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.6,
            fontweight="bold" if cname in ("prune3L_keep234_eta1p75_soft", "prune4L_keep1234_eta1p35", "base_6L_vanilla", "prune3L_ctrl015_eta2p20") else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65),
        )

    # Recovery arrow: 3L raw -> 3L core + gain + DP-soft
    if "prune3L_keep234_raw" in pooled and "prune3L_keep234_eta1p75_soft" in pooled:
        r0 = pooled["prune3L_keep234_raw"]
        r1 = pooled["prune3L_keep234_eta1p75_soft"]
        delta_rec = r1["success_rate"] - r0["success_rate"]
        ax.annotate(
            "",
            xy=(r1["cem_speedup_x"], r1["success_rate"] - 2.6),
            xytext=(r0["cem_speedup_x"], r0["success_rate"] + 2.6),
            arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=2.0, linestyle="--"),
        )
        ax.text(
            r0["cem_speedup_x"] - 0.03,
            (r0["success_rate"] + r1["success_rate"]) / 2.0 - 1.5,
            f"+{delta_rec:.1f} pp\nrecovery",
            fontsize=8.2, fontweight="bold", color=PALETTE["teal"], va="center", ha="right",
        )

    ax.set_xlabel("Real End-to-End Closed-Loop CEM Speedup (× vs. 6L Vanilla) ↑")
    ax.set_ylabel("Closed-Loop CEM Success Rate (%) ± 95% CI ↑")
    ax.set_xlim(0.84, 1.92)
    ax.set_ylim(44, 90)
    ax.set_title("A. Speedup vs. Success Pareto Frontier (Zero Retraining)")

    # Panel B: Continuous Tracking Error (Mean Final qpos L2, 95% CI) across all conditions
    ax = axes[1]
    order_b = [
        ("base_6L_vanilla", "6L Vanilla", PALETTE["slate"]),
        ("base_6L_dp_soft", "6L + DP-soft", PALETTE["gray"]),
        ("prune4L_keep1234_eta1p35", "4L η1.35 (unb.)", PALETTE["sky"]),
        ("prune4L_keep1234_eta1p35_soft", "4L η1.35 + DP-soft", PALETTE["blue"]),
        ("prune3L_keep234_eta1p75_soft", "3L Core + DP-soft", PALETTE["teal"]),
        ("prune3L_keep234_eta1p75", "3L Core (unb.)", "#52B788"),
        ("prune3L_ctrl015_eta2p20", "3L Outer {0,1,5}", PALETTE["orange"]),
        ("prune3L_keep234_raw", "3L Core Raw", PALETTE["crimson"]),
    ]
    present_b = [(k, lb, c) for (k, lb, c) in order_b if k in pooled]
    yb = np.arange(len(present_b))
    l2_vals = [pooled[k]["final_qpos_l2_mean"] for k, _, _ in present_b]
    l2_cis = [pooled[k]["final_qpos_l2_ci95"] for k, _, _ in present_b]
    l2_err = _ci_err(l2_vals, l2_cis)
    b_cols = [c for _, _, c in present_b]
    b_lbs = [lb for _, lb, _ in present_b]

    bars = ax.barh(yb, l2_vals, xerr=l2_err, height=0.62, color=b_cols, edgecolor="#333333", lw=0.7, capsize=3)
    ax.set_yticks(yb)
    ax.set_yticklabels(b_lbs, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Final qpos L2 Error (rad, 95% CI) ↓")
    max_x = max(ci[1] for ci in l2_cis)
    ax.set_xlim(0, max_x * 1.48)
    for idx_b, (bar, v, (k, _, _)) in enumerate(zip(bars, l2_vals, present_b)):
        prog = pooled[k]["qpos_progress_mean"]
        ci_hi = l2_cis[idx_b][1]
        ax.text(
            ci_hi + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f} (prog {prog:+.2f})",
            va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222",
        )
    ax.set_title("B. Continuous Closed-Loop Joint Error (N=1,000/cond)")

    # Panel C: Paired Delta of DP-Aware soft_clamp_band vs Vanilla/Unbounded at 6L, 4L, 3L
    ax = axes[2]
    dp_pairs = [
        ("6L\n(Full)", "base_6L_vanilla", "base_6L_dp_soft"),
        ("4L\n(33% Pruned)", "prune4L_keep1234_eta1p35", "prune4L_keep1234_eta1p35_soft"),
        ("3L Core\n(50% Pruned)", "prune3L_keep234_eta1p75", "prune3L_keep234_eta1p75_soft"),
    ]
    pair_x, pair_lbls, d_sr, d_l2_pct, p_texts = [], [], [], [], []
    for idx_p, (plbl, k_unb, k_dp) in enumerate(dp_pairs):
        if k_unb in pooled and k_dp in pooled:
            pair_x.append(idx_p)
            pair_lbls.append(plbl)
            d_sr.append(pooled[k_dp]["success_rate"] - pooled[k_unb]["success_rate"])
            l2_red = (pooled[k_unb]["final_qpos_l2_mean"] - pooled[k_dp]["final_qpos_l2_mean"]) / max(
                pooled[k_unb]["final_qpos_l2_mean"], 1e-8
            ) * 100.0
            d_l2_pct.append(l2_red)
            ptxt = ""
            if stats_summary and f"{k_dp}__vs__{k_unb}" in stats_summary:
                st = stats_summary[f"{k_dp}__vs__{k_unb}"]
                ptxt = f"p={st['mcnemar_p']:.3f}"
            p_texts.append(ptxt)

    if pair_x:
        px = np.arange(len(pair_x))
        w = 0.34
        ax.axhline(0.0, color="#333333", lw=1.0)
        b1 = ax.bar(px - w / 2, d_sr, width=w, color=PALETTE["blue"], edgecolor="#222222", lw=0.7, label="Δ Success Rate (pp, >0 = DP better)")
        b2 = ax.bar(px + w / 2, d_l2_pct, width=w, color=PALETTE["teal"], edgecolor="#222222", lw=0.7, label="Final L2 Error Reduction (%, >0 = DP better)")
        for bar, val in zip(b1, d_sr):
            va = "bottom" if val >= 0 else "top"
            off = 0.25 if val >= 0 else -0.25
            ax.text(bar.get_x() + bar.get_width() / 2, val + off, f"{val:+.1f}pp", ha="center", va=va, fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
        for bar, val in zip(b2, d_l2_pct):
            va = "bottom" if val >= 0 else "top"
            off = 0.25 if val >= 0 else -0.25
            ax.text(bar.get_x() + bar.get_width() / 2, val + off, f"{val:+.1f}%", ha="center", va=va, fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
        ymax = max(max(abs(v) for v in d_sr + d_l2_pct) * 1.45, 5.0)
        ax.set_ylim(-ymax, ymax)
        ax.set_xticks(px)
        ax.set_xticklabels(
            [f"{lb}\n({pt})" if pt else lb for lb, pt in zip(pair_lbls, p_texts)],
            fontsize=8.6,
        )
        ax.set_ylabel("Paired DP-Aware soft_clamp_band Gain (>0 Better)")
        ax.legend(loc="upper left", fontsize=7.6)
    ax.set_title("C. Isolating DP-Aware soft_clamp_band Effect (All p > 0.07)")

    fig.tight_layout()
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


__all__ = [
    "plot_baseline_reproduction",
    "plot_encoder_scale_curvature",
    "plot_predictor_depth_localization",
    "plot_adaln_patching_circuit",
    "plot_stage1_mechanistic_dashboard",
    "plot_stage3_cem_dissociation",
    "plot_stage3_cem_dose_response",
    "plot_stage4_adaln_anatomy_and_pruning",
    "plot_stage4_pruned_cem_pareto",
]
