"""Render Stage 2B Counterfactual Spatial CAAP figures (overlay, group-splice, |α| share, attention)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from icwm.plots import PALETTE, _apply_pub_style, _save_figure

ENV_TITLES = {
    "reacher": "Reacher",
    "cube": "OGBench Cube",
    "pusht": "Push-T",
    "tworooms": "Two-Rooms",
}


def plot_spatial_caap_report(
    report: dict,
    maps_npz: dict,
    output_path: Path,
    save_pdf: bool = True,
) -> plt.Figure:
    _apply_pub_style()
    prov = report["provenance"]
    env_lbl = ENV_TITLES.get(prov["env"], prov["env"])
    cutoffs = [int(c) for c in prov["cutoffs"]]
    eps_keys = list(prov["eps_keys"])
    ek_sm = eps_keys[0]
    ek_lg = eps_keys[-1]
    pad = prov["padding"]
    n_anc = prov["n_anchors"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    fig.suptitle(
        f"Stage 2B: Counterfactual Spatial CAAP & Attention Decomposition ({env_lbl}, N={n_anc}, pad={pad})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Representative frame overlay (at l_e=8 if available, else middle cutoff)
    ax = axes[0, 0]
    ax.grid(False)
    if "ex_src_imgs" in maps_npz and len(maps_npz["ex_src_imgs"]) > 0:
        c_idx = cutoffs.index(8) if 8 in cutoffs else len(cutoffs) // 2
        im = maps_npz["ex_src_imgs"][0]
        amap = maps_npz["ex_alpha_maps"][0, c_idx]
        mv = maps_npz["ex_moving_masks"][0]
        h, w = im.shape[:2]
        gh, gw = amap.shape
        up_a = np.repeat(np.repeat(amap, h // gh, axis=0), w // gw, axis=1)
        up_m = np.repeat(np.repeat(mv.astype(np.float32), h // gh, axis=0), w // gw, axis=1)

        vmax = max(0.05, float(np.nanpercentile(np.abs(up_a), 99)))
        ax.imshow(im)
        hm = ax.imshow(up_a, cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.52)
        if up_m.max() > 0.5:
            ax.contour(up_m, levels=[0.5], colors=["#00E676"], linewidths=1.5)
        cb = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("CAAP directional recovery α")
        ax.set_title(
            f"A. Example CAAP Map (l_e={cutoffs[c_idx]}, ε={maps_npz['ex_eps'][0]:g}, dim={int(maps_npz['ex_dim'][0])})"
        )
        ax.set_xticks([]); ax.set_yticks([])
    else:
        ax.text(0.5, 0.5, "No example image saved", ha="center", va="center")
        ax.set_title("A. Example CAAP Map")

    # Panel B: Exact 3-group splicing recovery α vs cutoff l_e
    ax = axes[0, 1]
    x_c = np.asarray(cutoffs)
    for gkey, glbl, col, mk in [
        ("moving_core", "Moving core", PALETTE["teal"], "o"),
        ("boundary_ring", "Boundary ring (3×3)", PALETTE["amber"], "^"),
        ("static_background", "Static background", PALETTE["crimson"], "s"),
    ]:
        ys_sm = [report["summary_by_eps"][ek_sm]["by_cutoff"][str(c)]["group_splice_alpha"][gkey]["median"] for c in cutoffs]
        ax.plot(x_c, ys_sm, f"-{mk}", color=col, lw=2.2, ms=6, label=f"{glbl} (ε={ek_sm})")
        if ek_lg != ek_sm:
            ys_lg = [report["summary_by_eps"][ek_lg]["by_cutoff"][str(c)]["group_splice_alpha"][gkey]["median"] for c in cutoffs]
            ax.plot(x_c, ys_lg, f"--{mk}", color=col, lw=1.7, ms=5, alpha=0.72, label=f"{glbl} (ε={ek_lg})")
    ax.axhline(0.0, color=PALETTE["gray"], ls=":", lw=1.1)
    ax.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.1)
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"L{c}" for c in cutoffs])
    ax.set_xlabel("CAAP Layer Cutoff  $l_e$  (layers 0..$l_e$ patched)")
    ax.set_ylabel("Exact Group-Splice Recovery  $\\alpha$  (median)")
    ax.set_title("B. Exact Regional Causal Recovery vs. Layer Cutoff")
    ax.legend(loc="best", fontsize=7.8, ncol=2 if ek_lg != ek_sm else 1)

    # Panel C: Per-patch |α| attribution share (stacked bar at eps_min)
    ax = axes[1, 0]
    xc = np.arange(len(cutoffs))
    sh_m = np.array([report["summary_by_eps"][ek_sm]["by_cutoff"][str(c)]["per_patch_partition"]["moving_core_abs_share"]["mean"] * 100.0 for c in cutoffs])
    sh_r = np.array([report["summary_by_eps"][ek_sm]["by_cutoff"][str(c)]["per_patch_partition"]["boundary_ring_abs_share"]["mean"] * 100.0 for c in cutoffs])
    sh_b = np.array([report["summary_by_eps"][ek_sm]["by_cutoff"][str(c)]["per_patch_partition"]["static_background_abs_share"]["mean"] * 100.0 for c in cutoffs])
    ax.bar(xc, sh_m, color=PALETTE["teal"], label="Moving core")
    ax.bar(xc, sh_r, bottom=sh_m, color=PALETTE["amber"], label="Boundary ring")
    ax.bar(xc, sh_b, bottom=sh_m + sh_r, color=PALETTE["crimson"], alpha=0.85, label="Static background")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"L{c}" for c in cutoffs])
    ax.set_xlabel("CAAP Layer Cutoff  $l_e$")
    ax.set_ylabel("Mean Share of Total Per-Patch $|\\alpha|$ (%)")
    ax.set_ylim(0, 114)
    ax.set_title(f"C. Per-Patch Attribution Share at ε={ek_sm}")
    ax.legend(loc="upper center", ncol=3, fontsize=8.2)

    # Panel D: Attention decomposition (CAAP Sec. 3.2 Eq. 6) across L0..L11
    ax = axes[1, 1]
    ad = report["summary_by_eps"][ek_sm]["attention_decomp_median"]
    nl = len(ad["fg_to_fg_mean"])
    xl = np.arange(nl)
    ax.axvspan(8.5, nl - 0.5, color=PALETTE["orange"], alpha=0.09, label="Late-CLS region (L9–L11)")
    ax.plot(xl, ad["fg_selectivity"], "-o", color=PALETTE["blue"], lw=2.3, ms=5.5, label="Intra-fg selectivity (fg→fg − fg→bg)")
    ax.plot(xl, ad["fg_to_fg_mean"], "--s", color=PALETTE["teal"], lw=1.8, ms=4.8, label="Mean attn: fg → fg")
    ax.plot(xl, ad["fg_to_bg_mean"], ":^", color=PALETTE["crimson"], lw=1.8, ms=4.8, label="Mean attn: fg → bg")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L{i}" for i in range(nl)], fontsize=8.4)
    ax.set_xlabel("ViT Encoder Block")
    ax.set_ylabel("Mean Attention Weight / Selectivity")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(xl, ad["cls_to_fg_mass"], "-.d", color=PALETTE["purple"], lw=1.9, ms=5, label="CLS → fg total mass")
    ax2.set_ylabel("CLS → Moving-Core Mass", color=PALETTE["purple"])

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.6)
    ax.set_title(f"D. ViT Attention Decomposition Across Depth (ε={ek_sm})")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, output_path, save_pdf=save_pdf)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 2B Spatial CAAP plots")
    parser.add_argument("--env", choices=sorted(ENV_TITLES.keys()), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        prefix, out_dir = "smoke_", REPO_ROOT / "our_Research_viz_res" / "smoke"
    elif args.quick:
        prefix, out_dir = "quick_", REPO_ROOT / "our_Research_viz_res" / "quick"
    else:
        prefix, out_dir = "", REPO_ROOT / "our_Research_viz_res"

    json_path = REPO_ROOT / "artifacts" / "spatial" / f"{prefix}{args.env}_caap.json"
    npz_path = REPO_ROOT / "artifacts" / "caches" / f"{prefix}{args.env}_caap_maps.npz"
    out_png = out_dir / f"{prefix}22_{args.env}_spatial_caap.png"

    report = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as d:
        maps = {k: d[k] for k in d.files}

    fig = plot_spatial_caap_report(report, maps, output_path=out_png, save_pdf=True)
    plt.close(fig)
    print(f"Saved: {out_png} (+ .pdf)")


if __name__ == "__main__":
    main()
