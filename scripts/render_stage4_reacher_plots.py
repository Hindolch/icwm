"""Render Stage 4 Reacher AdaLN anatomy, offline pruning & closed-loop CEM figures (24_, 25_)
and compute exact paired statistical tests (exact McNemar + Wilcoxon signed-rank on N=1,000 episodes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.plots import (
    plot_stage4_adaln_anatomy_and_pruning,
    plot_stage4_pruned_cem_pareto,
)


def _extract_paired_arrays(
    report: dict[str, Any], cond_name: str, seeds: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    succ, l2 = [], []
    for s in seeds:
        rkey = f"{cond_name}__seed{s}"
        if rkey not in report["runs"]:
            return np.array([]), np.array([])
        chunks = report["runs"][rkey]["chunks"]
        for k in sorted(chunks.keys(), key=int):
            succ.extend(chunks[k]["episode_successes"])
            l2.extend(chunks[k]["per_ep_final_l2"])
    return np.asarray(succ, dtype=bool), np.asarray(l2, dtype=np.float64)


def compute_paired_stats(report: dict[str, Any]) -> dict[str, Any]:
    seeds = report.get("provenance", {}).get("seeds", [42, 123])
    comparisons = [
        ("prune3L_keep234_eta1p75_soft", "prune3L_keep234_raw"),
        ("prune3L_keep234_eta1p75_soft", "prune3L_ctrl015_eta2p20"),
        ("prune4L_keep1234_eta1p35", "base_6L_vanilla"),
        ("prune3L_keep234_eta1p75_soft", "base_6L_vanilla"),
        ("prune3L_keep234_eta1p75", "base_6L_vanilla"),
        ("prune4L_keep1234_eta1p35_soft", "base_6L_vanilla"),
        ("prune3L_keep234_eta1p75_soft", "prune3L_keep234_eta1p75"),
        ("prune4L_keep1234_eta1p35_soft", "prune4L_keep1234_eta1p35"),
        ("base_6L_dp_soft", "base_6L_vanilla"),
    ]
    out: dict[str, Any] = {}
    for a, b in comparisons:
        sa, l2a = _extract_paired_arrays(report, a, seeds)
        sb, l2b = _extract_paired_arrays(report, b, seeds)
        if len(sa) == 0 or len(sa) != len(sb):
            continue
        # Exact two-sided McNemar test on discordant pairs
        n10 = int(np.sum(sa & ~sb))  # A succeeds, B fails
        n01 = int(np.sum(~sa & sb))  # A fails, B succeeds
        n_disc = n10 + n01
        mcnemar_p = float(binomtest(n10, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
        # Paired Wilcoxon signed-rank on continuous final qpos L2
        diff_l2 = l2a - l2b
        if np.all(diff_l2 == 0):
            wilcoxon_p = 1.0
        else:
            wilcoxon_p = float(wilcoxon(diff_l2).pvalue)
        out[f"{a}__vs__{b}"] = {
            "n_paired": int(len(sa)),
            "a_succ_pct": round(float(sa.mean() * 100.0), 2),
            "b_succ_pct": round(float(sb.mean() * 100.0), 2),
            "delta_succ_pp": round(float((sa.mean() - sb.mean()) * 100.0), 2),
            "discordant_a_win": n10,
            "discordant_b_win": n01,
            "mcnemar_p": mcnemar_p,
            "a_l2_mean": round(float(l2a.mean()), 5),
            "b_l2_mean": round(float(l2b.mean()), 5),
            "delta_l2_mean": round(float(diff_l2.mean()), 5),
            "wilcoxon_l2_p": wilcoxon_p,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 4 Reacher figures (24_, 25_)")
    parser.add_argument(
        "--diag-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "interventions" / "reacher_stage4_redundancy_diag.json",
    )
    parser.add_argument(
        "--cem-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "interventions" / "reacher_stage4_pruned_cem_n500_s2.json",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "our_Research_viz_res")
    parser.add_argument("--skip-cem", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_json.exists():
        diag = json.loads(args.diag_json.read_text(encoding="utf-8"))
        f24 = plot_stage4_adaln_anatomy_and_pruning(
            diag,
            env_name="Reacher",
            output_path=args.out_dir / "24_reacher_stage4_adaln_anatomy_and_offline_pruning.png",
            save_pdf=True,
        )
        plt.close(f24)
        print(f"Saved: {args.out_dir / '24_reacher_stage4_adaln_anatomy_and_offline_pruning.png'} (+ .pdf)")

    if not args.skip_cem and args.cem_json.exists():
        cem = json.loads(args.cem_json.read_text(encoding="utf-8"))
        stats = compute_paired_stats(cem)
        stats_path = args.cem_json.with_name(args.cem_json.stem + "_paired_stats.json")
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"\nPaired Statistical Tests -> {stats_path}")
        for k, s in stats.items():
            print(
                f"  {k:<58} | ΔSucc={s['delta_succ_pp']:+5.2f}pp (McNemar p={s['mcnemar_p']:.3e}, "
                f"wins {s['discordant_a_win']}:{s['discordant_b_win']}) | ΔL2={s['delta_l2_mean']:+.4f} (Wilcoxon p={s['wilcoxon_l2_p']:.3e})"
            )
        f25 = plot_stage4_pruned_cem_pareto(
            cem,
            stats_summary=stats,
            env_name="Reacher",
            output_path=args.out_dir / "25_reacher_stage4_pruned_cem_pareto.png",
            save_pdf=True,
        )
        plt.close(f25)
        print(f"Saved: {args.out_dir / '25_reacher_stage4_pruned_cem_pareto.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
