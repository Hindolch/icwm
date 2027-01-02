"""Render Stage 3 Reacher closed-loop CEM dissociation & dose-response figures (22_, 23_)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.plots import (
    plot_stage3_cem_dissociation,
    plot_stage3_cem_dose_response,
)


def main() -> None:
    artifacts = REPO_ROOT / "artifacts"
    out_dir = REPO_ROOT / "our_Research_viz_res"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage3 = json.loads(
        (artifacts / "interventions" / "reacher_cem_interventions_n50.json").read_text(encoding="utf-8")
    )
    patch = json.loads(
        (artifacts / "patching" / "reacher_adaln_patch.json").read_text(encoding="utf-8")
    )

    f22 = plot_stage3_cem_dissociation(
        stage3,
        patch,
        env_name="Reacher",
        output_path=out_dir / "22_reacher_stage3_cem_dissociation.png",
        save_pdf=True,
    )
    plt.close(f22)
    print(f"Saved: {out_dir / '22_reacher_stage3_cem_dissociation.png'} (+ .pdf)")

    has_dose = any(
        v.get("spec", {}).get("group") == "dose_action_all"
        for v in stage3.get("conditions", {}).values()
    )
    if has_dose:
        f23 = plot_stage3_cem_dose_response(
            stage3,
            env_name="Reacher",
            output_path=out_dir / "23_reacher_stage3_cem_dose_response.png",
            save_pdf=True,
        )
        plt.close(f23)
        print(f"Saved: {out_dir / '23_reacher_stage3_cem_dose_response.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
