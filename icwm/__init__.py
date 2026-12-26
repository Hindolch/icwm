"""ICWM 2027 research analysis & visualization package."""

from icwm.action_geometry import (
    AffineTunedLens,
    CounterfactualBank,
    compute_calibration_references,
    compute_gram_metrics,
    compute_one_sided_wape,
    compute_wape,
    cross_scale_gram_change,
    episode_cluster_bootstrap_ci,
    load_counterfactual_bank,
    split_episodes_train_test,
    summarize_jacobian_bank,
)
from icwm.plots import (
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)

__all__ = [
    "AffineTunedLens",
    "CounterfactualBank",
    "compute_calibration_references",
    "compute_gram_metrics",
    "compute_one_sided_wape",
    "compute_wape",
    "cross_scale_gram_change",
    "episode_cluster_bootstrap_ci",
    "load_counterfactual_bank",
    "split_episodes_train_test",
    "summarize_jacobian_bank",
    "plot_baseline_reproduction",
    "plot_encoder_scale_curvature",
    "plot_predictor_depth_localization",
    "plot_adaln_patching_circuit",
    "plot_stage1_mechanistic_dashboard",
]
