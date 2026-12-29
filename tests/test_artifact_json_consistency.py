"""Comprehensive consistency and target-parity checks for all saved artifacts/*.json files.

Runs purely on saved JSON reports (no GPU, MuJoCo, or pymunk required).
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.action_geometry import CUBE_2610_TARGETS, REACHER_2610_TARGETS

ARTIFACTS = REPO_ROOT / "artifacts"

ENV_FILES = {
    "reacher": {
        "repro": ARTIFACTS / "reacher_2610_repro_n458.json",
        "enc": ARTIFACTS / "reacher_stage1_encoder.json",
        "pred": ARTIFACTS / "reacher_stage1_predictor.json",
        "patch": ARTIFACTS / "patching" / "reacher_adaln_patch.json",
        "cem": ARTIFACTS / "reacher_cem_eval_50_lossless.json",
        "stats": None,
        "eps_grid": ["0.001", "0.003", "0.01"],
    },
    "cube": {
        "repro": ARTIFACTS / "cube_2610_repro_n500.json",
        "enc": ARTIFACTS / "cube_stage2_encoder.json",
        "pred": ARTIFACTS / "cube_stage2_predictor.json",
        "patch": ARTIFACTS / "patching" / "cube_adaln_patch.json",
        "cem": ARTIFACTS / "cube_cem_eval.json",
        "stats": ARTIFACTS / "datasets" / "cube_action_stats.json",
        "eps_grid": ["0.001", "0.003", "0.01"],
    },
    "pusht": {
        "repro": ARTIFACTS / "pusht_repro_n500.json",
        "enc": ARTIFACTS / "pusht_stage2_encoder.json",
        "pred": ARTIFACTS / "pusht_stage2_predictor.json",
        "patch": ARTIFACTS / "patching" / "pusht_adaln_patch.json",
        "cem": ARTIFACTS / "pusht_cem_eval.json",
        "stats": ARTIFACTS / "datasets" / "pusht_action_stats.json",
        "eps_grid": ["0.003", "0.01", "0.03"],
    },
    "tworooms": {
        "repro": ARTIFACTS / "tworooms_repro_n500.json",
        "enc": ARTIFACTS / "tworooms_stage2_encoder.json",
        "pred": ARTIFACTS / "tworooms_stage2_predictor.json",
        "patch": ARTIFACTS / "patching" / "tworooms_adaln_patch.json",
        "cem": ARTIFACTS / "tworooms_cem_eval.json",
        "stats": ARTIFACTS / "datasets" / "tworooms_action_stats.json",
        "eps_grid": ["0.001", "0.003", "0.01"],
    },
}


class TestArtifactJSONConsistency(unittest.TestCase):
    def _load(self, path: Path) -> dict:
        if not path.exists():
            self.skipTest(f"Missing artifact JSON: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _assert_ci_brackets(self, med: float, ci: list[float], label: str) -> None:
        self.assertTrue(math.isfinite(med), f"{label}: median not finite ({med})")
        self.assertEqual(len(ci), 2, f"{label}: CI length != 2")
        self.assertLessEqual(ci[0], med + 1e-12, f"{label}: CI lo > med ({ci[0]} > {med})")
        self.assertLessEqual(med, ci[1] + 1e-12, f"{label}: med > CI hi ({med} > {ci[1]})")

    # ------------------------------------------------------------------
    # 1. Anchor-Paper Parity (Reacher & Cube only, across ALL scales)
    # ------------------------------------------------------------------

    def test_reacher_2610_json_targets(self) -> None:
        rep = self._load(ENV_FILES["reacher"]["repro"])
        self.assertEqual(rep["meta"]["n_anchors"], REACHER_2610_TARGETS["n_anchors"])
        gates = rep["meta"]["replay_gates"]
        self.assertEqual(gates["max_ctx_pix_diff"], 0)
        self.assertEqual(gates["max_branch_pix_diff"], 0)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)

        for k, tgt in REACHER_2610_TARGETS["scales"].items():
            s = rep["scales"][k]
            self.assertAlmostEqual(s["D_G_median"], tgt["D_G"], delta=0.05)
            self.assertAlmostEqual(s["theta1_median_deg"], tgt["theta1_deg"], delta=4.0)
            self.assertAlmostEqual(s["wape_model_pct"], tgt["wape_model_pct"], delta=3.0)

        s13 = rep["scales"]["0.001"]
        t13 = REACHER_2610_TARGETS["scales"]["0.001"]
        self.assertAlmostEqual(s13["kappa_env_median"], t13["kappa_env"], delta=1.0)
        self.assertAlmostEqual(s13["kappa_mod_median"], t13["kappa_model"], delta=1.0)
        self.assertAlmostEqual(s13["gain_ratio_median"], t13["gain_ratio_approx"], delta=0.10)
        self.assertLess(s13["paired_model_minus_shuffle"][2], 0.0)
        self.assertAlmostEqual(s13["wape_env_pct"], t13["wape_env_pct"], delta=3.0)
        self.assertAlmostEqual(s13["wape_iso_pct"], t13["wape_iso_pct"], delta=3.0)
        self.assertAlmostEqual(s13["wape_onesided_pct"], t13["wape_onesided_env_pct"], delta=3.0)

        t6 = rep["table6_output_spaces"]
        t6_ref = REACHER_2610_TARGETS["table6_cross_scale"]
        self.assertLess(t6["Physical pose"]["gram_change_median"], 1e-5)
        self.assertAlmostEqual(t6["Pixels"]["gram_change_median"], t6_ref["pixels_gram_change"], delta=0.03)
        self.assertAlmostEqual(t6["Embedding (env)"]["gram_change_median"], t6_ref["env_emb_gram_change"], delta=0.05)
        self.assertLess(t6["Embedding (model)"]["top1_rotation_deg_median"], 0.1)

    def test_cube_2610_json_targets(self) -> None:
        rep = self._load(ENV_FILES["cube"]["repro"])
        self.assertEqual(rep["meta"]["n_anchors"], CUBE_2610_TARGETS["n_anchors"])
        gates = rep["meta"]["replay_gates"]
        self.assertLessEqual(gates["max_ctx_pix_diff"], 1)
        self.assertLessEqual(gates["max_branch_pix_diff"], 1)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)

        s13 = rep["scales"]["0.001"]
        t13 = CUBE_2610_TARGETS["scales"]["0.001"]
        self.assertAlmostEqual(s13["D_G_median"], t13["D_G"], delta=0.06)
        self.assertAlmostEqual(s13["theta1_median_deg"], t13["theta1_deg"], delta=6.0)
        self.assertAlmostEqual(s13["topk_angle_median_deg"], t13["top2_angle_deg"], delta=6.0)
        self.assertGreater(s13["kappa_mod_median"], s13["kappa_env_median"] * 2.0)
        self.assertAlmostEqual(s13["gain_ratio_median"], t13["gain_ratio_approx"], delta=0.15)
        self.assertLess(s13["paired_model_minus_shuffle"][2], 0.0)
        self.assertAlmostEqual(s13["wape_env_pct"], t13["wape_env_pct"], delta=4.0)
        self.assertAlmostEqual(s13["wape_iso_pct"], t13["wape_iso_pct"], delta=4.0)
        self.assertAlmostEqual(s13["wape_model_pct"], t13["wape_model_pct"], delta=6.0)
        self.assertAlmostEqual(s13["wape_oracle_pct"], t13["wape_oracle_pct"], delta=6.0)
        self.assertAlmostEqual(s13["wape_onesided_pct"], t13["wape_onesided_env_pct"], delta=5.0)
        self.assertLess(s13["wape_pose_frac"] * 100.0, 0.1)
        self.assertAlmostEqual(s13["wape_pix_frac"] * 100.0, t13["wape_pix_pct"], delta=2.0)

        # Spectral-gap subsets (App. C) & intermediate scale 0.003 + large scale 0.01
        self.assertGreater(s13["gap1_ge_01"]["n"], 350)
        self.assertGreater(s13["gap2_ge_01"]["n"], 200)
        s03 = rep["scales"]["0.003"]
        s12 = rep["scales"]["0.01"]
        t12 = CUBE_2610_TARGETS["scales"]["0.01"]
        self.assertTrue(s12["D_G_median"] < s03["D_G_median"] < s13["D_G_median"])
        self.assertAlmostEqual(s12["D_G_median"], t12["D_G"], delta=0.05)
        self.assertAlmostEqual(s12["theta1_median_deg"], t12["theta1_deg"], delta=5.0)

        t6 = rep["table6_output_spaces"]
        t6_ref = CUBE_2610_TARGETS["table6_cross_scale"]
        self.assertAlmostEqual(t6["Physical pose"]["gram_change_median"], t6_ref["phys_pose_gram_change"], delta=0.015)
        self.assertAlmostEqual(t6["Pose + velocity"]["gram_change_median"], t6_ref["phys_posevel_gram_change"], delta=0.015)
        self.assertAlmostEqual(t6["Pixels"]["gram_change_median"], t6_ref["pixels_gram_change"], delta=0.025)
        self.assertAlmostEqual(t6["Embedding (env)"]["gram_change_median"], t6_ref["env_emb_gram_change"], delta=0.06)
        self.assertLess(t6["Embedding (model)"]["top1_rotation_deg_median"], 0.1)

        r = rep["repeatability"]
        self.assertTrue(r["enabled"])
        for sc, icc in r["repeat_icc_by_scale"].items():
            self.assertGreater(icc, 0.99, f"Cube repeat ICC failed at {sc}")
        self.assertAlmostEqual(r["cross_scale_icc_D_G"], CUBE_2610_TARGETS["repeatability"]["cross_scale_icc"], delta=0.08)
        for pair, rho in r["cross_scale_spearman_D_G"].items():
            self.assertGreater(rho, 0.10, f"Unexpected low cross-scale Spearman {pair}: {rho}")

    # ------------------------------------------------------------------
    # 2. Cross-File Consistency & Invariants Across ALL 4 Envs & ALL 3 Scales
    # ------------------------------------------------------------------

    def test_cross_json_consistency_all_envs(self) -> None:
        for env, cfg in ENV_FILES.items():
            with self.subTest(env=env):
                repro = self._load(cfg["repro"])
                enc = self._load(cfg["enc"])
                pred = self._load(cfg["pred"])
                patch = self._load(cfg["patch"])
                eps_grid = cfg["eps_grid"]
                sm, mid, lg = eps_grid
                n_anc = repro["meta"]["n_anchors"]

                # --- A. Repro: all 3 scales monotonic, CIs valid, signed alignment positive ---
                self.assertEqual([f"{e:g}" for e in repro["meta"]["eps_grid"]], eps_grid)
                for k in eps_grid:
                    sc = repro["scales"][k]
                    self._assert_ci_brackets(sc["D_G_median"], sc["D_G_ci95"], f"{env}.repro[{k}].D_G")
                    self._assert_ci_brackets(sc["theta1_median_deg"], sc["theta1_ci95_deg"], f"{env}.repro[{k}].th1")
                    self.assertGreater(sc["cos_signed_median"], 0.0)
                    self.assertGreater(sc["c1_signed_median"], 0.0)
                    self.assertLessEqual(sc["wape_env_pct"], sc["wape_model_pct"])
                    self.assertLess(sc["paired_model_minus_shuffle"][2], 0.0)
                self.assertGreater(repro["scales"][sm]["D_G_median"], repro["scales"][mid]["D_G_median"])
                self.assertGreater(repro["scales"][mid]["D_G_median"], repro["scales"][lg]["D_G_median"])
                self.assertGreater(repro["scales"][sm]["theta1_median_deg"], repro["scales"][lg]["theta1_median_deg"])
                self.assertGreater(repro["scales"][sm]["wape_model_pct"], repro["scales"][lg]["wape_model_pct"])

                # --- B. Encoder JSON: stages, blur reduces fragility, Table-6 & per-scale parity ---
                self.assertEqual(enc["provenance"]["n_anchors"], n_anc)
                self.assertEqual(len(enc["pre_encoder"]), 3)
                self.assertEqual(len(enc["patch_tokens"]), 14)
                self.assertEqual(len(enc["cls_tokens"]), 14)
                self.assertGreaterEqual(len(enc["blur_diagnostic"]), 2)

                self.assertAlmostEqual(
                    enc["pre_encoder"][0]["cross_scale_1e3_to_1e2"]["gram_change_median"],
                    repro["table6_output_spaces"]["Physical pose"]["gram_change_median"],
                    places=4,
                )
                raw_env_cs = enc["cls_tokens"][-1]["cross_scale_1e3_to_1e2"]["gram_change_median"]
                self.assertAlmostEqual(
                    raw_env_cs,
                    repro["table6_output_spaces"]["Embedding (env)"]["gram_change_median"],
                    delta=0.01 if env == "cube" else 1e-4,
                )
                blur_1px = [b for b in enc["blur_diagnostic"] if "sigma=1" in b["stage"]][0]
                self.assertLess(
                    blur_1px["cross_scale_1e3_to_1e2"]["gram_change_median"],
                    raw_env_cs,
                )
                for k in eps_grid:
                    self.assertAlmostEqual(
                        enc["cls_tokens"][-1]["per_eps"][k]["D_G_vs_model_median"],
                        repro["scales"][k]["D_G_median"],
                        delta=0.01 if env == "cube" else 5e-4,
                    )

                # --- C. Predictor JSON: stages, parity across ALL 3 scales, L5 == out_proj, Tuned-Lens ---
                self.assertEqual(pred["provenance"]["n_anchors"], n_anc)
                self.assertEqual(pred["provenance"]["n_train"] + pred["provenance"]["n_test"], n_anc)
                self.assertLess(pred["provenance"]["max_out_proj_DG_diff"], 1e-3)
                self.assertEqual(len(pred["raw_hidden"]), 9)
                self.assertEqual(len(pred["logit_lens_all"]), 7)

                for k in eps_grid:
                    p_out = pred["logit_lens_all"]["pred.out_proj"]["per_eps"][k]
                    p_raw_out = pred["raw_hidden"]["pred.out_proj"]["per_eps"][k]
                    p_l5 = pred["logit_lens_all"]["pred.blocks.5.resid_post"]["per_eps"][k]
                    rep_k = repro["scales"][k]
                    self.assertAlmostEqual(p_out["D_G_median"], rep_k["D_G_median"], delta=1e-3)
                    self.assertAlmostEqual(p_out["theta1_median_deg"], rep_k["theta1_median_deg"], delta=0.1)
                    self.assertAlmostEqual(p_out["gain_ratio_median"], rep_k["gain_ratio_median"], delta=1e-3)
                    self.assertAlmostEqual(p_out["cos_signed_median"], rep_k["cos_signed_median"], delta=1e-3)
                    self.assertAlmostEqual(p_out["wape_raw_pct"], rep_k["wape_model_pct"], delta=0.02)
                    self.assertAlmostEqual(p_raw_out["D_G_median"], p_out["D_G_median"], delta=1e-5)
                    self.assertAlmostEqual(p_l5["D_G_median"], p_out["D_G_median"], delta=1e-4)
                    self.assertLessEqual(
                        p_out["test_split_wape_cal_pct"],
                        p_out["test_split_wape_raw_pct"] + 0.5,
                    )

                if pred.get("residual_tuned_lens_test_split"):
                    r2_l0 = pred["residual_tuned_lens_test_split"]["pred.blocks.0.resid_post"]["r2_to_pred_out_test"]
                    r2_l5 = pred["residual_tuned_lens_test_split"]["pred.blocks.5.resid_post"]["r2_to_pred_out_test"]
                    self.assertGreater(r2_l0, 0.0)
                    self.assertGreater(r2_l5, 0.90)
                    self.assertGreater(r2_l5, r2_l0)

                # --- D. AdaLN Patching JSON: parity across ALL 3 scales, additive integrator, steering ---
                self.assertEqual(patch["provenance"]["n_anchors"], n_anc)
                self.assertLess(patch["provenance"]["max_full_model_DG_diff"], 1e-3)
                for k in eps_grid:
                    fm = patch["full_model"]["metrics"][k]
                    self.assertAlmostEqual(fm["D_G_median"], repro["scales"][k]["D_G_median"], delta=1e-3)
                    self.assertAlmostEqual(fm["wape_raw_pct"], repro["scales"][k]["wape_model_pct"], delta=0.02)
                    self.assertAlmostEqual(
                        patch["cumulative_prefix"]["0..5"]["metrics"][k]["D_G_median"],
                        fm["D_G_median"],
                        delta=1e-5,
                    )
                    self.assertAlmostEqual(
                        patch["cumulative_suffix"]["0..5"]["metrics"][k]["D_G_median"],
                        fm["D_G_median"],
                        delta=1e-5,
                    )
                    for l_i in range(6):
                        self.assertGreater(
                            patch["single_layer_sufficiency"][f"L{l_i}"]["metrics"][k]["cos_signed_vs_full_median"],
                            0.75,
                        )
                        self.assertGreater(
                            patch["single_layer_gate_ablation"][f"ablate_gate_L{l_i}"]["metrics"][k]["wape_raw_pct"],
                            0.0,
                        )

                suff_sum = sum(
                    patch["single_layer_sufficiency"][f"L{i}"]["metrics"][lg]["norm_frac_of_full_median"]
                    for i in range(6)
                )
                nec_sum = sum(
                    1.0 - patch["single_layer_necessity"][f"drop_L{i}"]["metrics"][lg]["norm_frac_of_full_median"]
                    for i in range(6)
                )
                self.assertTrue(0.85 <= suff_sum <= 1.20, f"{env} suff_sum={suff_sum}")
                self.assertTrue(0.85 <= nec_sum <= 1.20, f"{env} nec_sum={nec_sum}")

                steer = patch["non_oracle_adaln_steering"]
                all_st = steer["all_layers"]
                best_row_13 = min(
                    all_st["sweep_train"],
                    key=lambda r: r["train_wape_1e3_pct"] if math.isfinite(r["train_wape_1e3_pct"]) else float("inf"),
                )
                best_row_12 = min(
                    all_st["sweep_train"],
                    key=lambda r: r["train_wape_1e2_pct"] if math.isfinite(r["train_wape_1e2_pct"]) else float("inf"),
                )
                self.assertEqual(all_st["best_eta_by_train_1e3"], best_row_13["eta"])
                self.assertEqual(all_st["best_eta_by_train_1e2"], best_row_12["eta"])
                self.assertLessEqual(
                    all_st["test_at_best_eta_1e3"][sm]["wape_raw_pct"],
                    all_st["test_baseline_eta_1.0"][sm]["wape_raw_pct"] + 1e-6,
                )

                # --- E. Regime splits across ALL 4 JSONs on Push-T & Two-Rooms ---
                if "regimes" in repro:
                    for name, doc in [("repro", repro), ("enc", enc), ("pred", pred), ("patch", patch)]:
                        regs = doc["regimes"]
                        self.assertFalse(regs["free_space"].get("skipped", False), f"{env}.{name} free_space skipped")
                        self.assertFalse(regs["contact"].get("skipped", False), f"{env}.{name} contact skipped")

                # --- F. Dataset action stats parity ---
                if cfg["stats"] is not None and cfg["stats"].exists():
                    st = json.loads(cfg["stats"].read_text(encoding="utf-8"))
                    for a, b in zip(st["action_mean"], repro["meta"]["action_mean"]):
                        self.assertAlmostEqual(a, b, delta=1e-3)
                    for a, b in zip(st["action_std"], repro["meta"]["action_std"]):
                        self.assertAlmostEqual(a, b, delta=1e-3)

    # ------------------------------------------------------------------
    # 3. CEM Evaluation JSONs
    # ------------------------------------------------------------------

    def test_cem_eval_jsons(self) -> None:
        for env, cfg in ENV_FILES.items():
            if not cfg["cem"].exists():
                continue
            with self.subTest(env=env):
                cem = json.loads(cfg["cem"].read_text(encoding="utf-8"))
                self.assertEqual(len(cem["episode_successes"]), cem["num_eval"])
                self.assertEqual(len(cem["eval_episodes"]), cem["num_eval"])
                self.assertEqual(len(cem["eval_starts"]), cem["num_eval"])
                self.assertEqual(cem["num_success"], sum(bool(x) for x in cem["episode_successes"]))
                self.assertAlmostEqual(
                    cem["success_rate"],
                    100.0 * cem["num_success"] / cem["num_eval"],
                    places=4,
                )

                rc = cem["rollout_check"]
                self.assertLess(rc["mse_1step_true"], rc["mse_1step_zero"])
                self.assertLess(rc["mse_1step_true"], rc["mse_1step_copy"])
                self.assertLess(rc["mse_5step_true"], rc["mse_5step_copy"])
                self.assertLess(abs(rc["emb_mean"]), 0.25)
                self.assertTrue(0.7 < rc["emb_std"] < 1.3)

                if env == "pusht":
                    vp = cem["visual_parity"]
                    self.assertLess(vp["with_target_true_emb_mse"], vp["with_target_false_emb_mse"])
                if env == "tworooms":
                    vp = cem["visual_parity"]
                    self.assertLess(vp["render_target_false_emb_mse"], vp["render_target_true_emb_mse"])
                if env == "reacher":
                    # Reacher CEM fits its scaler on its own 60-ep random_eval.h5 (~6k steps),
                    # independent of reproduce_reacher_2610.py's ~98k-step uniform sample.
                    for m, s in zip(cem["action_scaler"]["mean"], cem["action_scaler"]["std"]):
                        self.assertAlmostEqual(m, 0.0, delta=0.03)
                        self.assertAlmostEqual(s, 1.0 / (3.0 ** 0.5), delta=0.03)
                elif cfg["repro"].exists():
                    repro = json.loads(cfg["repro"].read_text(encoding="utf-8"))
                    for a, b in zip(cem["action_scaler"]["mean"], repro["meta"]["action_mean"]):
                        self.assertAlmostEqual(a, b, places=5)
                    for a, b in zip(cem["action_scaler"]["std"], repro["meta"]["action_std"]):
                        self.assertAlmostEqual(a, b, places=5)

                if cfg["stats"] is not None and cfg["stats"].exists():
                    st = json.loads(cfg["stats"].read_text(encoding="utf-8"))
                    for a, b in zip(st["action_mean"], cem["action_scaler"]["mean"]):
                        self.assertAlmostEqual(a, b, delta=1e-3)
                    for a, b in zip(st["action_std"], cem["action_scaler"]["std"]):
                        self.assertAlmostEqual(a, b, delta=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
