"""Unit, physical-metric, plotting, and structural invariant tests for Push-T."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from icwm.action_geometry import (
    compute_gram_metrics,
    load_counterfactual_bank,
    summarize_jacobian_bank,
)
from icwm.plots import (
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)
from reproduce_pusht import (
    PUSHT_DOF_SCALES,
    PUSHT_HORIZON_SEC,
    pusht_pose_diff_vec,
    pusht_pose_vel_diff_vec,
    wrap_angle_rad,
)

CKPT_DIR = REPO_ROOT / "lewm-pusht"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "pusht_repro_n500.json"

SMOKE_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz"
SMOKE_REPRO_JSON = REPO_ROOT / "artifacts" / "smoke_pusht_repro.json"
QUICK_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz"
QUICK_REPRO_JSON = REPO_ROOT / "artifacts" / "quick_pusht_repro.json"


class TestPushTActionGeometry(unittest.TestCase):
    def test_wrap_angle_rad_and_5d_pose_scaling(self) -> None:
        # 0 <-> 2pi wraparound
        self.assertAlmostEqual(float(wrap_angle_rad(0.01 - (2.0 * np.pi - 0.01))), 0.02, places=12)
        self.assertAlmostEqual(float(wrap_angle_rad((2.0 * np.pi - 0.01) - 0.01)), -0.02, places=12)

        ref = np.array([256.0, 256.0, 256.0, 256.0, 2.0 * np.pi - 0.05])
        pert_rot = ref.copy()
        pert_rot[4] = 0.05  # true delta = +0.10 rad
        d_rot = pusht_pose_diff_vec(ref, pert_rot)
        self.assertEqual(d_rot.shape, (5,))
        self.assertAlmostEqual(float(d_rot[4]), 0.10 / np.sqrt(5.0), places=12)

        # Equal unit displacement: 51.2 px == 1.0 rad
        p_tr = ref.copy()
        p_tr[0] += PUSHT_DOF_SCALES[0]
        p_an = ref.copy()
        p_an[4] += 1.0
        self.assertAlmostEqual(
            float(np.linalg.norm(pusht_pose_diff_vec(ref, p_tr))),
            float(np.linalg.norm(pusht_pose_diff_vec(ref, p_an))),
            places=12,
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(pusht_pose_diff_vec(ref, p_tr))),
            1.0 / np.sqrt(5.0),
            places=12,
        )

        # 10-d pose+vel vector
        v_ref = np.zeros(5)
        v_pert = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        pv = pusht_pose_vel_diff_vec(ref, v_ref, ref, v_pert, horizon_sec=PUSHT_HORIZON_SEC)
        self.assertEqual(pv.shape, (10,))
        self.assertAlmostEqual(
            float(np.linalg.norm(pv)),
            (PUSHT_HORIZON_SEC / np.sqrt(5.0)) / np.sqrt(2.0),
            places=12,
        )

    def test_2d_pusht_sign_flip_and_no_topk(self) -> None:
        rng = np.random.default_rng(13)
        J_env = rng.standard_normal((192, 2))
        m = compute_gram_metrics(J_env, -J_env, top_k=2)
        self.assertAlmostEqual(m["D_G"], 0.0, places=12)
        self.assertAlmostEqual(m["theta1_deg"], 0.0, places=5)
        self.assertIsNone(m["topk_max_angle_deg"])
        self.assertAlmostEqual(m["cos_signed"], -1.0, places=12)
        self.assertEqual(len(m["c_k_signed"]), 2)
        for ck in m["c_k_signed"]:
            self.assertAlmostEqual(ck, -1.0, places=12)

    def test_plots_smoke_render_pusht_reference_none(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scales = {}
        for k, dg, th, wm in [("0.001", 0.42, 31.0, 34.0), ("0.003", 0.28, 19.0, 22.0), ("0.01", 0.16, 10.0, 12.0)]:
            scales[k] = {
                "D_G_median": dg, "D_G_ci95": [dg - 0.02, dg + 0.02],
                "D_iso_median": 0.55, "D_shuffle_median": 0.52, "D_rot_median": 0.65,
                "theta1_median_deg": th, "theta1_ci95_deg": [th - 2.0, th + 2.0],
                "cos_signed_median": 0.85, "c1_signed_median": 0.88,
                "wape_env_pct": 18.0, "wape_iso_pct": 28.0,
                "wape_model_pct": wm, "wape_oracle_pct": 25.0,
            }
        repro = {"meta": {"n_anchors": 500}, "scales": scales}

        def _enc_row(st: str, dg: float, kap: float = 4.0) -> dict:
            return {
                "stage": st,
                "cross_scale_1e3_to_1e2": {
                    "gram_change_median": dg, "gram_change_ci95": [dg - 0.01, dg + 0.01],
                    "top1_rot_median_deg": dg * 70.0,
                },
                "per_eps": {
                    "0.001": {"kappa_median": kap, "D_G_vs_model_median": 0.4},
                    "0.01": {"kappa_median": kap * 0.9, "D_G_vs_model_median": 0.2},
                },
            }

        enc = {
            "provenance": {"n_anchors": 500},
            "pre_encoder": [_enc_row("phys.pose", 0.02), _enc_row("rgb.pixels", 0.09)],
            "patch_tokens": [_enc_row(f"p{i}", 0.11) for i in range(14)],
            "cls_tokens": [_enc_row(f"c{i}", 0.14 + 0.02 * i) for i in range(14)],
            "blur_diagnostic": [_enc_row("blur(sigma=0.5)->enc.proj", 0.35), _enc_row("blur(sigma=1)->enc.proj", 0.30)],
        }

        def _pred_row(dg: float, gain: float, kap: float = 3.5) -> dict:
            return {
                "per_eps": {
                    "0.001": {
                        "D_G_median": dg, "D_G_vs_pose_median": dg, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.8, "c1_signed_median": 0.82,
                        "wape_raw_pct": 34.0, "wape_oracle_pct": 25.0,
                    },
                    "0.01": {
                        "D_G_median": dg * 0.5, "D_G_vs_pose_median": dg * 0.4, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.92, "c1_signed_median": 0.94,
                        "wape_raw_pct": 12.0, "wape_oracle_pct": 10.0,
                    },
                }
            }

        raw_keys = ["act.embed"] + [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.norm", "pred.out_proj"]
        logit_keys = [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.out_proj"]
        pred = {
            "provenance": {"n_anchors": 500},
            "raw_hidden": {k: _pred_row(0.4 - 0.03 * i, 0.8, 2.0 + 0.3 * i) for i, k in enumerate(raw_keys)},
            "logit_lens_all": {k: _pred_row(0.3, 0.15 + 0.14 * i) for i, k in enumerate(logit_keys)},
        }

        def _pm(nf: float, w: float = 20.0) -> dict:
            return {
                "metrics": {
                    "0.001": {"wape_raw_pct": 34.0, "gain_ratio_median": 0.8, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.97},
                    "0.01": {"wape_raw_pct": w, "gain_ratio_median": 0.95, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.98},
                }
            }

        patch = {
            "provenance": {"n_anchors": 500},
            "full_model": _pm(1.0, 12.0),
            "single_layer_sufficiency": {f"L{i}": _pm(0.16 + 0.03 * (i == 3)) for i in range(6)},
            "single_layer_necessity": {f"drop_L{i}": _pm(0.84, 24.0) for i in range(6)},
            "cumulative_prefix": {f"0..{i}": _pm((i + 1) / 6.0, 70.0 - 9.0 * i) for i in range(6)},
            "cumulative_suffix": {f"{i}..5": _pm((6 - i) / 6.0, 12.0 + 9.0 * i) for i in range(6)},
            "single_layer_gate_ablation": {f"ablate_gate_L{i}": _pm(0.84, 22.0) for i in range(6)},
            "non_oracle_adaln_steering": {
                "peak_layer_L3": {
                    "best_eta_by_train_1e3": 1.2,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 34.0 - (e == 1.2), "train_wape_1e2_pct": 12.0} for e in [1.0, 1.2]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
                "all_layers": {
                    "best_eta_by_train_1e3": 1.2,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 34.0 - 2.0 * (e == 1.2), "train_wape_1e2_pct": 12.0} for e in [1.0, 1.2]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
            },
        }

        for fig in (
            plot_baseline_reproduction(repro, reference_targets=None, env_name="Push-T"),
            plot_encoder_scale_curvature(enc, env_name="Push-T"),
            plot_predictor_depth_localization(pred, env_name="Push-T"),
            plot_adaln_patching_circuit(patch, env_name="Push-T"),
            plot_stage1_mechanistic_dashboard(repro, enc, pred, patch, env_name="Push-T"),
        ):
            plt.close(fig)

    def _assert_bank_and_repro_valid(self, bank_path: Path, repro_path: Path, expected_mode: str) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.action_dim, 2)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))
        with np.load(bank_path) as d:
            for k in ("init_state", "is_contact_base", "n_contacts_base", "is_contact_branch_flip"):
                self.assertIn(k, d.files)

        rep = json.loads(repro_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["meta"]["mode"], expected_mode)
        gates = rep["meta"]["replay_gates"]
        self.assertEqual(gates["max_ctx_pix_diff"], 0)
        self.assertEqual(gates["max_branch_pix_diff"], 0)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)

    def test_pusht_smoke_artifacts(self) -> None:
        if not (SMOKE_BANK_PATH.exists() and SMOKE_REPRO_JSON.exists()):
            self.skipTest("Run --smoke scripts first.")
        self._assert_bank_and_repro_valid(SMOKE_BANK_PATH, SMOKE_REPRO_JSON, "smoke")

    def test_pusht_quick_artifacts(self) -> None:
        if not (QUICK_BANK_PATH.exists() and QUICK_REPRO_JSON.exists()):
            self.skipTest("Run --quick scripts first.")
        self._assert_bank_and_repro_valid(QUICK_BANK_PATH, QUICK_REPRO_JSON, "quick")

    def test_pusht_bank_and_invariants(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists() and REPRO_JSON.exists()):
            self.skipTest("Requires lewm-pusht, pusht_anchors_v1.npz, and pusht_repro_n500.json.")
        from world_model_lens.backends import LeWMAdapter

        self._assert_bank_and_repro_valid(BANK_PATH, REPRO_JSON, "full")
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        if rep["repeatability"]["enabled"]:
            for sc, icc in rep["repeatability"]["repeat_icc_by_scale"].items():
                self.assertGreater(icc, 0.99, f"Low repeat_ICC at eps={sc}: {icc}")

        # Hard structural invariants (independent of anchor-paper target numbers)
        s13 = rep["scales"][f"{rep['meta']['eps_grid'][0]:g}"]
        self.assertLess(
            s13["paired_model_minus_shuffle"][2],
            0.0,
            "Expected model - shuffle 95% CI upper bound < 0 at smallest eps",
        )
        self.assertLessEqual(
            s13["wape_env_pct"],
            s13["wape_model_pct"],
            "Expected env-Gram WAPE <= model WAPE at smallest eps",
        )

        # Diagnostic-only checks (contact discontinuities may legitimately invert Table 6;
        # strong models may legitimately beat isotropic WAPE)
        t6 = rep["table6_output_spaces"]
        print(
            "\n[Diag] Overall Table-6 cross-scale Gram change (1e-3 -> 1e-2): "
            f"pose={t6['Physical pose']['gram_change_median']:.4f}, "
            f"pix={t6['Pixels']['gram_change_median']:.4f}, "
            f"env_emb={t6['Embedding (env)']['gram_change_median']:.4f}, "
            f"mod_emb={t6['Embedding (model)']['gram_change_median']:.4f}"
        )
        print(
            f"[Diag] WAPE @eps_small: env={s13['wape_env_pct']:.1f}%, "
            f"iso={s13['wape_iso_pct']:.1f}%, model={s13['wape_model_pct']:.1f}%, "
            f"oracle={s13['wape_oracle_pct']:.1f}%"
        )

        # Adapter bit-parity check against saved bank
        device = "cuda" if torch.cuda.is_available() else "cpu"
        adapter = LeWMAdapter.from_checkpoint(CKPT_DIR, device=device, freeze=True)
        bank = load_counterfactual_bank(BANK_PATH)
        s_chk = summarize_jacobian_bank(bank.J_env_emb[0], bank.J_mod_emb[0], bank.episode_ids, n_boot=100)
        self.assertTrue(np.isfinite(s_chk["D_G_median"]))

        eps = float(bank.eps_grid[0])
        for idx in range(3):
            a_seqs, h_v = bank.perturbed_sequences_for_scale(idx, eps)
            z_ctx = torch.from_numpy(bank.context_embs[idx]).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                pred = adapter.forward(
                    z_ctx.unsqueeze(0).expand(a_seqs.shape[0], -1, -1),
                    torch.from_numpy(a_seqs).to(device=device, dtype=torch.float32),
                )[:, -1, :].double().cpu().numpy()
            J_rec = np.column_stack(
                [(pred[2 * d] - pred[2 * d + 1]) / (2.0 * h_v[d]) for d in range(bank.action_dim)]
            )
            self.assertLess(compute_gram_metrics(bank.J_mod_emb[0, idx], J_rec, top_k=2)["D_G"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
