"""Unit, physical-metric, bank/cache integrity, plotting, and parity tests for OGBench Cube."""

from __future__ import annotations

import os
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from icwm.action_geometry import (
    CUBE_2610_TARGETS,
    compute_gram_metrics,
    compute_physical_pose_scales,
    episode_cluster_bootstrap_ci,
    load_counterfactual_bank,
    phys_pose_tangent,
    phys_pose_vel_vec,
    summarize_jacobian_bank,
)
from icwm.plots import (
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)

CKPT_DIR = REPO_ROOT / "lewm-cube"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "cube_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "cube_2610_repro_n500.json"
ENC_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "cube_enc_layers.npz"
PRED_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "cube_pred_layers.npz"

SMOKE_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "smoke_cube_anchors_v1.npz"
SMOKE_REPRO_JSON = REPO_ROOT / "artifacts" / "smoke_cube_2610_repro.json"
QUICK_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "quick_cube_anchors_v1.npz"
QUICK_REPRO_JSON = REPO_ROOT / "artifacts" / "quick_cube_2610_repro.json"
CUBE_HELDOUT_BASE_SEED = 20261021


class TestCubeActionGeometry(unittest.TestCase):
    def test_5d_cube_top2_angle_and_signed_c_k(self) -> None:
        rng = np.random.default_rng(7)
        J_env = rng.standard_normal((192, 5))
        m = compute_gram_metrics(J_env, -J_env, top_k=2)
        self.assertAlmostEqual(m["D_G"], 0.0, places=12)
        self.assertAlmostEqual(m["theta1_deg"], 0.0, places=5)
        self.assertAlmostEqual(m["topk_max_angle_deg"], 0.0, places=5)
        self.assertAlmostEqual(m["cos_signed"], -1.0, places=12)
        self.assertEqual(len(m["c_k_signed"]), 5)
        for ck in m["c_k_signed"]:
            self.assertAlmostEqual(ck, -1.0, places=12)

    def test_multi_anchor_episode_cluster_bootstrap(self) -> None:
        ep_ids = np.repeat(np.arange(100), 5)
        vals = np.linspace(0.1, 0.9, 500)
        med, lo, hi = episode_cluster_bootstrap_ci(vals, ep_ids, n_boot=200, seed=42)
        self.assertAlmostEqual(med, 0.5, places=6)
        self.assertLess(lo, med)
        self.assertLess(med, hi)

    def test_appendix_d1_mixed_dof_pose_scales(self) -> None:
        import mujoco

        xml = """
        <mujoco>
          <worldbody>
            <body name="arm" pos="0 0 0">
              <joint name="j_slide" type="slide" axis="1 0 0"/>
              <joint name="j_hinge" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
            </body>
            <body name="cube" pos="0 0 0.2">
              <freejoint name="j_free"/>
              <geom type="box" size="0.02 0.02 0.02"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d_ref = mujoco.MjData(m)
        d_pert = mujoco.MjData(m)
        mujoco.mj_resetData(m, d_ref)
        mujoco.mj_resetData(m, d_pert)

        scales = compute_physical_pose_scales(m, trans_scale_m=0.1, rot_scale_rad=1.0)
        np.testing.assert_allclose(scales, [0.1, 1.0, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])

        d_pert.qpos[0] = 0.1
        p_slide = phys_pose_tangent(m, d_ref.qpos, d_pert.qpos, dof_scales=scales)
        d_pert.qpos[0] = 0.0
        d_pert.qpos[1] = 1.0
        p_hinge = phys_pose_tangent(m, d_ref.qpos, d_pert.qpos, dof_scales=scales)
        self.assertAlmostEqual(float(np.linalg.norm(p_slide)), float(np.linalg.norm(p_hinge)), places=10)

        pv = phys_pose_vel_vec(
            m, d_ref.qpos, d_ref.qvel, d_pert.qpos, d_pert.qvel, horizon_sec=0.25, dof_scales=scales
        )
        self.assertEqual(pv.shape, (16,))

    def test_fit_residual_tuned_lens_synthetic(self) -> None:
        from stage2_localize_predictor_cube import fit_residual_tuned_lens

        class _DummyModel:
            training = False

        class _DummyAdapter:
            model = _DummyModel()

            def __init__(self, W_out: torch.Tensor) -> None:
                self.W_out = W_out

            def logit_lens(self, h: torch.Tensor) -> torch.Tensor:
                return torch.tanh(h) @ self.W_out.T

        torch.manual_seed(0)
        d = 16
        W_out = torch.randn(d, d) * 0.3
        adapter = _DummyAdapter(W_out)
        H = torch.randn(64, d)
        Z = adapter.logit_lens(1.4 * H + 0.2)

        with torch.no_grad():
            loss_before = float(torch.mean((adapter.logit_lens(H) - Z) ** 2))
        delta = fit_residual_tuned_lens(
            adapter, H.numpy(), Z.numpy(), device="cpu", steps=120, lr=5e-2, weight_decay=1e-4
        )
        self.assertFalse(delta.training)
        self.assertFalse(adapter.model.training)
        with torch.no_grad():
            loss_after = float(torch.mean((adapter.logit_lens(H + delta(H)) - Z) ** 2))
        self.assertLess(loss_after, loss_before * 0.2)

    def test_plots_smoke_render_cube_schema(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scales = {}
        for k, dg, th, wm in [("0.001", 0.51, 41.5, 56.4), ("0.003", 0.38, 30.0, 44.0), ("0.01", 0.27, 21.0, 32.0)]:
            scales[k] = {
                "D_G_median": dg, "D_G_ci95": [dg - 0.02, dg + 0.02],
                "D_iso_median": 0.61, "D_shuffle_median": 0.57, "D_rot_median": 0.72,
                "theta1_median_deg": th, "theta1_ci95_deg": [th - 2.0, th + 2.0],
                "topk_angle_median_deg": th - 1.0,
                "cos_signed_median": 0.75, "c1_signed_median": 0.80,
                "wape_env_pct": 28.0, "wape_iso_pct": 38.2,
                "wape_model_pct": wm, "wape_oracle_pct": 32.3,
            }
        repro = {"meta": {"n_anchors": 500}, "scales": scales}

        def _enc_row(st: str, dg: float, kap: float = 100.0) -> dict:
            return {
                "stage": st,
                "cross_scale_1e3_to_1e2": {
                    "gram_change_median": dg, "gram_change_ci95": [dg - 0.01, dg + 0.01],
                    "top1_rot_median_deg": dg * 80.0,
                },
                "per_eps": {
                    "0.001": {"kappa_median": kap, "D_G_vs_model_median": 0.5},
                    "0.01": {"kappa_median": kap * 0.9, "D_G_vs_model_median": 0.3},
                },
            }

        enc = {
            "provenance": {"n_anchors": 500},
            "pre_encoder": [_enc_row("phys.pose", 0.027, 50.0), _enc_row("rgb.pixels", 0.08, 120.0)],
            "patch_tokens": [_enc_row(f"p{i}", 0.10) for i in range(14)],
            "cls_tokens": [_enc_row(f"c{i}", 0.15 + 0.02 * i, 500.0 + 300.0 * i) for i in range(14)],
            "blur_diagnostic": [_enc_row("blur(sigma=0.5)->enc.proj", 0.40), _enc_row("blur(sigma=1)->enc.proj", 0.35)],
        }

        def _pred_row(dg: float, gain: float, kap: float = 1000.0) -> dict:
            return {
                "per_eps": {
                    "0.001": {
                        "D_G_median": dg, "D_G_vs_pose_median": dg, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.7, "c1_signed_median": 0.75,
                        "wape_raw_pct": 56.0, "wape_oracle_pct": 32.0,
                    },
                    "0.01": {
                        "D_G_median": dg * 0.6, "D_G_vs_pose_median": dg * 0.5, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.85, "c1_signed_median": 0.9,
                        "wape_raw_pct": 40.0, "wape_oracle_pct": 22.0,
                    },
                }
            }

        raw_keys = ["act.embed"] + [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.norm", "pred.out_proj"]
        logit_keys = [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.out_proj"]
        pred = {
            "provenance": {"n_anchors": 500},
            "raw_hidden": {k: _pred_row(0.5 - 0.03 * i, 0.5, 100.0 * (i + 1)) for i, k in enumerate(raw_keys)},
            "logit_lens_all": {k: _pred_row(0.4, 0.1 + 0.08 * i) for i, k in enumerate(logit_keys)},
        }

        def _pm(nf: float, w: float = 35.0) -> dict:
            return {
                "metrics": {
                    "0.001": {"wape_raw_pct": 56.0, "gain_ratio_median": 0.5, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.97},
                    "0.01": {"wape_raw_pct": w, "gain_ratio_median": 0.5, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.98},
                }
            }

        patch = {
            "provenance": {"n_anchors": 500},
            "full_model": _pm(1.0, 30.0),
            "single_layer_sufficiency": {f"L{i}": _pm(0.15 + 0.02 * (i == 3)) for i in range(6)},
            "single_layer_necessity": {f"drop_L{i}": _pm(0.85, 42.0) for i in range(6)},
            "cumulative_prefix": {f"0..{i}": _pm((i + 1) / 6.0, 80.0 - 8.0 * i) for i in range(6)},
            "cumulative_suffix": {f"{i}..5": _pm((6 - i) / 6.0, 30.0 + 8.0 * i) for i in range(6)},
            "single_layer_gate_ablation": {f"ablate_gate_L{i}": _pm(0.85, 40.0) for i in range(6)},
            "non_oracle_adaln_steering": {
                "peak_layer_L3": {
                    "best_eta_by_train_1e3": 2.0,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 56.0 - 5.0 * (e == 2.0), "train_wape_1e2_pct": 35.0} for e in [1.0, 2.0]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
                "all_layers": {
                    "best_eta_by_train_1e3": 2.0,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 56.0 - 10.0 * (e == 2.0), "train_wape_1e2_pct": 32.0} for e in [1.0, 2.0]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
            },
        }

        for fig in (
            plot_baseline_reproduction(repro, env_name="Cube"),
            plot_encoder_scale_curvature(enc, env_name="Cube"),
            plot_predictor_depth_localization(pred, env_name="Cube"),
            plot_adaln_patching_circuit(patch, env_name="Cube"),
            plot_stage1_mechanistic_dashboard(repro, enc, pred, patch, env_name="Cube"),
        ):
            plt.close(fig)

    def _assert_bank_and_repro_valid(self, bank_path: Path, repro_path: Path, expected_mode: str) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.action_dim, 5)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))
        self.assertLessEqual(float(np.max(np.abs(bank.base_actions))), 0.99 + 1e-9)

        with np.load(bank_path) as d:
            for k in ("mocap_pos10", "mocap_quat10", "ctrl10", "r_pose_centered", "r_posevel_centered", "r_pix_centered"):
                self.assertIn(k, d.files)
            self.assertEqual(d["qpos10"].shape[1], 21)
            self.assertEqual(d["qvel10"].shape[1], 20)

        for ei in range(bank.G_env_emb.shape[0]):
            self.assertGreater(float(np.trace(bank.G_env_emb[ei], axis1=1, axis2=2).min()), 1e-6)
            self.assertGreater(float(np.trace(bank.G_mod_emb[ei], axis1=1, axis2=2).min()), 1e-12)
            self.assertGreater(float(np.trace(bank.G_env_pix[ei], axis1=1, axis2=2).min()), 1e-12)

        rng_ho = np.random.default_rng(CUBE_HELDOUT_BASE_SEED + int(bank.sample_ids[0]))
        v_raw = rng_ho.standard_normal((bank.n_heldout, bank.action_dim))
        v_exp = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(bank.v_heldout[0], v_exp, atol=1e-12)

        rep = json.loads(repro_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["meta"]["mode"], expected_mode)
        gates = rep["meta"]["replay_gates"]
        self.assertLessEqual(gates["max_ctx_pix_diff"], 1)
        self.assertLessEqual(gates["max_branch_pix_diff"], 1)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)

    def test_cube_smoke_artifacts(self) -> None:
        if not (SMOKE_BANK_PATH.exists() and SMOKE_REPRO_JSON.exists()):
            self.skipTest("Run --smoke scripts first to validate smoke artifacts.")
        self._assert_bank_and_repro_valid(SMOKE_BANK_PATH, SMOKE_REPRO_JSON, "smoke")

    def test_cube_quick_artifacts(self) -> None:
        if not (QUICK_BANK_PATH.exists() and QUICK_REPRO_JSON.exists()):
            self.skipTest("Run --quick scripts first to validate quick artifacts.")
        self._assert_bank_and_repro_valid(QUICK_BANK_PATH, QUICK_REPRO_JSON, "quick")

    def test_cube_bank_and_2610_parity(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists()):
            self.skipTest("Requires local lewm-cube checkpoint and cube_anchors_v1.npz bank.")
        from world_model_lens.backends import LeWMAdapter

        device = "cuda" if torch.cuda.is_available() else "cpu"
        trusted_dir = os.environ.get("ICWM_TRUSTED_LEWM_DIR")

        if not trusted_dir or Path(trusted_dir).resolve() != CKPT_DIR.resolve():
            self.skipTest(
                f"Review {CKPT_DIR / 'config.json'} and set "
                f"ICWM_TRUSTED_LEWM_DIR={CKPT_DIR}"
            )

        adapter = LeWMAdapter.from_checkpoint(
            CKPT_DIR,
            device=device,
            freeze=True,
            trust_config=True,
        )
        bank = load_counterfactual_bank(BANK_PATH)
        self.assertEqual(bank.n_anchors, 500)
        self.assertEqual(bank.action_dim, 5)

        s13 = summarize_jacobian_bank(
            bank.J_env_emb[0], bank.J_mod_emb[0], bank.episode_ids, top_k=2, n_boot=200
        )
        s12 = summarize_jacobian_bank(
            bank.J_env_emb[2], bank.J_mod_emb[2], bank.episode_ids, top_k=2, n_boot=200
        )
        t13 = CUBE_2610_TARGETS["scales"]["0.001"]
        t12 = CUBE_2610_TARGETS["scales"]["0.01"]
        self.assertAlmostEqual(s13["D_G_median"], t13["D_G"], delta=0.06)
        self.assertAlmostEqual(s13["theta1_median_deg"], t13["theta1_deg"], delta=6.0)
        self.assertAlmostEqual(s13["topk_angle_median_deg"], t13["top2_angle_deg"], delta=6.0)
        self.assertAlmostEqual(s13["gain_ratio_median"], t13["gain_ratio_approx"], delta=0.15)
        self.assertAlmostEqual(s12["D_G_median"], t12["D_G"], delta=0.05)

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

    def test_cube_stage2_npz_caches(self) -> None:
        if not (BANK_PATH.exists() and ENC_CACHE_PATH.exists() and PRED_CACHE_PATH.exists()):
            self.skipTest("Requires cube bank + Stage 2 enc/pred .npz caches.")
        bank = load_counterfactual_bank(BANK_PATH)
        n, d_a = bank.n_anchors, bank.action_dim

        with np.load(ENC_CACHE_PATH) as enc:
            self.assertEqual(enc["J_cls"].shape, (14, 3, n, 192, d_a))
            self.assertEqual(enc["G_patch"].shape, (14, 3, n, d_a, d_a))
            self.assertTrue(np.all(np.isfinite(enc["J_cls"])))
            self.assertTrue(np.all(np.isfinite(enc["G_patch"])))

        with np.load(PRED_CACHE_PATH) as pred:
            self.assertEqual(pred["J_raw"].shape, (9, 3, n, 192, d_a))
            self.assertEqual(pred["J_logit"].shape, (7, 3, n, 192, d_a))
            self.assertTrue(np.all(np.isfinite(pred["J_raw"])))
            self.assertTrue(np.all(np.isfinite(pred["J_logit"])))
            tr, te = pred["train_mask"].astype(bool), pred["test_mask"].astype(bool)
            self.assertTrue(np.array_equal(tr ^ te, np.ones(n, dtype=bool)))
            self.assertTrue(set(bank.episode_ids[tr]).isdisjoint(set(bank.episode_ids[te])))
            for i in range(min(10, n)):
                dg = compute_gram_metrics(bank.J_mod_emb[0, i], pred["J_logit"][-1, 0, i], top_k=2)["D_G"]
                self.assertLess(dg, 1e-3)

    def test_cube_repro_report_gates_and_targets(self) -> None:
        if not REPRO_JSON.exists():
            self.skipTest("Requires artifacts/cube_2610_repro_n500.json from reproduce_cube_2610.py.")
        if BANK_PATH.exists():
            self._assert_bank_and_repro_valid(BANK_PATH, REPRO_JSON, "full")
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        gates = rep["meta"]["replay_gates"]
        self.assertLessEqual(gates["max_ctx_pix_diff"], 1)
        self.assertLessEqual(gates["max_branch_pix_diff"], 1)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)

        s13 = rep["scales"]["0.001"]
        t13 = CUBE_2610_TARGETS["scales"]["0.001"]
        self.assertAlmostEqual(s13["wape_model_pct"], t13["wape_model_pct"], delta=6.0)
        self.assertAlmostEqual(s13["wape_oracle_pct"], t13["wape_oracle_pct"], delta=6.0)
        self.assertAlmostEqual(s13["wape_onesided_pct"], t13["wape_onesided_env_pct"], delta=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
