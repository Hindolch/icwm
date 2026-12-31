"""Unit, physical-metric, bank/cache integrity, plotting, and invariant tests for Two-Rooms."""

from __future__ import annotations

import os
import json
import sys
import tempfile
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
from render_stage2_tworooms_plots import plot_tworooms_freespace_vs_collision
from reproduce_tworooms import (
    EPS_GRID,
    HELDOUT_BASE_SEED,
    TWOROOMS_TRANS_SCALE_PX,
    tworooms_pose_diff_vec,
    tworooms_pose_vel_diff_vec,
)

CKPT_DIR = REPO_ROOT / "lewm-tworooms"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "tworooms_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "tworooms_repro_n500.json"
ENC_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "tworooms_enc_layers.npz"
PRED_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "tworooms_pred_layers.npz"

SMOKE_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "smoke_tworooms_anchors_v1.npz"
SMOKE_REPRO_JSON = REPO_ROOT / "artifacts" / "smoke_tworooms_repro.json"
QUICK_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "quick_tworooms_anchors_v1.npz"
QUICK_REPRO_JSON = REPO_ROOT / "artifacts" / "quick_tworooms_repro.json"


class TestTwoRoomsActionGeometry(unittest.TestCase):
    def test_2d_pose_and_kinematic_disp_scaling(self) -> None:
        ref = np.array([100.0, 100.0])
        pert = np.array([100.0 + TWOROOMS_TRANS_SCALE_PX, 100.0])
        d = tworooms_pose_diff_vec(ref, pert)
        self.assertEqual(d.shape, (2,))
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0 / np.sqrt(2.0), places=12)

        pv = tworooms_pose_vel_diff_vec(ref, np.zeros(2), ref, np.array([0.0, TWOROOMS_TRANS_SCALE_PX]))
        self.assertEqual(pv.shape, (4,))
        self.assertAlmostEqual(float(np.linalg.norm(pv)), 0.5, places=12)

    def test_2d_sign_flip_and_no_topk(self) -> None:
        rng = np.random.default_rng(19)
        J_env = rng.standard_normal((192, 2))
        m = compute_gram_metrics(J_env, -J_env, top_k=2)
        self.assertAlmostEqual(m["D_G"], 0.0, places=12)
        self.assertAlmostEqual(m["theta1_deg"], 0.0, places=5)
        self.assertIsNone(m["topk_max_angle_deg"])
        self.assertAlmostEqual(m["cos_signed"], -1.0, places=12)

    def test_plots_smoke_render_tworooms_and_fig21(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def _make_scales() -> dict:
            out = {}
            for k, dg, th, wm in [("0.001", 0.205, 11.5, 27.7), ("0.003", 0.11, 5.5, 14.0), ("0.01", 0.056, 2.3, 6.32)]:
                out[k] = {
                    "D_G_median": dg, "D_G_ci95": [dg - 0.01, dg + 0.01],
                    "D_iso_median": 0.40, "D_shuffle_median": 0.35, "D_rot_median": 0.50,
                    "theta1_median_deg": th, "theta1_ci95_deg": [th - 1.0, th + 1.0],
                    "gain_ratio_median": 0.768 if k == "0.001" else 1.009,
                    "cos_signed_median": 0.767 if k == "0.001" else 0.971,
                    "c1_signed_median": 0.839 if k == "0.001" else 0.977,
                    "wape_env_pct": 17.4, "wape_iso_pct": 20.7,
                    "wape_model_pct": wm, "wape_oracle_pct": 18.1,
                }
            return out

        t6 = {
            "Physical pose": {"gram_change_median": 0.0001},
            "Pose + velocity": {"gram_change_median": 0.0001},
            "Pixels": {"gram_change_median": 0.0169},
            "Embedding (env)": {"gram_change_median": 0.1793},
            "Embedding (model)": {"gram_change_median": 0.0003},
        }
        repro = {
            "meta": {"n_anchors": 500},
            "scales": _make_scales(),
            "regimes": {
                "free_space": {"n_anchors": 253, "skipped": False, "scales": _make_scales(), "table6_output_spaces": t6},
                "contact": {"n_anchors": 247, "skipped": False, "scales": _make_scales(), "table6_output_spaces": t6},
            },
        }

        def _enc_row(st: str, dg: float, kap: float = 3.2) -> dict:
            return {
                "stage": st,
                "cross_scale_1e3_to_1e2": {
                    "gram_change_median": dg, "gram_change_ci95": [dg - 0.01, dg + 0.01],
                    "top1_rot_median_deg": dg * 60.0,
                },
                "per_eps": {
                    "0.001": {"kappa_median": kap, "D_G_vs_model_median": 0.2},
                    "0.01": {"kappa_median": kap * 0.9, "D_G_vs_model_median": 0.06},
                },
            }

        enc = {
            "provenance": {"n_anchors": 500},
            "pre_encoder": [_enc_row("phys.pose", 0.0001), _enc_row("rgb.pixels", 0.0169)],
            "patch_tokens": [_enc_row(f"p{i}", 0.02 + 0.01 * i) for i in range(14)],
            "cls_tokens": [_enc_row(f"c{i}", 0.04 + 0.01 * i) for i in range(14)],
            "blur_diagnostic": [_enc_row("blur(sigma=0.5)->enc.proj", 0.15), _enc_row("blur(sigma=1)->enc.proj", 0.127)],
        }

        def _pred_row(dg: float, gain: float, kap: float = 3.5) -> dict:
            return {
                "per_eps": {
                    "0.001": {
                        "D_G_median": dg, "D_G_vs_pose_median": dg, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.77, "c1_signed_median": 0.84,
                        "wape_raw_pct": 27.7, "wape_oracle_pct": 18.1,
                    },
                    "0.01": {
                        "D_G_median": dg * 0.3, "D_G_vs_pose_median": dg * 0.3, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.97, "c1_signed_median": 0.98,
                        "wape_raw_pct": 6.3, "wape_oracle_pct": 4.8,
                    },
                }
            }

        raw_keys = ["act.embed"] + [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.norm", "pred.out_proj"]
        logit_keys = [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.out_proj"]
        pred = {
            "provenance": {"n_anchors": 500},
            "raw_hidden": {k: _pred_row(0.2 - 0.02 * i, 0.8, 2.0 + 0.2 * i) for i, k in enumerate(raw_keys)},
            "logit_lens_all": {k: _pred_row(0.15, 0.15 + 0.16 * i) for i, k in enumerate(logit_keys)},
        }

        def _pm(nf: float, w: float = 12.0) -> dict:
            return {
                "metrics": {
                    "0.001": {"wape_raw_pct": 27.7, "gain_ratio_median": 0.77, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.98},
                    "0.01": {"wape_raw_pct": w, "gain_ratio_median": 1.01, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.99},
                }
            }

        suff = {f"L{i}": _pm(0.15 + 0.05 * (i in (3, 4))) for i in range(6)}
        patch = {
            "provenance": {"n_anchors": 500},
            "full_model": _pm(1.0, 6.32),
            "single_layer_sufficiency": suff,
            "single_layer_necessity": {f"drop_L{i}": _pm(0.84, 15.0) for i in range(6)},
            "cumulative_prefix": {f"0..{i}": _pm((i + 1) / 6.0, 60.0 - 9.0 * i) for i in range(6)},
            "cumulative_suffix": {f"{i}..5": _pm((6 - i) / 6.0, 6.3 + 9.0 * i) for i in range(6)},
            "single_layer_gate_ablation": {f"ablate_gate_L{i}": _pm(0.84, 14.0) for i in range(6)},
            "non_oracle_adaln_steering": {
                "peak_layer_L3": {
                    "best_eta_by_train_1e3": 1.4,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 27.7 - 3.0 * (e == 1.4), "train_wape_1e2_pct": 6.3} for e in [1.0, 1.4]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
                "all_layers": {
                    "best_eta_by_train_1e3": 1.2,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 27.7 - 4.0 * (e == 1.2), "train_wape_1e2_pct": 6.3} for e in [1.0, 1.2]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
            },
            "regimes": {
                "free_space": {"skipped": False, "single_layer_sufficiency": suff},
                "contact": {"skipped": False, "single_layer_sufficiency": suff},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fig21 = plot_tworooms_freespace_vs_collision(
                repro, patch, output_path=tmp / "21.png", save_pdf=True
            )
            self.assertIsNotNone(fig21)
            self.assertTrue((tmp / "21.png").exists() and (tmp / "21.png").stat().st_size > 1000)
            self.assertTrue((tmp / "21.pdf").exists() and (tmp / "21.pdf").stat().st_size > 1000)
            plt.close(fig21)

        for fig in (
            plot_baseline_reproduction(repro, reference_targets=None, env_name="Two-Rooms"),
            plot_encoder_scale_curvature(enc, env_name="Two-Rooms"),
            plot_predictor_depth_localization(pred, env_name="Two-Rooms"),
            plot_adaln_patching_circuit(patch, env_name="Two-Rooms"),
            plot_stage1_mechanistic_dashboard(repro, enc, pred, patch, env_name="Two-Rooms"),
        ):
            plt.close(fig)

    def _assert_bank_and_repro_valid(self, bank_path: Path, repro_path: Path, expected_mode: str) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.action_dim, 2)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))
        np.testing.assert_allclose(bank.eps_grid, np.array(EPS_GRID), atol=1e-12)
        self.assertLessEqual(float(np.max(np.abs(bank.base_actions))), 0.99 + 1e-9)

        rng_ho = np.random.default_rng(HELDOUT_BASE_SEED + int(bank.sample_ids[0]))
        v_raw = rng_ho.standard_normal((bank.n_heldout, bank.action_dim))
        v_exp = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(bank.v_heldout[0], v_exp, atol=1e-12)

        with np.load(bank_path) as d:
            for k in (
                "init_state", "is_contact_base", "n_collisions_base",
                "is_doorway_zone", "crossed_door", "is_contact_branch_flip",
            ):
                self.assertIn(k, d.files)

            for ei in range(bank.G_env_emb.shape[0]):
                min_tr_emb = float(np.trace(bank.G_env_emb[ei], axis1=1, axis2=2).min())
                min_tr_mod = float(np.trace(bank.G_mod_emb[ei], axis1=1, axis2=2).min())
                min_tr_pix = float(np.trace(bank.G_env_pix[ei], axis1=1, axis2=2).min())
                self.assertGreater(min_tr_emb, 1e-6, f"Tiny emb Gram trace at scale {ei}: {min_tr_emb}")
                self.assertGreater(min_tr_mod, 1e-12, f"Tiny mod Gram trace at scale {ei}: {min_tr_mod}")
                self.assertGreater(min_tr_pix, 1e-6, f"Tiny pix Gram trace at scale {ei}: {min_tr_pix}")

            c = d["is_contact_base"].astype(bool)
            if expected_mode in ("quick", "full"):
                self.assertGreater(int(c.sum()), 0, "Expected non-empty wall-contact regime")
                self.assertGreater(int((~c).sum()), 0, "Expected non-empty free-space regime")
            if expected_mode == "full":
                self.assertGreater(int(d["is_doorway_zone"].sum()), 0)
                self.assertGreater(int(d["crossed_door"].sum()), 0)

        rep = json.loads(repro_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["meta"]["mode"], expected_mode)
        gates = rep["meta"]["replay_gates"]
        self.assertEqual(gates["max_ctx_pix_diff"], 0)
        self.assertEqual(gates["max_branch_pix_diff"], 0)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)
        if expected_mode in ("quick", "full"):
            self.assertFalse(rep["regimes"]["free_space"]["skipped"])
            self.assertFalse(rep["regimes"]["contact"]["skipped"])

    def test_tworooms_smoke_artifacts(self) -> None:
        if not (SMOKE_BANK_PATH.exists() and SMOKE_REPRO_JSON.exists()):
            self.skipTest("Run --smoke scripts first.")
        self._assert_bank_and_repro_valid(SMOKE_BANK_PATH, SMOKE_REPRO_JSON, "smoke")

    def test_tworooms_quick_artifacts(self) -> None:
        if not (QUICK_BANK_PATH.exists() and QUICK_REPRO_JSON.exists()):
            self.skipTest("Run --quick scripts first.")
        self._assert_bank_and_repro_valid(QUICK_BANK_PATH, QUICK_REPRO_JSON, "quick")

    def test_tworooms_stage2_npz_caches(self) -> None:
        if not (BANK_PATH.exists() and ENC_CACHE_PATH.exists() and PRED_CACHE_PATH.exists()):
            self.skipTest("Requires tworooms bank + Stage 2 enc/pred .npz caches.")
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

    def test_tworooms_bank_and_invariants(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists() and REPRO_JSON.exists()):
            self.skipTest("Requires lewm-tworooms, tworooms_anchors_v1.npz, and tworooms_repro_n500.json.")
        from world_model_lens.backends import LeWMAdapter

        self._assert_bank_and_repro_valid(BANK_PATH, REPRO_JSON, "full")
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        if rep["repeatability"]["enabled"]:
            for sc, icc in rep["repeatability"]["repeat_icc_by_scale"].items():
                self.assertGreater(icc, 0.99, f"Low repeat_ICC at eps={sc}: {icc}")

        s13 = rep["scales"]["0.001"]
        self.assertLess(s13["paired_model_minus_shuffle"][2], 0.0)
        self.assertLessEqual(s13["wape_env_pct"], s13["wape_model_pct"])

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
