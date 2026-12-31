"""Unit, physical-metric, bank/cache integrity, plotting, and invariant tests for Push-T."""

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
from render_stage2_pusht_plots import (
    _alias_scale_keys,
    _relabel_eps_text,
    plot_pusht_freespace_vs_contact,
)
from reproduce_pusht import (
    EPS_GRID,
    HELDOUT_BASE_SEED,
    PUSHT_DOF_SCALES,
    PUSHT_HORIZON_SEC,
    pusht_pose_diff_vec,
    pusht_pose_vel_diff_vec,
    wrap_angle_rad,
)

CKPT_DIR = REPO_ROOT / "lewm-pusht"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "pusht_repro_n500.json"
ENC_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "pusht_enc_layers.npz"
PRED_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "pusht_pred_layers.npz"

SMOKE_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz"
SMOKE_REPRO_JSON = REPO_ROOT / "artifacts" / "smoke_pusht_repro.json"
QUICK_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz"
QUICK_REPRO_JSON = REPO_ROOT / "artifacts" / "quick_pusht_repro.json"


class TestPushTActionGeometry(unittest.TestCase):
    def test_wrap_angle_rad_and_5d_pose_scaling(self) -> None:
        self.assertAlmostEqual(float(wrap_angle_rad(0.01 - (2.0 * np.pi - 0.01))), 0.02, places=12)
        self.assertAlmostEqual(float(wrap_angle_rad((2.0 * np.pi - 0.01) - 0.01)), -0.02, places=12)

        ref = np.array([256.0, 256.0, 256.0, 256.0, 2.0 * np.pi - 0.05])
        pert_rot = ref.copy()
        pert_rot[4] = 0.05
        d_rot = pusht_pose_diff_vec(ref, pert_rot)
        self.assertEqual(d_rot.shape, (5,))
        self.assertAlmostEqual(float(d_rot[4]), 0.10 / np.sqrt(5.0), places=12)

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

    def test_plots_smoke_render_pusht_and_relabeling_fig15(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def _make_scales() -> dict:
            out = {}
            for k, dg, th, wm in [("0.003", 0.427, 35.0, 50.3), ("0.01", 0.28, 22.0, 30.0), ("0.03", 0.197, 17.6, 18.0)]:
                out[k] = {
                    "D_G_median": dg, "D_G_ci95": [dg - 0.02, dg + 0.02],
                    "D_iso_median": 0.55, "D_shuffle_median": 0.52, "D_rot_median": 0.65,
                    "theta1_median_deg": th, "theta1_ci95_deg": [th - 2.0, th + 2.0],
                    "gain_ratio_median": 0.524 if k == "0.003" else 0.881,
                    "cos_signed_median": 0.571 if k == "0.003" else 0.913,
                    "c1_signed_median": 0.683 if k == "0.003" else 0.940,
                    "wape_env_pct": 20.0, "wape_iso_pct": 25.3,
                    "wape_model_pct": wm, "wape_oracle_pct": 25.2,
                }
            return out

        t6 = {
            "Physical pose": {"gram_change_median": 0.0003},
            "Pose + velocity": {"gram_change_median": 0.0005},
            "Pixels": {"gram_change_median": 0.1653},
            "Embedding (env)": {"gram_change_median": 0.4042},
            "Embedding (model)": {"gram_change_median": 0.0035},
        }
        repro = {
            "meta": {"n_anchors": 500, "eps_grid": [0.003, 0.01, 0.03]},
            "scales": _make_scales(),
            "regimes": {
                "free_space": {"n_anchors": 241, "skipped": False, "scales": _make_scales(), "table6_output_spaces": t6},
                "contact": {"n_anchors": 259, "skipped": False, "scales": _make_scales(), "table6_output_spaces": t6},
            },
        }

        def _enc_row(st: str, dg: float, kap: float = 4.0) -> dict:
            return {
                "stage": st,
                "cross_scale_1e3_to_1e2": {
                    "gram_change_median": dg, "gram_change_ci95": [dg - 0.01, dg + 0.01],
                    "top1_rot_median_deg": dg * 70.0,
                },
                "per_eps": {
                    "0.003": {"kappa_median": kap, "D_G_vs_model_median": 0.4},
                    "0.03": {"kappa_median": kap * 0.9, "D_G_vs_model_median": 0.2},
                },
            }

        enc = {
            "provenance": {"n_anchors": 500},
            "pre_encoder": [_enc_row("phys.pose", 0.0003), _enc_row("rgb.pixels", 0.165)],
            "patch_tokens": [_enc_row(f"p{i}", 0.18) for i in range(14)],
            "cls_tokens": [_enc_row(f"c{i}", 0.20 + 0.015 * i) for i in range(14)],
            "blur_diagnostic": [_enc_row("blur(sigma=0.5)->enc.proj", 0.35), _enc_row("blur(sigma=1)->enc.proj", 0.289)],
        }

        def _pred_row(dg: float, gain: float, kap: float = 2.0) -> dict:
            return {
                "per_eps": {
                    "0.003": {
                        "D_G_median": dg, "D_G_vs_pose_median": dg, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.57, "c1_signed_median": 0.68,
                        "wape_raw_pct": 50.3, "wape_oracle_pct": 25.2,
                    },
                    "0.03": {
                        "D_G_median": dg * 0.5, "D_G_vs_pose_median": dg * 0.4, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.91, "c1_signed_median": 0.94,
                        "wape_raw_pct": 18.0, "wape_oracle_pct": 12.5,
                    },
                }
            }

        raw_keys = ["act.embed"] + [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.norm", "pred.out_proj"]
        logit_keys = [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.out_proj"]
        pred = {
            "provenance": {"n_anchors": 500},
            "raw_hidden": {k: _pred_row(0.4 - 0.03 * i, 0.8, 2.0 + 0.1 * i) for i, k in enumerate(raw_keys)},
            "logit_lens_all": {k: _pred_row(0.3, 0.15 + 0.14 * i) for i, k in enumerate(logit_keys)},
        }

        def _pm(nf: float, w: float = 20.0) -> dict:
            return {
                "metrics": {
                    "0.003": {"wape_raw_pct": 50.3, "gain_ratio_median": 0.52, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.97},
                    "0.03": {"wape_raw_pct": w, "gain_ratio_median": 0.88, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.98},
                }
            }

        suff = {f"L{i}": _pm(0.15 + 0.03 * (i >= 4)) for i in range(6)}
        patch = {
            "provenance": {"n_anchors": 500},
            "full_model": _pm(1.0, 18.0),
            "single_layer_sufficiency": suff,
            "single_layer_necessity": {f"drop_L{i}": _pm(0.84, 24.0) for i in range(6)},
            "cumulative_prefix": {f"0..{i}": _pm((i + 1) / 6.0, 70.0 - 9.0 * i) for i in range(6)},
            "cumulative_suffix": {f"{i}..5": _pm((6 - i) / 6.0, 18.0 + 9.0 * i) for i in range(6)},
            "single_layer_gate_ablation": {f"ablate_gate_L{i}": _pm(0.84, 22.0) for i in range(6)},
            "non_oracle_adaln_steering": {
                "peak_layer_L5": {
                    "best_eta_by_train_1e3": 3.5,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 50.0 - 8.0 * (e == 3.5), "train_wape_1e2_pct": 18.0} for e in [1.0, 3.5]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
                "all_layers": {
                    "best_eta_by_train_1e3": 1.8,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 50.0 - 11.0 * (e == 1.8), "train_wape_1e2_pct": 18.0} for e in [1.0, 1.8]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
            },
            "regimes": {
                "free_space": {"skipped": False, "single_layer_sufficiency": suff},
                "contact": {"skipped": False, "single_layer_sufficiency": suff},
            },
        }

        alias = {"0.003": "0.001", "0.01": "0.003", "0.03": "0.01"}
        repro_a = _alias_scale_keys(repro, alias)
        enc_a = _alias_scale_keys(enc, alias)
        pred_a = _alias_scale_keys(pred, alias)
        patch_a = _alias_scale_keys(patch, alias)

        fig12 = plot_encoder_scale_curvature(enc_a, env_name="Push-T")
        _relabel_eps_text(fig12, "0.003", "0.03")
        all_txt = " ".join(
            [fig12._suptitle.get_text()]
            + [ax.get_title() + " " + ax.get_ylabel() for ax in fig12.axes]
        )
        self.assertNotIn("1e-3", all_txt)
        self.assertNotIn("1e-2", all_txt)
        self.assertNotIn("\t", all_txt)  # catch unescaped \times -> tab bug

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fig15 = plot_pusht_freespace_vs_contact(
                repro, patch, output_path=tmp / "15.png", save_pdf=True
            )
            self.assertIsNotNone(fig15)
            self.assertTrue((tmp / "15.png").exists() and (tmp / "15.png").stat().st_size > 1000)
            self.assertTrue((tmp / "15.pdf").exists() and (tmp / "15.pdf").stat().st_size > 1000)
            plt.close(fig15)

        for fig in (
            plot_baseline_reproduction(repro, reference_targets=None, env_name="Push-T"),
            fig12,
            plot_predictor_depth_localization(pred_a, env_name="Push-T"),
            plot_adaln_patching_circuit(patch_a, env_name="Push-T"),
            plot_stage1_mechanistic_dashboard(repro_a, enc_a, pred_a, patch_a, env_name="Push-T"),
        ):
            plt.close(fig)

    def _assert_bank_and_repro_valid(self, bank_path: Path, repro_path: Path, expected_mode: str) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.action_dim, 2)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))
        np.testing.assert_allclose(bank.eps_grid, np.array(EPS_GRID), atol=1e-12)
        self.assertLessEqual(float(np.max(np.abs(bank.base_actions))), 1.0 - float(bank.eps_grid.max()) + 1e-9)

        for ei in range(bank.G_env_emb.shape[0]):
            self.assertGreater(float(np.trace(bank.G_env_emb[ei], axis1=1, axis2=2).min()), 1e-6)
            self.assertGreater(float(np.trace(bank.G_mod_emb[ei], axis1=1, axis2=2).min()), 1e-12)
            self.assertGreater(float(np.trace(bank.G_env_pix[ei], axis1=1, axis2=2).min()), 1e-12)

        rng_ho = np.random.default_rng(HELDOUT_BASE_SEED + int(bank.sample_ids[0]))
        v_raw = rng_ho.standard_normal((bank.n_heldout, bank.action_dim))
        v_exp = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(bank.v_heldout[0], v_exp, atol=1e-12)

        with np.load(bank_path) as d:
            for k in (
                "init_state", "is_contact_base", "n_contacts_base",
                "block_disp_pos", "block_disp_ang", "is_contact_branch_flip",
            ):
                self.assertIn(k, d.files)

            c = d["is_contact_base"].astype(bool)
            moved = (d["block_disp_pos"] > 0.5) | (d["block_disp_ang"] > 0.005)
            wall_only = int((c & (~moved)).sum())
            if expected_mode in ("quick", "full"):
                self.assertGreater(int(c.sum()), 0, "Expected non-empty contact regime")
                self.assertGreater(int((~c).sum()), 0, "Expected non-empty free_space regime")
                self.assertLessEqual(wall_only / max(int(c.sum()), 1), 0.15)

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

    def test_pusht_smoke_artifacts(self) -> None:
        if not (SMOKE_BANK_PATH.exists() and SMOKE_REPRO_JSON.exists()):
            self.skipTest("Run --smoke scripts first.")
        self._assert_bank_and_repro_valid(SMOKE_BANK_PATH, SMOKE_REPRO_JSON, "smoke")

    def test_pusht_quick_artifacts(self) -> None:
        if not (QUICK_BANK_PATH.exists() and QUICK_REPRO_JSON.exists()):
            self.skipTest("Run --quick scripts first.")
        self._assert_bank_and_repro_valid(QUICK_BANK_PATH, QUICK_REPRO_JSON, "quick")

    def test_pusht_stage2_npz_caches(self) -> None:
        if not (BANK_PATH.exists() and ENC_CACHE_PATH.exists() and PRED_CACHE_PATH.exists()):
            self.skipTest("Requires pusht bank + Stage 2 enc/pred .npz caches.")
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

    def test_pusht_bank_and_invariants(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists() and REPRO_JSON.exists()):
            self.skipTest("Requires lewm-pusht, pusht_anchors_v1.npz, and pusht_repro_n500.json.")
        from world_model_lens.backends import LeWMAdapter

        self._assert_bank_and_repro_valid(BANK_PATH, REPRO_JSON, "full")
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        if rep["repeatability"]["enabled"]:
            for sc, icc in rep["repeatability"]["repeat_icc_by_scale"].items():
                self.assertGreater(icc, 0.99, f"Low repeat_ICC at eps={sc}: {icc}")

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
