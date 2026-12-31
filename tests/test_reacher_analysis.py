"""Bank/cache integrity, plotting, LeWMAdapter parity, and arXiv:2610.31716 tests for Reacher."""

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

from icwm.action_geometry import (
    REACHER_2610_TARGETS,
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

CKPT_DIR = REPO_ROOT / "lewm-reacher"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "reacher_2610_repro_n458.json"
ENC_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "reacher_enc_layers.npz"
PRED_CACHE_PATH = REPO_ROOT / "artifacts" / "caches" / "reacher_pred_layers.npz"
REACHER_HELDOUT_BASE_SEED = 20261021 + 100000


class TestReacherActionGeometry(unittest.TestCase):
    def test_plots_smoke_render_reacher_and_pdf(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scales = {}
        for k, dg, th, wm in [("0.001", 0.43, 33.9, 32.5), ("0.003", 0.27, 18.5, 20.5), ("0.01", 0.14, 8.5, 10.0)]:
            scales[k] = {
                "D_G_median": dg, "D_G_ci95": [dg - 0.02, dg + 0.02],
                "D_iso_median": 0.60, "D_shuffle_median": 0.50, "D_rot_median": 0.68,
                "theta1_median_deg": th, "theta1_ci95_deg": [th - 2.0, th + 2.0],
                "cos_signed_median": 0.85, "c1_signed_median": 0.88,
                "wape_env_pct": 16.2, "wape_iso_pct": 24.2,
                "wape_model_pct": wm, "wape_oracle_pct": wm - 4.0,
            }
        repro = {"meta": {"n_anchors": 458}, "scales": scales}

        def _enc_row(st: str, dg: float, kap: float = 4.0) -> dict:
            return {
                "stage": st,
                "cross_scale_1e3_to_1e2": {
                    "gram_change_median": dg, "gram_change_ci95": [dg - 0.01, dg + 0.01],
                    "top1_rot_median_deg": dg * 80.0,
                },
                "per_eps": {
                    "0.001": {"kappa_median": kap, "D_G_vs_model_median": 0.4},
                    "0.01": {"kappa_median": kap * 0.9, "D_G_vs_model_median": 0.2},
                },
            }

        enc = {
            "provenance": {"n_anchors": 458},
            "pre_encoder": [_enc_row("phys.pose", 1e-6, 4.1), _enc_row("rgb.pixels", 0.117, 4.2)],
            "patch_tokens": [_enc_row(f"p{i}", 0.13) for i in range(14)],
            "cls_tokens": [_enc_row(f"c{i}", 0.18 + 0.015 * i, 2.5 + 0.1 * i) for i in range(14)],
            "blur_diagnostic": [_enc_row("blur(sigma=0.5)->enc.proj", 0.38), _enc_row("blur(sigma=1)->enc.proj", 0.35)],
        }

        def _pred_row(dg: float, gain: float, kap: float = 3.0) -> dict:
            return {
                "per_eps": {
                    "0.001": {
                        "D_G_median": dg, "D_G_vs_pose_median": dg, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.80, "c1_signed_median": 0.82,
                        "wape_raw_pct": 32.5, "wape_oracle_pct": 26.4,
                    },
                    "0.01": {
                        "D_G_median": dg * 0.5, "D_G_vs_pose_median": dg * 0.4, "kappa_median": kap,
                        "gain_ratio_median": gain, "cos_signed_median": 0.96, "c1_signed_median": 0.98,
                        "wape_raw_pct": 10.0, "wape_oracle_pct": 8.7,
                    },
                }
            }

        raw_keys = ["act.embed"] + [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.norm", "pred.out_proj"]
        logit_keys = [f"pred.blocks.{i}.resid_post" for i in range(6)] + ["pred.out_proj"]
        pred = {
            "provenance": {"n_anchors": 458},
            "raw_hidden": {k: _pred_row(0.36 - 0.03 * i, 0.8, 2.3 + 0.2 * i) for i, k in enumerate(raw_keys)},
            "logit_lens_all": {k: _pred_row(0.2, 0.14 + 0.16 * i) for i, k in enumerate(logit_keys)},
        }

        def _pm(nf: float, w: float = 20.0) -> dict:
            return {
                "metrics": {
                    "0.001": {"wape_raw_pct": 32.5, "gain_ratio_median": 0.8, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.98},
                    "0.01": {"wape_raw_pct": w, "gain_ratio_median": 0.98, "norm_frac_of_full_median": nf, "cos_signed_vs_full_median": 0.99},
                }
            }

        patch = {
            "provenance": {"n_anchors": 458},
            "full_model": _pm(1.0, 10.0),
            "single_layer_sufficiency": {f"L{i}": _pm(0.14 + 0.04 * (i in (3, 4))) for i in range(6)},
            "single_layer_necessity": {f"drop_L{i}": _pm(0.86, 20.0) for i in range(6)},
            "cumulative_prefix": {f"0..{i}": _pm((i + 1) / 6.0, 75.0 - 11.0 * i) for i in range(6)},
            "cumulative_suffix": {f"{i}..5": _pm((6 - i) / 6.0, 10.0 + 11.0 * i) for i in range(6)},
            "single_layer_gate_ablation": {f"ablate_gate_L{i}": _pm(0.86, 18.0) for i in range(6)},
            "non_oracle_adaln_steering": {
                "peak_layer_L4": {
                    "best_eta_by_train_1e3": 1.2,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 33.3 - (e == 1.2), "train_wape_1e2_pct": 10.0} for e in [1.0, 1.2]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
                "all_layers": {
                    "best_eta_by_train_1e3": 1.2,
                    "sweep_train": [{"eta": e, "train_wape_1e3_pct": 33.3 - 1.5 * (e == 1.2), "train_wape_1e2_pct": 10.0} for e in [1.0, 1.2]],
                    "test_baseline_eta_1.0": _pm(1.0)["metrics"],
                    "test_at_best_eta_1e3": _pm(1.0)["metrics"],
                },
            },
        }

        reacher_ref = {
            "0.001": {"D_G": 0.465, "theta1_deg": 36.03, "wape_model_pct": 33.2},
            "0.003": {"D_G": 0.308, "theta1_deg": 20.70, "wape_model_pct": 20.6},
            "0.01": {"D_G": 0.141, "theta1_deg": 8.89, "wape_model_pct": 10.3},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            figs = [
                ("01.png", plot_baseline_reproduction(repro, reference_targets=reacher_ref, env_name="Reacher", output_path=tmp / "01.png", save_pdf=True)),
                ("02.png", plot_encoder_scale_curvature(enc, env_name="Reacher", output_path=tmp / "02.png", save_pdf=True)),
                ("03.png", plot_predictor_depth_localization(pred, env_name="Reacher", output_path=tmp / "03.png", save_pdf=True)),
                ("04.png", plot_adaln_patching_circuit(patch, env_name="Reacher", output_path=tmp / "04.png", save_pdf=True)),
                ("00.png", plot_stage1_mechanistic_dashboard(repro, enc, pred, patch, env_name="Reacher", output_path=tmp / "00.png", save_pdf=True)),
            ]
            for name, fig in figs:
                plt.close(fig)
                png = tmp / name
                pdf = png.with_suffix(".pdf")
                self.assertTrue(png.exists() and png.stat().st_size > 1000, f"Empty PNG: {png}")
                self.assertTrue(pdf.exists() and pdf.stat().st_size > 1000, f"Empty PDF: {pdf}")

    def _assert_bank_valid(self, bank_path: Path) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.n_anchors, 458)
        self.assertEqual(bank.action_dim, 2)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))
        self.assertLessEqual(float(np.max(np.abs(bank.base_actions))), 0.99 + 1e-9)

        for ei in range(bank.G_env_emb.shape[0]):
            self.assertGreater(float(np.trace(bank.G_env_emb[ei], axis1=1, axis2=2).min()), 1e-6)
            self.assertGreater(float(np.trace(bank.G_mod_emb[ei], axis1=1, axis2=2).min()), 1e-12)
            self.assertGreater(float(np.trace(bank.G_env_pix[ei], axis1=1, axis2=2).min()), 1e-12)

        base_seq = bank.normalized_base_sequence(0)
        p_seqs, h_v = bank.perturbed_sequences_for_scale(0, float(bank.eps_grid[0]))
        self.assertEqual(base_seq.shape, (3, 5 * bank.action_dim))
        self.assertEqual(p_seqs.shape, (2 * bank.action_dim, 3, 5 * bank.action_dim))
        self.assertGreater(float(h_v.min()), 0.0)
        for d in range(bank.action_dim):
            np.testing.assert_allclose(0.5 * (p_seqs[2 * d] + p_seqs[2 * d + 1]), base_seq, atol=1e-6)

        rng_ho = np.random.default_rng(REACHER_HELDOUT_BASE_SEED + int(bank.sample_ids[0]))
        v_raw = rng_ho.standard_normal((bank.n_heldout, bank.action_dim))
        v_exp = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(bank.v_heldout[0], v_exp, atol=1e-12)

    def test_reacher_bank_and_lewm_parity(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists()):
            self.skipTest("Requires local lewm-reacher checkpoint and reacher_anchors_v1.npz bank.")
        from world_model_lens.backends import LeWMAdapter

        self._assert_bank_valid(BANK_PATH)
        bank = load_counterfactual_bank(BANK_PATH)

        s13 = summarize_jacobian_bank(bank.J_env_emb[0], bank.J_mod_emb[0], bank.episode_ids, n_boot=200)
        s12 = summarize_jacobian_bank(bank.J_env_emb[2], bank.J_mod_emb[2], bank.episode_ids, n_boot=200)
        self.assertTrue(0.40 <= s13["D_G_median"] <= 0.47)
        self.assertTrue(0.12 <= s12["D_G_median"] <= 0.16)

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
            self.assertLess(compute_gram_metrics(bank.J_mod_emb[0, idx], J_rec)["D_G"], 1e-4)

    def test_reacher_stage1_npz_caches(self) -> None:
        if not (BANK_PATH.exists() and ENC_CACHE_PATH.exists() and PRED_CACHE_PATH.exists()):
            self.skipTest("Requires reacher bank + Stage 1 enc/pred .npz caches.")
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
                dg = compute_gram_metrics(bank.J_mod_emb[0, i], pred["J_logit"][-1, 0, i])["D_G"]
                self.assertLess(dg, 1e-4)

    def test_reacher_repro_report_gates_and_targets(self) -> None:
        if not REPRO_JSON.exists():
            self.skipTest("Requires artifacts/reacher_2610_repro_n458.json from reproduce_reacher_2610.py.")
        if BANK_PATH.exists():
            self._assert_bank_valid(BANK_PATH)
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        gates = rep["meta"]["replay_gates"]
        self.assertEqual(gates["max_ctx_pix_diff"], 0)
        self.assertEqual(gates["max_branch_pix_diff"], 0)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)

        s13 = rep["scales"]["0.001"]
        t13 = REACHER_2610_TARGETS["scales"]["0.001"]
        self.assertAlmostEqual(s13["D_G_median"], t13["D_G"], delta=0.05)
        self.assertAlmostEqual(s13["theta1_median_deg"], t13["theta1_deg"], delta=4.0)
        self.assertAlmostEqual(s13["wape_model_pct"], t13["wape_model_pct"], delta=3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
