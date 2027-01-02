"""Stage 4: AdaLN Modulation Anatomy, Depth Redundancy & DP-Aware Bounded Pruning Diagnostic.

Opens the core of frozen LeWM's 6-layer AdaLN-Zero predictor on DMC Reacher (N=458 anchors
+ 20 lossless open-loop trajectories, zero retraining):

  1. Per-layer AdaLN modulation anatomy (L0..L5):
     - Tail quantiles (p50, p95, p99, max) of ||c||_2 and the 6 modulation channels
       (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp).
     - Channel-wise finite-difference action sensitivity ||d(channel)/da||_F showing
       which exact AdaLN channels carry the action signal inside each block.
  2. True physical block-skipping (pruning 33% -> 4L, 50% -> 3L, 67% -> 2L) combined with:
     - Raw pruning (no compensation)
     - Unbounded action-scale (lambda) or gate-scale (eta) gain reallocation
     - DP-aware bounded AdaLN-Zero (Huang et al., arXiv:2602.22610 Eqs. 5-7):
       c_hat = Proj_{c_max}(c),  m_bounded = M * tanh(m_raw / M)
       calibrated from baseline quantiles (q99 / q95) + gain reallocation!
  3. Extreme-action stress test (2x saturated CEM action candidates) measuring whether
     DP-aware smooth tanh bounding prevents heavy-tailed modulation/embedding spikes
     when reallocating gain onto fewer surviving layers.

Outputs:
  - artifacts/interventions/reacher_stage4_redundancy_diag.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torchvision import tv_tensors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

from eval_reacher_cem import build_img_transform, ensure_eval_dataset
from icwm.action_geometry import compute_gram_metrics, compute_wape, load_counterfactual_bank
from icwm.interventions import compute_null_action_cond, count_active_hooks
from icwm.wml_support import add_checkpoint_trust_argument, worldmodellens_git_sha
from world_model_lens.backends import LeWMAdapter

A_MIN, A_MAX = -1.0, 1.0
CHANNEL_NAMES = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")


def _bound_tanh(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """DP-aware AdaLN-Zero smooth bounding operator B_M^tanh(x) = M * tanh(x / M)."""
    m_safe = torch.clamp(m, min=1e-6)
    return m_safe * torch.tanh(x / m_safe)


def _bound_soft_clamp_band(x: torch.Tensor, m: torch.Tensor, band_frac: float = 0.15) -> torch.Tensor:
    """DP-aware AdaLN-Zero soft_clamp_band (§4.4.2): exact identity for |x| <= M*(1-band_frac),
    C1-smooth tanh saturation onto [-M, M] in the tail band |x| > M*(1-band_frac).
    Eliminates bulk shrinkage on frozen pretrained weights while strictly bounding extreme tails."""
    m_safe = torch.clamp(m, min=1e-6)
    core = m_safe * (1.0 - band_frac)
    delta = torch.clamp(m_safe * band_frac, min=1e-6)
    ax = x.abs()
    excess = torch.clamp(ax - core, min=0.0)
    capped = core + delta * torch.tanh(excess / delta)
    return torch.where(ax > core, x.sign() * capped, x)


@contextmanager
def pruned_dp_adaln_context(
    adapter: LeWMAdapter,
    keep_layers: Sequence[int],
    c_null: torch.Tensor,
    action_lam: float = 1.0,
    gate_eta: float = 1.0,
    dp_bounds: Mapping[int, dict[str, torch.Tensor]] | None = None,
    c_max: float | None = None,
    bound_mode: str = "tanh",
):
    """Install true physical block-skipping on dropped layers + optional gain reallocation
    and DP-aware bounding (`tanh` or `soft_clamp_band`) on surviving layers.

    - Dropped layers (`l not in keep_layers`) are bypassed via replacing forward with
      an identity pass (zero attention/MLP/AdaLN compute — real wall-clock speedup!).
    - Surviving layers (`l in keep_layers`) apply:
        1. Optional L2 norm projection on `c`: `Proj_{||c||_2 <= c_max}(c)`
        2. Action-path scaling: `c <- (1 - lam) * c_null + lam * c`
        3. Optional DP-aware bounding per 6 modulation channels (`tanh` or `soft_clamp_band`)
        4. Gate scaling: `gate_msa, gate_mlp *= gate_eta`
    """
    keep_set = {int(l) for l in keep_layers}
    pred_blocks = adapter.model.predictor.transformer.layers
    n_layers = len(pred_blocks)
    bound_fn = _bound_soft_clamp_band if bound_mode == "soft_clamp_band" else _bound_tanh

    # Save original forwards for true physical skip on dropped blocks (real speedup!)
    saved_forwards: dict[int, Any] = {}
    handles: list[Any] = []

    def _skip_forward(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return x

    def _make_pre_hook(lam: float, cmax: float | None):
        def _pre(_mod, inp):
            c_in = inp[0]
            t_len = c_in.shape[1]
            ref = c_null[:, :t_len].to(device=c_in.device, dtype=c_in.dtype)
            if ref.shape[1] < t_len:
                ref = torch.cat([ref, ref[:, -1:].expand(-1, t_len - ref.shape[1], -1)], dim=1)
            ref = ref.expand(c_in.shape[0], -1, -1)

            c_mod = c_in if lam == 1.0 else ((1.0 - lam) * ref + lam * c_in)
            if cmax is not None:
                norm = torch.linalg.norm(c_mod, dim=-1, keepdim=True).clamp(min=1e-8)
                scale = torch.clamp(cmax / norm, max=1.0)
                c_mod = c_mod * scale
            return (c_mod,)

        return _pre

    def _make_post_hook(eta: float, bounds_l: dict[str, torch.Tensor] | None):
        def _post(_mod, _inp, out: torch.Tensor):
            chunks = list(out.chunk(6, dim=-1))
            if bounds_l is not None:
                m_vec = bounds_l["channel_M"].to(device=out.device, dtype=out.dtype)  # (6,)
                for ci in range(6):
                    chunks[ci] = bound_fn(chunks[ci], m_vec[ci])
            if eta != 1.0:
                chunks[2] = chunks[2] * eta
                chunks[5] = chunks[5] * eta
                if bounds_l is not None and "post_gate_M" in bounds_l:
                    gm = bounds_l["post_gate_M"].to(device=out.device, dtype=out.dtype)
                    chunks[2] = bound_fn(chunks[2], gm[0])
                    chunks[5] = bound_fn(chunks[5], gm[1])
            return torch.cat(chunks, dim=-1)

        return _post

    try:
        for l in range(n_layers):
            blk = pred_blocks[l]
            if l not in keep_set:
                saved_forwards[l] = blk.forward
                blk.forward = _skip_forward
            else:
                if action_lam != 1.0 or c_max is not None:
                    handles.append(
                        blk.adaLN_modulation.register_forward_pre_hook(
                            _make_pre_hook(float(action_lam), c_max)
                        )
                    )
                b_l = dp_bounds.get(l) if dp_bounds is not None else None
                if gate_eta != 1.0 or b_l is not None:
                    handles.append(
                        blk.adaLN_modulation.register_forward_hook(
                            _make_post_hook(float(gate_eta), b_l)
                        )
                    )
        yield adapter
    finally:
        for h in handles:
            h.remove()
        for l, orig_fwd in saved_forwards.items():
            pred_blocks[l].forward = orig_fwd


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: AdaLN anatomy & DP-aware pruning diagnostic")
    add_checkpoint_trust_argument(parser)
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "datasets" / "reacher_random_eval.h5",
    )
    parser.add_argument(
        "--bank-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "interventions" / "reacher_stage4_redundancy_diag.json",
    )
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    t0 = time.time()

    _params = inspect.signature(LeWMAdapter.from_checkpoint).parameters
    _kw = {"trust_config": args.trust_config} if "trust_config" in _params else {}
    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, **_kw)
    c_null = compute_null_action_cond(adapter)

    # Load 20 lossless open-loop episodes + 458-anchor bank
    dataset = ensure_eval_dataset(args.dataset_path, num_episodes=60, episode_steps=100, seed=42)
    act_col = np.asarray(dataset.get_col_data("action"))
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    action_scaler = preprocessing.StandardScaler().fit(act_col)
    img_tf = build_img_transform(224)

    z_hist_list, z_future_list, a_true_list = [], [], []
    for ep_idx in range(min(30, len(dataset.lengths))):
        ep = dataset.load_episode(ep_idx)
        px = ep["pixels"]
        px_t = px if isinstance(px, torch.Tensor) else torch.from_numpy(np.asarray(px))
        if px_t.ndim == 4 and px_t.shape[-1] == 3:
            px_t = px_t.permute(0, 3, 1, 2)
        acts = ep["action"]
        acts_np = acts.numpy() if isinstance(acts, torch.Tensor) else np.asarray(acts)
        if len(px_t) < 36 or len(acts_np) < 35:
            continue
        frames = torch.stack([img_tf(tv_tensors.Image(px_t[k])) for k in range(0, 36, 5)]).to(device)
        z_8, _ = adapter.encode(frames)
        a_norm = action_scaler.transform(acts_np[:35]).reshape(7, 10)
        z_hist_list.append(z_8[:3])
        z_future_list.append(z_8[3:])
        a_true_list.append(torch.from_numpy(a_norm).to(device=device, dtype=torch.float32))

    z_hist = torch.stack(z_hist_list, dim=0)  # (30, 3, 192)
    z_future = torch.stack(z_future_list, dim=0)  # (30, 5, 192)
    a_true = torch.stack(a_true_list, dim=0)  # (30, 7, 10)
    # Extreme CEM candidate stress test (2.5x normal action std — tests tail explosions!)
    a_extreme = a_true * 2.5

    bank = load_counterfactual_bank(args.bank_path)
    eps_idx = 2  # eps = 1e-2 (macroscopic control scale)
    eps_val = float(bank.eps_grid[eps_idx])
    h_v = bank.h_vec(eps_val, A_MIN, A_MAX)
    n_anc = bank.n_anchors
    z_bank = torch.from_numpy(bank.context_embs).to(device=device, dtype=torch.float32)
    a_pert = np.empty((n_anc, 4, 3, 10), dtype=np.float32)
    U_bank = np.empty((n_anc, bank.v_heldout.shape[1], 2), dtype=np.float64)
    for i in range(n_anc):
        a_pert[i], _ = bank.perturbed_sequences_for_scale(i, eps_val, A_MIN, A_MAX)
        U_bank[i] = bank.heldout_u_matrix(i, eps_val, A_MIN, A_MAX)
    a_pert_t = torch.from_numpy(a_pert).to(device=device)

    # ------------------------------------------------------------------
    # PART 1: Inside-the-Skull AdaLN Modulation Anatomy (L0..L5)
    # Calibrate DP quantiles strictly on first half (cal_n=229) to prevent leakage!
    # ------------------------------------------------------------------
    cal_n = n_anc // 2
    hook_names = (
        [f"pred.blocks.{l}.adaln_cond" for l in range(6)]
        + [f"pred.blocks.{l}.adaln_params" for l in range(6)]
    )
    zf_all = z_bank.unsqueeze(1).expand(n_anc, 4, 3, 192).reshape(n_anc * 4, 3, 192)
    af_all = a_pert_t.reshape(n_anc * 4, 3, 10)
    _, cache = adapter.run_with_cache(zf_all, af_all, hook_names=hook_names)

    anatomy: dict[str, Any] = {}
    dp_bounds_q99: dict[int, dict[str, torch.Tensor]] = {}
    dp_bounds_q95: dict[int, dict[str, torch.Tensor]] = {}
    dp_bounds_q99_margin: dict[int, dict[str, torch.Tensor]] = {}

    c0_all = torch.linalg.norm(cache["pred.blocks.0.adaln_cond"][:, -1, :], dim=-1).cpu().numpy()
    c0_cal = c0_all[: cal_n * 4]
    c_q99 = float(np.percentile(c0_cal, 99))
    c_q95 = float(np.percentile(c0_cal, 95))
    c_q99_m = float(c_q99 * 1.15)

    print("\n" + "=" * 118)
    print(f"PART 1 — INSIDE-THE-SKULL ADALN MODULATION ANATOMY (Reacher, L0..L5, N={n_anc}, DP cal={cal_n} / eval={n_anc-cal_n})")
    print("=" * 118)
    print(f"Conditioning ||c||_2 quantiles (cal): p50={np.median(c0_cal):.3f}, p95={c_q95:.3f}, p99={c_q99:.3f}, max={c0_cal.max():.3f}")
    print(
        f"{'Layer':<6} | {'|shift_m| p99':>13} | {'|scale_m| p99':>13} | {'|gate_m| p99':>12} | "
        f"{'|gate_mlp| p99':>14} | {'||d(params)/da||':>16} | {'Dominant Channel (d/da frac)':<30}"
    )
    print("-" * 118)

    for l in range(6):
        params = cache[f"pred.blocks.{l}.adaln_params"][:, -1, :]  # (N*4, 6*192)
        chunks = params.chunk(6, dim=-1)  # 6 x (N*4, 192)
        ch_stats = {}
        q99_list, q95_list, q99m_list = [], [], []
        ch_sens = []

        for ci, cname in enumerate(CHANNEL_NAMES):
            arr_full = chunks[ci].abs().cpu().numpy()
            arr_cal = arr_full[: cal_n * 4]
            q50, q95, q99, mx = np.percentile(arr_full, [50, 95, 99, 100])
            c95, c99 = np.percentile(arr_cal, [95, 99])
            q99_list.append(float(c99))
            q95_list.append(float(c95))
            # For soft_clamp_band (15% band), set M = c99 / 0.85 so identity holds up to c99!
            q99m_list.append(float(c99 / 0.85))

            # Finite-diff Jacobian norm ||d(channel)/da||_F across all 458 anchors
            c_4 = chunks[ci].reshape(n_anc, 4, -1).double().cpu().numpy()
            j0 = (c_4[:, 0, :] - c_4[:, 1, :]) / (2.0 * h_v[0])
            j1 = (c_4[:, 2, :] - c_4[:, 3, :]) / (2.0 * h_v[1])
            sens_med = float(np.median(np.sqrt(np.sum(j0**2 + j1**2, axis=1))))
            ch_sens.append(sens_med)
            ch_stats[cname] = {
                "abs_p50": float(q50),
                "abs_p95": float(q95),
                "abs_p99": float(q99),
                "abs_max": float(mx),
                "tail_ratio_p99_p50": float(q99 / max(q50, 1e-8)),
                "action_sens_norm_median": sens_med,
            }

        tot_sens = float(np.sqrt(sum(s**2 for s in ch_sens)))
        dom_idx = int(np.argmax(ch_sens))
        dom_frac = ch_sens[dom_idx] ** 2 / max(tot_sens**2, 1e-12) * 100.0
        anatomy[f"L{l}"] = {
            "total_param_action_sens_norm": tot_sens,
            "dominant_channel": CHANNEL_NAMES[dom_idx],
            "dominant_channel_energy_pct": dom_frac,
            "channels": ch_stats,
        }
        dp_bounds_q99[l] = {"channel_M": torch.tensor(q99_list, dtype=torch.float32)}
        dp_bounds_q95[l] = {"channel_M": torch.tensor(q95_list, dtype=torch.float32)}
        dp_bounds_q99_margin[l] = {"channel_M": torch.tensor(q99m_list, dtype=torch.float32)}

        print(
            f"L{l:<5} | {q99_list[0]:13.3f} | {q99_list[1]:13.3f} | {q99_list[2]:12.3f} | "
            f"{q99_list[5]:14.3f} | {tot_sens:16.3f} | {CHANNEL_NAMES[dom_idx]} ({dom_frac:.1f}%)"
        )

    # ------------------------------------------------------------------
    # PART 2: Mechanistic Pruning + Gain Reallocation + DP-Aware Bounding
    # Evaluated on held-out half (anchors [cal_n:]) + 30 lossless rollouts!
    # ------------------------------------------------------------------
    def _rollout_5(a_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_win = list(z_hist.unbind(dim=1))
        preds = []
        for step in range(5):
            z_in = torch.stack(z_win[-3:], dim=1)
            a_in = a_seq[:, step : step + 3, :]
            p = adapter.forward(z_in, a_in)[:, -1, :]
            preds.append(p)
            z_win.append(p)
        pred_5 = torch.stack(preds, dim=1)
        return pred_5[:, 0], pred_5

    eval_indices = list(range(cal_n, n_anc))
    n_eval_anc = len(eval_indices)
    z_eval_b = z_bank[cal_n:]
    a_eval_p = a_pert_t[cal_n:]

    def _eval_config(
        name: str,
        keep_layers: list[int],
        action_lam: float = 1.0,
        gate_eta: float = 1.0,
        dp_bounds: dict | None = None,
        c_max: float | None = None,
        bound_mode: str = "tanh",
    ) -> dict[str, Any]:
        with pruned_dp_adaln_context(
            adapter, keep_layers, c_null,
            action_lam=action_lam, gate_eta=gate_eta,
            dp_bounds=dp_bounds, c_max=c_max, bound_mode=bound_mode,
        ):
            p1, p5 = _rollout_5(a_true)
            _, p5_ext = _rollout_5(a_extreme)

            # Warmup + median of 3 passes for clean latency timing
            lat_runs = []
            J_out = np.empty((n_eval_anc, 192, 2), dtype=np.float64)
            bsz = 64
            for rep in range(3):
                if device == "cuda":
                    torch.cuda.synchronize()
                t_lat0 = time.perf_counter()
                for s in range(0, n_eval_anc, bsz):
                    e = min(s + bsz, n_eval_anc)
                    b = e - s
                    zf = z_eval_b[s:e].unsqueeze(1).expand(b, 4, 3, 192).reshape(b * 4, 3, 192)
                    af = a_eval_p[s:e].reshape(b * 4, 3, 10)
                    pr = adapter.forward(zf, af)[:, -1, :].reshape(b, 4, 192)
                    if rep == 0:
                        pr_np = pr.double().cpu().numpy()
                        J_out[s:e, :, 0] = (pr_np[:, 0, :] - pr_np[:, 1, :]) / (2.0 * h_v[0])
                        J_out[s:e, :, 1] = (pr_np[:, 2, :] - pr_np[:, 3, :]) / (2.0 * h_v[1])
                if device == "cuda":
                    torch.cuda.synchronize()
                lat_runs.append((time.perf_counter() - t_lat0) * 1000.0)
            lat_ms = float(np.median(lat_runs[1:]))

        assert count_active_hooks(adapter.model) == 0

        dgs, gains, nfracs, coss, wapes = [], [], [], [], []
        for idx_local, i in enumerate(eval_indices):
            Je = bank.J_env_emb[eps_idx, i]
            Jf = bank.J_mod_emb[eps_idx, i]
            Jp = J_out[idx_local]
            nfracs.append(float(np.linalg.norm(Jp, "fro") / (np.linalg.norm(Jf, "fro") + 1e-30)))
            m = compute_gram_metrics(Je, Jp)
            dgs.append(m["D_G"])
            gains.append(m["gain_ratio"])
            coss.append(m["cos_signed"])
            wapes.append(compute_wape(Jp.T @ Jp, U_bank[i], bank.r_emb_centered[eps_idx, i]) * 100.0)

        ext_norms = torch.linalg.norm(p5_ext[:, -1, :], dim=-1).cpu().numpy()
        return {
            "name": name,
            "keep_layers": keep_layers,
            "n_layers": len(keep_layers),
            "pruned_pct": round((1.0 - len(keep_layers) / 6.0) * 100.0, 1),
            "action_lam": action_lam,
            "gate_eta": gate_eta,
            "dp_bounded": dp_bounds is not None,
            "bound_mode": bound_mode if dp_bounds is not None else "none",
            "mse_1step": float(F.mse_loss(p1, z_future[:, 0]).item()),
            "mse_5step": float(F.mse_loss(p5, z_future).item()),
            "norm_frac": float(np.median(nfracs)),
            "gain_1e2": float(np.median(gains)),
            "D_G_1e2": float(np.median(dgs)),
            "cos_signed_1e2": float(np.median(coss)),
            "wape_1e2_pct": float(np.median(wapes)),
            "extreme_emb_norm_p99": float(np.percentile(ext_norms, 99)),
            "pred_latency_ms": round(lat_ms, 2),
        }

    configs = [
        # Baseline 6L: vanilla vs DP-aware tanh vs DP-aware soft_clamp_band (§4.4.2)
        ("base_6L_vanilla", [0, 1, 2, 3, 4, 5], 1.0, 1.0, None, None, "none"),
        ("base_6L_dp_tanh99", [0, 1, 2, 3, 4, 5], 1.0, 1.0, dp_bounds_q99, c_q99, "tanh"),
        ("base_6L_dp_soft99", [0, 1, 2, 3, 4, 5], 1.0, 1.0, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        ("base_6L_dp_soft95", [0, 1, 2, 3, 4, 5], 1.0, 1.0, dp_bounds_q95, c_q95, "soft_clamp_band"),
        # 33% Pruned: 4L keep {1,2,3,4} (drop L0, L5)
        ("prune4L_keep1234_raw", [1, 2, 3, 4], 1.0, 1.0, None, None, "none"),
        ("prune4L_keep1234_eta1p35", [1, 2, 3, 4], 1.0, 1.35, None, None, "none"),
        ("prune4L_keep1234_eta1p35_tanh", [1, 2, 3, 4], 1.0, 1.35, dp_bounds_q99, c_q99, "tanh"),
        ("prune4L_keep1234_eta1p35_soft", [1, 2, 3, 4], 1.0, 1.35, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        ("prune4L_keep1234_lam1p28_soft", [1, 2, 3, 4], 1.28, 1.0, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        # 50% Pruned: 3L keep {2,3,4} (drop L0, L1, L5) vs control keep {0,1,5}
        ("prune3L_keep234_raw", [2, 3, 4], 1.0, 1.0, None, None, "none"),
        ("prune3L_keep234_eta1p75", [2, 3, 4], 1.0, 1.75, None, None, "none"),
        ("prune3L_keep234_eta1p75_tanh", [2, 3, 4], 1.0, 1.75, dp_bounds_q99, c_q99, "tanh"),
        ("prune3L_keep234_eta1p75_soft", [2, 3, 4], 1.0, 1.75, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        ("prune3L_keep234_lam1p60_soft", [2, 3, 4], 1.60, 1.0, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        ("prune3L_ctrl015_raw", [0, 1, 5], 1.0, 1.0, None, None, "none"),
        ("prune3L_ctrl015_eta2p20", [0, 1, 5], 1.0, 2.20, None, None, "none"),
        ("prune3L_ctrl015_eta2p20_soft", [0, 1, 5], 1.0, 2.20, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
        # 67% Pruned: 2L keep ONLY {3,4}
        ("prune2L_keep34_raw", [3, 4], 1.0, 1.0, None, None, "none"),
        ("prune2L_keep34_eta2p20", [3, 4], 1.0, 2.20, None, None, "none"),
        ("prune2L_keep34_eta2p20_soft", [3, 4], 1.0, 2.20, dp_bounds_q99_margin, c_q99_m, "soft_clamp_band"),
    ]

    results = []
    base_lat = None
    print("\n" + "=" * 124)
    print("PART 2 — ZERO-RETRAINING MECHANISTIC PRUNING + DP-AWARE BOUNDED ADALN GAIN REALLOCATION (Reacher)")
    print("=" * 124)
    print(
        f"{'Config':<32} | {'L':>2} | {'1st MSE':>8} | {'5st MSE':>8} | {'||J||/f':>7} | "
        f"{'D_G1e2':>7} | {'cos1e2':>7} | {'WAPE%':>6} | {'ExtP99':>6} | {'Speedup':>7}"
    )
    print("-" * 124)
    for cfg in configs:
        r = _eval_config(*cfg)
        if base_lat is None:
            base_lat = r["pred_latency_ms"]
        r["pred_speedup_x"] = round(base_lat / max(r["pred_latency_ms"], 1e-3), 2)
        results.append(r)
        print(
            f"{r['name']:<32} | {r['n_layers']:2d} | {r['mse_1step']:8.5f} | {r['mse_5step']:8.5f} | "
            f"{r['norm_frac']:7.3f} | {r['D_G_1e2']:7.4f} | {r['cos_signed_1e2']:+7.4f} | "
            f"{r['wape_1e2_pct']:6.2f} | {r['extreme_emb_norm_p99']:6.2f} | {r['pred_speedup_x']:6.2f}x"
        )

    report = {
        "provenance": {
            "script": "scripts/stage4_adaln_redundancy_diag.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "n_anchors_total": n_anc,
            "n_anchors_cal": cal_n,
            "n_anchors_eval": n_eval_anc,
            "n_rollout_eps": len(z_hist_list),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "adaln_anatomy": anatomy,
        "conditioning_norm_quantiles": {"p50": float(np.median(c0_cal)), "p95": c_q95, "p99": c_q99, "max": float(c0_cal.max())},
        "pruning_benchmark": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out_json} (elapsed={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
