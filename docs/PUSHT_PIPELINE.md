# Push-T (`swm/PushT-v1`) Pipeline — Design, Checklist & Engineering Guide

Reference guide for adapting the `arXiv:2610.31716` Local Action Geometry protocol and running Stage 2 mechanistic localization (`Extensions 1–4`) on frozen action-conditioned LeWM checkpoints (`quentinll/lewm-pusht`).

> **Note:** Push-T is **not** evaluated in `arXiv:2610.31716`, so there are no external Gram/WAPE anchor-paper targets to match. Validation relies on strict replay determinism, visual/adapter parity, repeatability ICC, structural null invariants, physics-based Free-Space vs. Contact sanity checks, and published LeWM Push-T CEM planning parity (`~86%` latent-$\ell_2$ baseline comparison in Progress-JEPA).
>
> **Companion docs:** `docs/RESEARCH.md` (equations & roadmap) · `docs/CUBE_PIPELINE.md` (Cube Stage 2 guide) · `README.md` (Reacher Stage 0/1 summary)

---

## 1. Overall Design Decisions

### 1.1 Dataset & Storage Strategy (Colab / Disk-Constrained Friendly)
- **Source:** Use the columnar Parquet release (`fracapuano/lewm-pusht`, `refs/convert/parquet`) instead of downloading RGB images for the full dataset.
- **Two-tier slim artifact split** (`scripts/prepare_dataset_pusht.py`):
  1. `artifacts/datasets/pusht_expert_states.h5`: **all episodes, zero images** (`ep_len`, `ep_offset`, `action` [2-d], `state` [7-d], `proprio` [4-d]) via HTTP column projection on Parquet shards. Used by `reproduce_pusht.py` and full-dataset action stats.
  2. `artifacts/datasets/pusht_action_stats.json`: exact full-dataset `StandardScaler` statistics (`2,318,051` valid non-terminal action steps; terminal steps masked to `NaN`; `mean=[-0.00792, 0.00691]`, `std=[0.20915, 0.20743]`).
  3. `artifacts/datasets/pusht_expert_eval100.h5`: **first 100 episodes with JPEG-decoded `224×224×3` uint8 RGB frames** (`action`, `state`, `proprio`, `pixels`). Used exclusively for `eval_pusht_cem.py` and Stage 3 closed-loop CEM.
- **Why JPEG-encoded eval frames are safe here:**
  - `reproduce_pusht.py` and all `stage2_*_pusht.py` scripts **never read dataset images**—every context and counterfactual frame is rendered live in `swm/PushT-v1`.
  - On `eval100.h5`, decoded JPEG frames match `with_target=True` live renders closely (`pix MAE = 0.470/255`, `emb MSE = 0.002060`, vs. `0.383936` when `with_target=False`—a `186×` gap).

### 1.2 Simulator Replay & Visual Parity Contract
- **Fresh-space `pymunk` restoration (`reset_pusht_to_init`):** Each anchor and every counterfactual branch calls `env.reset(seed=0)` to create a fresh `pymunk` physics space (eliminating Chipmunk2D warm-start arbiter drift), sets `env_u.with_target = True`, zeroes `block.velocity` / `block.angular_velocity`, restores the 7-d `init_state` via `_set_state()`, clears `latest_action`, and replays 10 recorded context steps + 5 branch steps live. This achieves exact determinism (`ctx_pix_diff = 0`, `branch_pix_diff = 0`, `pose_diff = 0.0`, `vel_diff = 0.0`) **even mid-contact**.
- **7-d state limitation (known & audited):** Push-T's archived `state` is `[agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy]`, omitting `block_vx`, `block_vy`, and `block_angular_velocity`. Zeroing block velocity at step `s` causes minor prefix settling drift against the archived step-10 state (`median = 0.758`, `max = 7.168` on the `512 px` / `px·s⁻¹` scale), while live counterfactual branching from step 10 remains bit-exact (`0.0`).
- **Visual target flag invariance:** Unlike OGBench Cube (where target markers are hidden), `quentinll/lewm-pusht` was trained with **`with_target=True`**. Always set `with_target = True` on every env in both offline reproduction and closed-loop CEM evaluation.
- **Physical pose & velocity metric (App. D.1 analog):** 5-d pose `[agent_x, agent_y, block_x, block_y, block_angle]` scaled by `0.1 × 512 = 51.2 px` (translational) and `1.0 rad` (angular, wrapped via `atan2(sin, cos)`), normalized by `1/sqrt(5)`. 10-d pose+velocity vector uses `horizon_sec = 0.50 s` (5 wrapper steps at 10 Hz).
- **Perturbation scale grid & reserve pool:** Push-T uses `EPS_GRID = (3e-3, 1e-2, 3e-2)` (shifted up from Reacher/Cube's `(1e-3, 3e-3, 1e-2)` to stay cleanly above `512 → 224` pixel rasterization limits). `reproduce_pusht.py` draws a stratified reserve pool (`N + max(10, N // 4)`) and skips/logs any zero-trace deadzone anchor (`tr(G_env_emb) <= 1e-6`, `tr(G_env_pix) <= 1e-12`, or `tr(G_mod_emb) <= 1e-12`) so the saved bank contains exactly `N=500` clean anchors (`2/502` skipped in the verified run).
- **Exact physics contact stratification:** Anchors are sampled 50/50 using a fast archived block-motion proxy (`dpos > 0.5 px | dang > 0.005 rad`) over `2,048,875` eligible windows (only `7,586` [`0.37%`] excluded for action clipping), then labeled using exact `pymunk` contact counts (`n_contacts_branch > 0` across the 5 base steps) into **Free-Space** vs. **Contact**. Also records `is_contact_branch_flip` (contact-onset anchors where `±h_i e_i` branches disagree on contact).
- **Disjoint held-out seed:** `HELDOUT_BASE_SEED = 20261021 + 200000` (disjoint from Cube `+0` and Reacher `+100000`).

### 1.3 Mechanistic Analysis & Control Architecture
- **Shared adapter contract:** All encoder/predictor hooks, Logit-Lens projections, and AdaLN patching go through `world_model_lens.backends.LeWMAdapter` (zero duplicated forward logic across scripts).
- **Regime-stratified reporting:** All Push-T Stage 2 scripts report metrics **both overall** (top-level keys compatible with `icwm.plots`) **and stratified** into `free_space` vs. `contact` under `report["regimes"]`.
- **Zero-retraining lens controls:** Evaluate intermediate predictor blocks with:
  1. Raw hidden-state Gram (intrinsic geometry, readout-free),
  2. Logit-Lens (frozen `pred.norm` + `pred.out_proj`),
  3. Affine Tuned-Lens (`W_l h + b_l`, ridge-regularized, fit once on shared 50% episode-disjoint train split),
  4. Residual Tuned-Lens (`logit_lens(h + W_l h + b_l)`, zero-initialized, fit once on the same shared 50% episode-disjoint train split via `fit_residual_tuned_lens`).
- **Non-oracle steering discipline:** AdaLN gate scales `η` are selected strictly on the 50% episode-disjoint training split (overall) and evaluated strictly on the held-out 50% test episodes (`N_test = 252`), overall and per regime.
- **Closed-loop CEM scalability:** Run multi-episode Push-T CEM evaluations in **chunks of 20 environments** (`--chunk-size 20`) and merge per-episode results into the 50-episode JSON report.

### 1.4 Artifacts Produced
| Artifact | Role | Tracked in Git? |
|---|---|---|
| `artifacts/datasets/pusht_expert_states.h5` | Full non-image state bank (`action`, `state`, `proprio`) | No (regenerable) |
| `artifacts/datasets/pusht_expert_eval100.h5` | 100-ep CEM eval bank (`pixels`, `state`, `proprio`, `action`) | No (regenerable) |
| `artifacts/datasets/pusht_action_stats.json` | Full-dataset action mean/std & contact rate | Yes (small) |
| `artifacts/banks/pusht_anchors_v1.npz` | Shared `N=500` counterfactual bank (`init_state`, contact flags, Grams/Jacobians) | No (regenerable) |
| `artifacts/caches/pusht_{enc,pred}_layers.npz` | Per-layer Jacobians & Grams | No (regenerable) |
| `artifacts/pusht_repro_n500.json` | Baseline tables, repeatability, CIs, Table 6, regime splits & zero-trace audit | Yes |
| `artifacts/pusht_stage2_{encoder,predictor}.json` | Ext. 1–3 summaries, blur check, lens controls & regime splits | Yes |
| `artifacts/patching/pusht_adaln_patch.json` | Ext. 4 necessity/sufficiency/prefix/suffix, steering & regime splits | Yes |
| `artifacts/pusht_cem_eval.json` | Baseline closed-loop Push-T CEM success, visual parity & rollout checks | Yes |
| `our_Research_viz_res/10_*`–`15_*` (`.png` + `.pdf`) | Publication figures (overview, baseline, Ext. 1–4, Free-Space vs. Contact) | Yes |

---

## 2. Verified Reference Results & Verification Gates

### 2.1 Verified Push-T Reference Run (`N=500`, `d_a=2`, `ε ∈ {0.003, 0.01, 0.03}`)
*(No `arXiv:2610.31716` targets exist for Push-T; table records our verified baseline & mechanistic results for future regressions and Stage 3 comparisons.)*

| Metric | Overall (`n=500`) | Free-Space (`n=241`) | Contact (`n=259`) |
|---|---|---|---|
| **Baseline CEM (50 eps, `300×30`)** | **`82.0%` (`41/50`)** *(ref: `~86%` Progress-JEPA)* | — | — |
| **`D_G` / `θ₁` (`ε=0.003`)** | `0.427` / `35.0°` | `0.517` / `46.1°` | `0.352` / `28.0°` |
| **`D_G` / `θ₁` (`ε=0.03`)** | `0.197` / `17.6°` | `0.243` / `26.7°` | `0.172` / `11.8°` |
| **`κ_env` / `κ_model` (`ε=0.003`)** | `5.3` / `2.0` | `6.4` / `1.7` | `4.3` / `2.5` |
| **Gain ratio (`ε=0.003` → `0.03`)** | `0.524` → `0.881` | `0.559` → — | `0.504` → — |
| **Signed cosine `cos_signed` / `c₁` (`0.003` → `0.03`)** | `+0.571 / +0.683` → `+0.913 / +0.940` | `+0.585` (`0.003`) | `+0.559` (`0.003`) |
| **Model / Oracle WAPE (`ε=0.003`)** | `50.3%` / `25.2%` *(Env `20.0%`, Iso `25.3%`)* | `50.5%` / `30.1%` | `50.0%` / `21.5%` |
| **Model / Oracle WAPE (`ε=0.03`)** | `17.95%` / `12.50%` | — | — |
| **Table-6 `ΔG` (`0.003 → 0.03`)** | Pose `0.0003` · Vel `0.0005` · Pix `0.1653` · Env `0.4042` (`27.4°`) · Mod `0.0035` | — | — |
| **Blur `σ=1 px` `ΔG` (`0.003 → 0.03`)** | `0.4042 → 0.2886` (`-28.6%`) | `0.4888 → 0.3322` (`-32.0%`) | `0.3292 → 0.2660` (`-19.2%`) |
| **AdaLN Sufficiency (`ε=0.03`, `L0..L5`)** | `[0.130, 0.157, 0.173, 0.192, 0.208, 0.225]` (`Σ=1.085`) | `[0.161, 0.182, 0.186, 0.174, 0.175, 0.236]` (`Σ=1.114`) | `[0.102, 0.132, 0.160, 0.215, 0.277, 0.217]` (`Σ=1.102`) |
| **AdaLN Necessity (`ε=0.03`, `L0..L5`)** | `[0.107, 0.137, 0.154, 0.171, 0.188, 0.190]` (`Σ=0.947`) | — | — |
| **Non-Oracle Steering (`N_test=252`, `ε=0.003`)** | Base `50.38%` (`D_G=0.4301`) → `L5 (η=3.5)`: `41.87%` (`0.4497`) · `all (η=1.8)`: `38.68%` (`0.4621`) | — | — |
| **Residual Tuned-Lens `R²` (`N_test=252`)** | `0.857 (L0) → 0.902 → 0.935 → 0.965 → 0.988 → 0.998 (L5)` *(Affine: `0.756 → 0.850`)* | — | — |
| **Repeatability ICC (`50×3`) / Cross-scale ICC** | `0.999999999992 / .999999999994 / .999999999997` · `cs_ICC = 0.273` | — | — |

### 2.2 Engineering & Parity Gates
- **Replay gates (`reproduce_pusht.py`):** `max_ctx_pix_diff == 0`, `max_branch_pix_diff == 0`, `max_branch_qpos_diff < 1e-12`, `max_branch_qvel_diff < 1e-12`, `max_resp_rel_diff < 0.01`.
- **Zero-trace & Gram positivity:** All `500` accepted anchors satisfy `tr(G_env_emb) > 1e-6`, `tr(G_env_pix) > 1e-12`, `tr(G_mod_emb) > 1e-12` across all scales; skipped anchors logged in `meta.excluded_zero_trace` (`2/502` [`0.4%`] in verified run).
- **Contact stratification audit:** `contact=259`, `moved=250`, `both=250`, `wall_only=9 (3.5%)`, `moved_only=0`; `branch_flip`: `0.003: 3`, `0.01: 14`, `0.03: 39`. Confirm `wall_only / contact <= 15%` and both regimes non-empty.
- **Encoder parity (`stage2_localize_encoder_pusht.py`):** `max_ctx_pix_diff == 0`, `median DG@mid < 1e-2`, outlier count (`DG@mid >= 5e-2`) `<= max(5, 2% * N)`. *(Verified: median `2.51e-07`, max `2.62e-06`, `0/500` outliers.)*
- **Predictor & AdaLN parity:** `max_out_proj_DG_diff < 1e-3` *(verified `4.18e-05`)*, `max_full_model_DG_diff < 1e-3` *(verified `4.26e-05`)*.
- **Visual parity (`eval_pusht_cem.py`):** `with_target_true_emb_mse << with_target_false_emb_mse` and `< mse_1step_true` *(verified `0.002060` vs `0.383936` and `0.0031`)*.
- **Rollout sanity check:** `emb_mean ≈ 0` (`-0.0505`), `emb_std ≈ 1` (`1.0245`), `mse_1step_true << mse_1step_zero < mse_1step_copy` (`0.0031 << 0.0530 < 0.0606`), `mse_5step_true << mse_5step_zero < mse_5step_copy` (`0.0176 << 1.3907 < 1.3977`).
- **Hard structural invariants (`tests/test_pusht_analysis.py`):** `repeat_ICC > 0.99`, `paired_model_minus_shuffle` 95% CI upper bound `< 0`, `wape_env_pct <= wape_model_pct`, and `LeWMAdapter` parity `D_G < 1e-4`.

---

## 3. Reusable End-to-End Checklist (Push-T Pipeline)

### Phase A — Environment & Checkpoint
- [ ] Python 3.10 venv with CUDA PyTorch, `pymunk` (`7.4.0` verified), `stable-worldmodel`, and the [pinned WorldModelLens dependency](../requirements.txt).
- [ ] On Linux/Colab, set `export SDL_VIDEODRIVER=dummy` before running any Push-T script.
- [ ] Frozen checkpoint downloaded to `./lewm-pusht` (`quentinll/lewm-pusht`: `config.json` + `weights.pt`, `18,034,478` params).
- [ ] Confirm no leftover `#@title` / `%%writefile` magics in `scripts/*pusht*.py` or `tests/test_pusht_analysis.py`.

### Phase B — Dataset Preparation & Sanity Check
- [ ] Run `python scripts/prepare_dataset_pusht.py --eval-episodes 100`.
- [ ] Confirm terminal actions masked to `NaN`, action range within `[-1, 1]`, and `pusht_action_stats.json` has `~2.32M` valid steps.
- [ ] Confirm `pusht_expert_eval100.h5` contains `ep_len`, `ep_offset`, `action` (2-d), `state` (7-d), `proprio` (4-d), and `pixels` (`224×224×3` uint8).

### Phase C — Code-Path Quick Check (Before Full `N=500`)
- [ ] Run `python tests/test_pusht_analysis.py -v` (unit tests pass).
- [ ] Run `--quick` suite: `eval_pusht_cem.py`, `reproduce_pusht.py`, `stage2_localize_encoder_pusht.py`, `stage2_localize_predictor_pusht.py`, `stage2_adaln_patching_pusht.py`, and `render_stage2_pusht_plots.py`. The Stage 2 analysis scripts also require `--trust-config` in quick mode.
- [ ] Verify `with_target=True` wins visual parity by orders of magnitude (`0.00206` vs `0.38394`), rollout MSEs pass, replay diffs are `0`, and `quick_10_`–`quick_15_` render `3×10⁻³` / `3×10⁻²` labels cleanly.

### Phase D — Full `N=500` Stage 2 Suite
- [ ] `python scripts/eval_pusht_cem.py --num-eval 50 --chunk-size 20 --out-json artifacts/pusht_cem_eval.json` (~2.5 min) → verify `~82%` success (`41/50`).
- [ ] `python scripts/reproduce_pusht.py` (~13 min) → verify replay `0`, `repeat_ICC > 0.99`, zero-trace skip count small (`2/502`), and balanced Free-Space/Contact regimes.
- [ ] `python scripts/stage2_localize_encoder_pusht.py --trust-config` (~3.5 min) → verify `0/500` `enc.proj` outliers and regime-split blur drop.
- [ ] `python scripts/stage2_localize_predictor_pusht.py --trust-config` (~1s forward) → verify `max_out_proj_DG_diff < 1e-3`, `RS R²` high (`0.857–0.998`), and zero sign flips.
- [ ] `python scripts/stage2_adaln_patching_pusht.py --trust-config` (~13.5 min) → verify `max_full_model_DG_diff < 1e-3`, additive sum `~1.0`, and interior steering optima (`L5: η=3.5`, `all: η=1.8`).
- [ ] `python scripts/render_stage2_pusht_plots.py` → inspect all 6 PNGs (`10_`–`15_`) for axis scaling, mathtext formatting, and legend placement (especially Fig. `15` Panel B).
- [ ] Run the test suite. Checkpoint-dependent tests require explicit authorisation of the reviewed checkpoint directory.
  ```bash
  ICWM_TRUSTED_LEWM_DIR="$PWD/lewm-pusht" python tests/test_pusht_analysis.py -v
  ```
  Confirm that `test_pusht_bank_and_invariants` passes without being skipped. This requires the trusted checkpoint and the full counterfactual bank.

### Phase E — Provenance & Archiving
- [ ] Confirm `ckpt_sha256`, `worldmodellens_git_sha`, `pymunk_version`, `torch_version`, `eps_grid`, and `excluded_zero_trace` are recorded in JSON reports.
- [ ] Back up `artifacts/` (especially `banks/*.npz`, `caches/*.npz`, and JSON reports) and `our_Research_viz_res/10_*`–`15_*` off ephemeral Colab storage.
- [ ] Record appendix caveats: legacy `1e3`/`1e2` JSON keys store `[0.003, 0.01, 0.03]` values; `9/259` (`3.5%`) contact anchors are `wall_only`; `state10` prefix drift (`0.758` med / `7.168` max) from missing `block_vel`; `2/502` corner/deadzone zero-trace skips.

---

## 4. Key Engineering Quirks Solved & Pitfalls to Remember

### 1. Stale Chipmunk2D / `pymunk` Warm-Start Arbiters Break Branch Replay
- **Symptom:** Restoring entity positions/velocities inside an existing `pymunk` space produces non-deterministic drift during contact branches.
- **Fix:** Always call `env.reset(seed=0)` inside `reset_pusht_to_init()` to construct a **fresh** `pymunk` space before calling `env_u._set_state(init_state)` and replaying the 10-step prefix. Achieves exact `0.0` pose/vel diff and `0` pixel diff even mid-contact.

### 2. Zero-Trace Deadzone Anchors Crash `compute_gram_metrics()`
- **Symptom:** `ValueError: Invalid Gram trace: tr_env=0.0, tr_model=3.537` mid-run when both `±h_i e_i` perturbations produce bit-identical `224×224` frames (e.g., agent/block jammed in a wall corner).
- **Fix:** Use `EPS_GRID = (3e-3, 1e-2, 3e-2)` AND draw a stratified reserve pool in `reproduce_pusht.py` so any candidate with `tr(G_env_emb) <= 1e-6`, `tr(G_env_pix) <= 1e-12`, or `tr(G_mod_emb) <= 1e-12` is cleanly skipped and logged into `meta.excluded_zero_trace` (`2/502` anchors skipped in the verified run).

### 3. `with_target=True` Is Required (Opposite of OGBench Cube)
- **Observed:** `with_target=False` produces `emb MSE = 0.383936` vs. `0.002060` for `with_target=True` (`186×` worse). Always explicitly set `with_target = True` on every env in both offline reproduction and closed-loop CEM evaluation.

### 4. Legacy `1e3` / `1e2` Field Names & `icwm.plots` Text Relabeling
- **Caveat:** To preserve drop-in compatibility with `icwm/plots.py`, Push-T reports keep legacy JSON field names (`cross_scale_1e3_to_1e2`, `best_eta_by_train_1e3`, `test_at_best_eta_1e3`, `max_proj_gram_diff_1e3`/`1e2`, `cross_scale_spearman_D_G["1e-3_vs_1e-2"]`) even though the underlying data comes from `eps_grid = [0.003, 0.01, 0.03]`.
- **Rendering fix:** `render_stage2_pusht_plots.py` aliases keys for `icwm.plots` and runs `_relabel_eps_text()` using `\\times` (double-escaped so Python does not turn `\t` into a tab inside Matplotlib mathtext).

### 5. `np.median` Silently Locks Steering `eta = 1.0` on Any `NaN` WAPE
- **Caveat:** In `stage2_adaln_patching_pusht.py`, `sweep_train` currently uses `np.median(...)`. Because our reserve-pool gate keeps all `tr(G_env_emb) > 1e-6`, `N=500` runs cleanly—but if reusing on unfiltered banks, swap to `np.nanmedian(...)`.

### 6. `Free-Space > Contact` Discrepancy Is Signal, Not a Bug
- **Observed:** At `ε=0.003`, Free-Space (`D_G = 0.517`, `κ_env = 6.4`) looks *worse* than Contact (`D_G = 0.352`, `κ_env = 4.3`). The regime-stratified `σ=1 px` blur diagnostic confirms why: Free-Space starts `1.48×` more scale-fragile (`0.4888` vs `0.3292`) and drops **`-32.0%`** vs **`-19.2%`** (`2.48×` larger absolute drop), consistent with lower pixel SNR / aliasing when only the small circular agent moves.

### 7. Optional Polish Items for `tests/test_pusht_analysis.py` & `icwm/plots.py`
- Fold the `min tr(G_env_emb) > 1e-6`, `min tr(G_env_pix) > 1e-6`, and `wall_only / contact <= 0.15` assertions directly into `_assert_bank_and_repro_valid()` in `tests/test_pusht_analysis.py`.
- Parameterize `icwm/plots.py` with `eps_grid` labels long-term so `_alias_scale_keys` + `_relabel_eps_text` can be removed.

### 8. Harmless Console Noise (Safe to Ignore)
- `ale-py not found` (Atari envs unused), Gymnasium `Box float32` casting warnings, and `passive_env_checker` shared-`info` / obs-space warnings during `swm/PushT-v1` evaluation.

---

## 5. Stage 3 Handoff Summary (Ready to Start)

Verified baseline & circuit targets entering closed-loop CEM interventions across all three environments:
- **Reacher (`N=458`, `d_a=2`):** Baseline CEM `80.0%` (`40/50`); AdaLN additive integrator (`Σ suff = 1.013`) peaking at **`L3–L4` (`44.3%`)** vs. low-impact `L0, L5`.
- **OGBench Cube (`N=500`, `d_a=5`):** Baseline CEM `65.0%` (`13/20`); AdaLN additive integrator (`Σ suff = 1.064`) peaking at **`L1–L2` (`47.5%`)** vs. low-impact `L4, L5`; non-oracle steering candidates `η ∈ {1.2, 1.4}` (safe at `ε=1e-2`) and `η=2.25` (all, `ε=1e-3`).
- **Push-T (`N=500`, `d_a=2`):** Baseline CEM **`82.0%` (`41/50`)**; AdaLN additive integrator (`Σ suff = 1.085`, `Σ nec = 0.947`) peaking at **`L4–L5` (`43.3%` overall; Contact `L4=0.277, L5=0.217` vs. `L0=0.102, L1=0.132`)**.
  - **Clean closed-loop ablations:** Compare peak **`L4–L5`** (or `{L4, L5}`) vs. low-impact **`L0–L1`**.
  - **Closed-loop steering caution:** `η=1.8` (all) and `η=3.5` (`L5`) are optimal at `ε=0.003` (`-11.7` / `-8.5` pts WAPE), but because `gain` is already `0.881` at `ε=0.03`, inspect `sweep_train` at gentler `η ∈ {1.1, 1.2, 1.4}` before running closed-loop Push-T CEM steering.
