# Two-Rooms (`swm/TwoRoom-v1`) Pipeline — Design, Checklist & Engineering Guide

Reference guide for adapting the `arXiv:2610.31716` Local Action Geometry protocol and running Stage 2 mechanistic localization (`Extensions 1–4`) on frozen action-conditioned LeWM checkpoints (`quentinll/lewm-tworooms`).

> **Note:** Two-Rooms is **not** evaluated in `arXiv:2610.31716`, so there are no external Gram/WAPE anchor-paper targets to match. Validation relies on strict replay determinism, visual/adapter parity, repeatability ICC, structural null invariants, physics-based Free-Space vs. Wall-Contact sanity checks, and closed-loop CEM planning health (`94.0%`).
>
> **Companion docs:** `docs/RESEARCH.md` (equations & roadmap) · `docs/CUBE_PIPELINE.md` (Cube Stage 2 guide) · `docs/PUSHT_PIPELINE.md` (Push-T Stage 2 guide) · `README.md` (Reacher Stage 0/1 summary)

---

## 1. Overall Design Decisions

### 1.1 Dataset & Storage Strategy (Colab / Disk-Constrained Friendly)
- **Source:** Use the columnar Parquet release (`fracapuano/lewm-tworooms`, `16` shards on `refs/convert/parquet`) instead of downloading images for the full dataset.
- **Note on HF naming:** Model/dataset repos are **plural** (`quentinll/lewm-tworooms`, `fracapuano/lewm-tworooms`), while the `stable_worldmodel` env ID is **singular** (`swm/TwoRoom-v1`).
- **Two-tier slim artifact split** (`scripts/prepare_dataset_tworooms.py`):
  1. `artifacts/datasets/tworooms_expert_states.h5`: **all episodes, zero images** (`ep_len`, `ep_offset`, `action` [2-d], `state` [= `pos_agent`, 2-d], `pos_target` [2-d], `proprio` [2-d], `observation` [10-d]) via HTTP column projection on Parquet shards. Used by `reproduce_tworooms.py` and full-dataset action stats.
  2. `artifacts/datasets/tworooms_action_stats.json`: exact full-dataset `StandardScaler` statistics (`910,809` valid non-terminal action steps; terminal steps masked to `NaN`; `mean=[0.00309, -0.05298]`, `std=[0.86755, 0.86864]`).
  3. `artifacts/datasets/tworooms_expert_eval100.h5`: **first 100 episodes with JPEG-decoded `224×224×3` uint8 RGB frames** (`action`, `state`, `pos_target`, `proprio`, `observation`, `pixels`). Used exclusively for `eval_tworooms_cem.py` and Stage 3 closed-loop CEM.
- **Column aliasing for `World.evaluate`:** `fracapuano/lewm-tworooms` stores `pos_agent` / `proprio` / `pos_target` with **no** column named `state`. `prepare_dataset_tworooms.py` stores `pos_agent` under `state` so `_set_state(state)` / `_set_goal_state(goal_state)` work identically to Push-T.
- **Why JPEG-encoded eval frames are safe here:**
  - `reproduce_tworooms.py` and all `stage2_*_tworooms.py` scripts **never read dataset images**—every context and counterfactual frame is rendered live in `swm/TwoRoom-v1`.
  - On `eval100.h5`, decoded JPEG frames match `render_target=False` live renders closely (`pix MAE = 0.058/255`, `emb MSE = 0.015849`, vs. `pix MAE = 1.067/255`, `emb MSE = 0.033989` for `render_target=True`).

### 1.2 Simulator Replay & Visual Parity Contract
- **Fixed scene geometry:** Verified across Shard 0 (`std == 0.0`): vertical divider wall at `x = 112.0` (`thickness = 10`), single doorway at `y = 49.0` (`size = 14`), `BORDER_SIZE = 14`, `agent_r = 7.0`, `speed = 5.0`, `DOT_STD = 7.0`, white background `[255, 255, 255]`, black wall `[0, 0, 0]`, red Gaussian agent dot `[255, 0, 0]`, `render_target = 0`.
- **Stateless kinematic replay:** `TwoRoomEnv` has **no velocities and no hidden physics state** (`_set_state` sets `agent_position` directly). Resetting via `env.reset(seed=0)`, forcing `render_target_flag = False` and `variation_space["rendering"]["render_target"].set_value(0)`, restoring `init_state`, and replaying 10 recorded context steps + 5 branch steps achieves exact determinism (`ctx_pix_diff = 0`, `branch_pix_diff = 0`, `pose_diff = 0.0`).
- **Why branch actions are resampled interior uniform (`U(-0.99, 0.99)²`):** In `fracapuano/lewm-tworooms`, **`87.2%` of actions hit exact `±1.0`** (`frac(|a| <= 0.99) = 0.126` in Shard 0), leaving only **2** unclipped 15-step windows in Shard 0 (`~32` across all 16 shards). Therefore, `reproduce_tworooms.py` keeps **real dataset `init_state` + 10-step `ctx_actions`** (preserving exact dataset context frames and state distribution) and samples **interior unclipped 5-step branch actions** `base_actions ~ U(-0.989999, 0.989999)²`, normalized by the **full-dataset** `action_mean` / `action_std`.
- **Physical pose & supplemental displacement metric:** 2-d pose `[agent_x, agent_y]` scaled by `0.1 × 224 = 22.4 px` and normalized by `1/sqrt(2)`. Because `TwoRoomEnv` is purely kinematic (no velocity state), the 4-d supplemental `pose+disp` vector appends final-step displacement `(pos_end - pos_prev) / 22.4`.
- **Perturbation grid:** Uses the **exact same `EPS_GRID = (1e-3, 3e-3, 1e-2)`** as Reacher and OGBench Cube (zero aliasing/relabeling hacks needed in `icwm/plots.py`). A small reserve pool (`N + max(10, N // 10)`) skips/logs isolated deadzone anchors (`2/502` [`0.4%`] skipped in the verified `N=500` run).
- **Exact geometric stratification:** Stratified 50/50 using exact `_apply_collisions` detection (`||p_after - (p_before + clip(a, -1, 1) * speed)|| > 1e-4` on any of the 5 base steps) into **Free-Space** (`n=253`) vs. **Wall-Contact** (`n=247`, stored under JSON key `"contact"`). Also logs `is_doorway_zone` (`223/500`), `crossed_door` (`20/500`), and `is_contact_branch_flip` (`[0, 4, 11]`).
- **Disjoint held-out seed:** `HELDOUT_BASE_SEED = 20261021 + 300000` (disjoint from Cube `+0`, Reacher `+100000`, Push-T `+200000`).

### 1.3 Mechanistic Analysis & Control Architecture
- **Shared adapter contract:** All encoder/predictor hooks, Logit-Lens projections, and AdaLN patching go through `world_model_lens.backends.LeWMAdapter`.
- **Standalone Stage 2 scripts:** `stage2_localize_predictor_tworooms.py` and `stage2_adaln_patching_tworooms.py` inline `fit_residual_tuned_lens` / evaluation helpers so they have **zero cross-dependencies** on Push-T or Cube scripts.
- **Regime-stratified reporting:** All Two-Rooms Stage 2 scripts report metrics **both overall** (top-level keys compatible with `icwm.plots`) **and stratified** into `free_space` vs. `contact` (Wall-Contact) under `report["regimes"]`.
- **Zero-retraining lens controls:** Raw hidden-state Gram, Logit-Lens, Affine Tuned-Lens, and Residual Tuned-Lens (`logit_lens(h + W_l h + b_l)`), with both Tuned-Lens controls fit strictly on the shared 50% episode-disjoint training split.
- **Non-oracle steering discipline:** AdaLN gate scales `η` use `np.nanmedian` on the 50% training split and are evaluated strictly on the held-out 50% test episodes (overall and per regime).
- **Closed-loop CEM scalability:** Run multi-episode Two-Rooms CEM evaluations in **chunks of 20 environments** (`--chunk-size 20`).

### 1.4 Artifacts Produced
| Artifact | Role | Tracked in Git? |
|---|---|---|
| `artifacts/datasets/tworooms_expert_states.h5` | Full non-image state bank (`action`, `state`, `pos_target`, `proprio`, `observation`) | No (regenerable) |
| `artifacts/datasets/tworooms_expert_eval100.h5` | 100-ep CEM eval bank (with `pixels`) | No (regenerable) |
| `artifacts/datasets/tworooms_action_stats.json` | Full-dataset action mean/std, saturation & geometry audit | Yes (small) |
| `artifacts/banks/tworooms_anchors_v1.npz` | Shared `N=500` counterfactual bank (`init_state`, collision/door flags, Grams/Jacobians) | No (regenerable) |
| `artifacts/caches/tworooms_{enc,pred}_layers.npz` | Per-layer Jacobians & Grams | No (regenerable) |
| `artifacts/tworooms_repro_n500.json` | Baseline tables, repeatability, CIs, Table 6, regime splits & zero-trace audit | Yes |
| `artifacts/tworooms_stage2_{encoder,predictor}.json` | Ext. 1–3 summaries, blur check, lens controls & regime splits | Yes |
| `artifacts/patching/tworooms_adaln_patch.json` | Ext. 4 necessity/sufficiency/prefix/suffix, steering & regime splits | Yes |
| `artifacts/tworooms_cem_eval.json` | Baseline closed-loop Two-Rooms CEM success, visual parity & rollout checks | Yes |
| `our_Research_viz_res/16_*`–`21_*` (`.png` + `.pdf`) | Publication figures (overview, baseline, Ext. 1–4, Free-Space vs. Wall-Contact) | Yes |

---

## 2. Verified Reference Results & Verification Gates

### 2.1 Verified Two-Rooms Reference Run (`N=500`, `d_a=2`, `ε ∈ {1e-3, 3e-3, 1e-2}`)
*(No `arXiv:2610.31716` targets exist for Two-Rooms; table records our verified baseline & mechanistic results for regressions and Stage 3 comparisons.)*

| Metric | Overall (`n=500`) | Free-Space (`n=253`) | Wall-Contact (`n=247`) |
|---|---|---|---|
| **Baseline CEM (50 eps, `300×30`)** | **`94.0%` (`47/50`)** | — | — |
| **`D_G` / `θ₁` (`ε=1e-3`)** | `0.205` / `11.5°` | `0.232` / `16.5°` | `0.167` / `5.5°` |
| **`D_G` / `θ₁` (`ε=1e-2`)** | `0.056` / `2.3°` | `0.051` / `3.0°` | `0.064` / `1.7°` |
| **`κ_env` / `κ_model` (`ε=1e-3`)** | `3.1` / `3.5` | `2.5` / `2.3` | `7.1` / `16.2` |
| **Gain ratio (`ε=1e-3` → `1e-2`)** | `0.768` → `1.009` | `0.763` (`1e-3`) | `0.775` (`1e-3`) |
| **Signed cosine `cos_signed` / `c₁` (`1e-3` → `1e-2`)** | `+0.767 / +0.839` → `+0.971 / +0.977` | `+0.764` (`1e-3`) | `+0.768` (`1e-3`) |
| **Model / Oracle WAPE (`ε=1e-3`)** | `27.7%` / `18.1%` *(Env `17.4%`, Iso `20.7%`)* | `24.2%` / `16.6%` | `32.9%` / `21.1%` |
| **Model / Oracle WAPE (`ε=1e-2`)** | `6.32%` / `4.77%` | — | — |
| **Table-6 `ΔG` (`1e-3 → 1e-2`)** | Pose `0.0001` · Disp `0.0001` · Pix `0.0169` (`5.2°`) · Env `0.1793` (`10.9°`) · Mod `0.0003` | — | — |
| **Blur `σ=1 px` `ΔG` (`1e-3 → 1e-2`)** | `0.1793 → 0.1271` (`-29.1%`) | *(in JSON report)* | *(in JSON report)* |
| **AdaLN Sufficiency (`ε=1e-2`, `L0..L5`)** | `[0.125, 0.168, 0.199, 0.226, 0.200, 0.096]` (`Σ=1.014`) | `[0.133, 0.171, 0.203, 0.221, 0.190, 0.089]` (`Σ=1.006`) | `[0.113, 0.163, 0.195, 0.240, 0.214, 0.114]` (`Σ=1.039`) |
| **AdaLN Necessity (`ε=1e-2`, `L0..L5`)** | `[0.119, 0.165, 0.196, 0.223, 0.194, 0.093]` (`Σ=0.989`) | — | — |
| **Repeatability ICC (`50×3`) / Cross-scale ICC** | `0.99999999955 / .99999999976 / .99999999997` · `cs_ICC = 0.389` | — | — |

*(Regime-split blur drops, Residual/Affine Tuned-Lens `R²`, and non-oracle steering test-split gains are saved in `tworooms_stage2_{encoder,predictor}.json` and `artifacts/patching/tworooms_adaln_patch.json`.)*

### 2.2 Engineering & Parity Gates
- **Replay gates (`reproduce_tworooms.py`):** `max_ctx_pix_diff == 0`, `max_branch_pix_diff == 0`, `max_branch_qpos_diff < 1e-12`, `max_branch_qvel_diff < 1e-12`, `max_resp_rel_diff < 0.01`.
- **Zero-trace & Gram positivity:** All `500` accepted anchors satisfy `tr(G_env_emb) > 1e-6`, `tr(G_env_pix) > 1e-12`, `tr(G_mod_emb) > 1e-12` across all scales; skipped anchors logged in `meta.excluded_zero_trace` (`2/502` [`0.4%`]).
- **Stratification audit:** `wall_contact=247/500`, `free_space=253/500`, `doorway_zone=223/500`, `crossed_door=20/500`, `branch_flip=[0, 4, 11]`.
- **Encoder parity (`stage2_localize_encoder_tworooms.py`):** `max_ctx_pix_diff == 0`, `median DG@1e-2 < 1e-2`, outlier count `<= max(5, 2% * N)`. *(Verified: median `9.68e-07`, max `1.21e-05`, `0/500` outliers.)*
- **Predictor & AdaLN parity:** `max_out_proj_DG_diff < 1e-3` *(verified `1.72e-04`)*, `max_full_model_DG_diff < 1e-3` *(verified `2.18e-04`)*.
- **Visual parity (`eval_tworooms_cem.py`):** `render_target_false` (`0.058/255` MAE, `emb MSE = 0.015849`) beats `render_target_true` (`1.067/255`, `0.033989`).
- **Rollout sanity check:** `emb_mean ≈ 0` (`-0.0255`), `emb_std ≈ 1` (`1.0287`), `mse_1step_true << mse_1step_zero < mse_1step_copy` (`0.0836 << 1.3031` vs `copy 1.1858`), `mse_5step_true << mse_5step_zero` (`0.2259 << 1.5529`, `copy 1.4945`).
- **Hard structural invariants (`tests/test_tworooms_analysis.py`):** `repeat_ICC > 0.99`, `paired_model_minus_shuffle` 95% CI upper bound `< 0`, `wape_env_pct <= wape_model_pct`, strict trace positivity (`> 1e-6`), and `LeWMAdapter` parity `D_G < 1e-4`.

---

## 3. Reusable End-to-End Checklist (Two-Rooms Pipeline)

### Phase A — Environment, Assessment & Checkpoint
- [ ] Python 3.10 venv with CUDA PyTorch, `stable-worldmodel`, and the [pinned WorldModelLens dependency](../requirements.txt).
- [ ] On Linux/Colab, set `export SDL_VIDEODRIVER=dummy`.
- [ ] Run `python scripts/assess_tworooms.py --download-ckpt` to download `./lewm-tworooms` (`18,034,478` params) and confirm schema, geometry, `render_target=0`, and `EPS_GRID`.

### Phase B — Dataset Preparation & Sanity Check
- [ ] Run `python scripts/prepare_dataset_tworooms.py --eval-episodes 100` **before** running `eval_tworooms_cem.py` or `reproduce_tworooms.py` (otherwise they fall back to synthetic episodes).
- [ ] Confirm `fixed_door_geometry = True`, terminal actions masked to `NaN`, and `tworooms_action_stats.json` records `910,809` valid steps (`mean=[0.00309, -0.05298]`, `std=[0.86755, 0.86864]`).

### Phase C — Code-Path Quick Check (Before Full `N=500`)
- [ ] Run `python tests/test_tworooms_analysis.py -v` (unit tests pass).
- [ ] Run `--quick` suite: `eval_tworooms_cem.py`, `reproduce_tworooms.py`, `stage2_localize_encoder_tworooms.py`, `stage2_localize_predictor_tworooms.py`, `stage2_adaln_patching_tworooms.py`, `render_stage2_tworooms_plots.py`. The Stage 2 analysis scripts also require `--trust-config` in quick mode.
- [ ] Confirm `tworooms_expert_eval100.h5` is the **real** exported dataset (no `[Dataset] WARNING: Collecting fallback...` line), `render_target_false` wins visual parity, and `wall_contact` / `free_space` are balanced (`14/30` vs `16/30`).

### Phase D — Full `N=500` Stage 2 Suite
- [ ] `python scripts/eval_tworooms_cem.py --num-eval 50 --chunk-size 20 --out-json artifacts/tworooms_cem_eval.json` (~2 min) → verify **`94.0%` (`47/50`)**.
- [ ] `python scripts/reproduce_tworooms.py` (~12 min) → verify replay `0`, `repeat_ICC > 0.99`, `skip0 = 2/502`, and balanced regimes (`247` / `253`).
- [ ] `python scripts/stage2_localize_encoder_tworooms.py --trust-config` (~3 min) → verify `0/500` `enc.proj` outliers and `L7–L9` patch jump.
- [ ] `python scripts/stage2_localize_predictor_tworooms.py --trust-config` (~1s forward) → verify `max_out_proj_DG_diff < 1e-3` and clean gain/signed-alignment curves.
- [ ] `python scripts/stage2_adaln_patching_tworooms.py --trust-config` (~16 min) → verify `max_full_model_DG_diff < 1e-3` and additive sum `~1.0` (`L3–L4` peak).
- [ ] `python scripts/render_stage2_tworooms_plots.py` → inspect all 6 PNGs (`16_`–`21_`) for axis scaling and legend overlap.
- [ ] Run the test suite. Checkpoint-dependent tests require explicit authorisation of the reviewed checkpoint directory.
  ```bash
  ICWM_TRUSTED_LEWM_DIR="$PWD/lewm-tworooms" python tests/test_tworooms_analysis.py -v
  ```
  Confirm that `test_tworooms_bank_and_invariants` passes without being skipped. This requires the trusted checkpoint and the full counterfactual bank.

### Phase E — Provenance & Archiving
- [ ] Confirm `ckpt_sha256`, `worldmodellens_git_sha`, `torch_version`, `eps_grid`, `branch_sampling_note`, and `excluded_zero_trace` are recorded in JSON reports.
- [ ] Back up `artifacts/` (`banks/*.npz`, `caches/*.npz`, JSON reports) and `our_Research_viz_res/16_*`–`21_*` off ephemeral Colab storage.
- [ ] Record appendix caveats: `87.2%` saturated dataset actions (real context + interior `U(-0.99, 0.99)²` branch actions); `uint8` Gaussian-dot rounding amplification at `ε <= 1e-3`; `2/502` zero-trace skips.

---

## 4. Key Engineering Quirks Solved & Pitfalls to Remember

### 1. `87.2%` Saturated Actions in `fracapuano/lewm-tworooms`
- **Symptom:** Only **2** out of `57,551` rows in Shard 0 form a 15-step window whose last 5 actions all lie inside `[-0.99, 0.99]`.
- **Fix:** Keep **real** dataset `init_state` and 10-step `ctx_actions`, and sample interior unclipped 5-step branch actions `U(-0.989999, 0.989999)²`, normalized by the **full-dataset** `action_mean` / `action_std`. Verified accurate on interior actions (`D_G = 0.056`, `θ₁ = 2.3°`, `gain = 1.009`, `WAPE = 6.32%` at `ε=1e-2`).

### 2. `uint8` Quantization of the Smooth Gaussian Dot Drives `tr_emb` Inflation at Tiny `ε`
- **Observed:** `TwoRoomEnv._render_frame` returns `torch.uint8` via `_gaussian_dot` (`DOT_STD = 7.0`) + `_alpha_blend`. Even `ε=1e-4` flips `±1` uint8 level, inflating `tr_emb` **`200×`** (`1,376` at `ε=1e-2` → `273,284` at `ε=1e-4`) and dropping `gain = sqrt(tr_mod/tr_env)` from `0.999 → 0.068`.
- **Impact:** Unlike Push-T's zero-motion rasterization collapse, Two-Rooms has `0%` zero-trace down to `1e-4`, so `EPS_GRID = (1e-3, 3e-3, 1e-2)` matches Reacher & Cube directly while cleanly capturing this quantization-to-smooth transition (`blur(σ=1 px)` cuts overall `ΔG` by `-29.1%`).

### 3. `render_target=False` Matches Training (And Missing Dataset Triggers Synthetic Fallback)
- **Visual flag:** Like OGBench Cube (and opposite Push-T), LeWM Two-Rooms was trained with **`render_target = 0`**. Always set both `render_target_flag = False` and `variation_space["rendering"]["render_target"].set_value(0)`.
- **Fallback gotcha:** Always run `prepare_dataset_tworooms.py` before `eval_tworooms_cem.py --quick`; otherwise `eval_tworooms_cem.py` silently creates a 20-episode random `tworooms_expert_eval100.h5` that must be deleted/overwritten before running the real benchmark.

### 4. High Wall-Contact Condition Number (`κ_env` / `κ_model`) Is True Physics
- **Observed:** Against walls (`n=247`), clamping removes the wall-normal degree of freedom, raising `κ_env` from `2.5 → 7.1` (and up to `500,000` when flush on a wall) while the smooth predictor amplifies eccentricity to **`κ_model = 16.2`** (`2.3×`). Free-Space stays cleanly isotropic (`κ_env = 2.5`, `κ_model = 2.3`).

### 5. Harmless Console Noise (Safe to Ignore)
- `ale-py not found` (Atari envs unused), Gymnasium `Box float32` casting warnings, `obs expecting numpy array, actual torch.Tensor`, and `passive_env_checker` shared-`info` warnings on `swm/TwoRoom-v1`.

---

## 5. Stage 3 Handoff Summary (All 4 Environments Complete!)

Verified baseline & circuit targets entering closed-loop CEM interventions:
- **Two-Rooms (`N=500`, `d_a=2`):** Baseline CEM **`94.0%` (`47/50`)**; AdaLN additive integrator (`Σ suff = 1.014`, `Σ nec = 0.989`) peaking at **`L3–L4` (`42.6%`; Wall-Contact `L3=0.240, L4=0.214`)** vs. low-impact `L0, L5`. At `ε=1e-3`, `Oracle WAPE = 18.1%` nearly matches the `Env` floor (`17.4%`).
- **Reacher (`N=458`, `d_a=2`):** Baseline CEM `80.0%` (`40/50`); AdaLN additive integrator (`Σ suff = 1.013`) peaking at **`L3–L4` (`44.3%`)** vs. low-impact `L0, L5`.
- **Push-T (`N=500`, `d_a=2`):** Baseline CEM **`82.0%` (`41/50`)**; AdaLN additive integrator (`Σ suff = 1.085`, `Σ nec = 0.947`) peaking at **`L4–L5` (`43.3%`; Contact `L4=0.277, L5=0.217`)** vs. low-impact `L0, L1`.
- **OGBench Cube (`N=500`, `d_a=5`):** Baseline CEM `65.0%` (`13/20`); AdaLN additive integrator (`Σ suff = 1.064`) peaking at **`L1–L2` (`47.5%`)** vs. low-impact `L4, L5`.
