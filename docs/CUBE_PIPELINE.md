# OGBench Cube (`swm/OGBCube-v0`) Pipeline — Design, Checklist & Engineering Guide

Reference guide for reproducing `arXiv:2610.31716` (Tables 1–6 & Appendices A/C/D) and running Stage 2 mechanistic localization (`Extensions 1–4`) on frozen action-conditioned LeWM checkpoints (`quentinll/lewm-cube`).

> **Companion docs:** `docs/RESEARCH.md` (equations & roadmap) · `README.md` (Reacher Stage 0/1 summary)

---

## 1. Overall Design Decisions

### 1.1 Dataset & Storage Strategy (Colab / Disk-Constrained Friendly)
- **Source:** Use the columnar Lance/Parquet release (`fracapuano/lewm-cube`, `10,000` episodes, `2,010,000` steps) instead of downloading the `46.2 GB` compressed / `102 GB` extracted `quentinll/lewm-cube` HDF5.
- **Two-tier slim artifact split** (`scripts/prepare_dataset_cube.py`):
  1. `artifacts/datasets/cube_single_expert_states.h5` (~`498 MB`): **all 10,000 episodes, zero images** (`ep_len`, `ep_offset`, `action`, `qpos`, `qvel`) via HTTP column projection on Parquet shards. Used by `reproduce_cube_2610.py` and full-dataset action stats.
  2. `artifacts/datasets/cube_action_stats.json`: exact full-dataset `StandardScaler` statistics (`2,000,000` valid non-terminal action steps; terminal steps masked to `NaN`).
  3. `artifacts/datasets/cube_single_expert_eval100.h5` (~`957 MB`): **first 100 episodes with decoded RGB frames** plus `target_pos` / `target_quat` (extracted from MuJoCo joint `object_joint_0`). Used exclusively for `eval_cube_cem.py` and Stage 3 closed-loop CEM.
- **Why JPEG-encoded eval frames are safe here:**
  - `reproduce_cube_2610.py` and all `stage2_*.py` scripts **never read dataset images**—every context and counterfactual frame is rendered live in MuJoCo.
  - On `eval100.h5`, decoded JPEG frames match marker-hidden live MuJoCo renders closely (`emb MSE ≈ 8.1e-4`, `4.3×` smaller than 1-step prediction error `3.5e-3`). Always re-check this invariant when switching checkpoints or datasets.

### 1.2 Simulator Replay & Visual Parity Contract
- **Physical restoration:** Each anchor resets via `env.reset(seed=0)`, restores `(init_qpos, init_qvel)`, executes 10 recorded context actions live, and captures a full native `mujoco.MjData` snapshot (`mj_copyData`) at step 10 (`snap10`). All counterfactual branches restore `snap10` with **no intervening `mj_forward`**.
- **Bank persistence for downstream scripts:** Because `swm/OGBCube-v0`'s `reset()` drops `seed`, the `.npz` bank stores `mocap_pos10`, `mocap_quat10`, and `ctrl10` alongside `qpos10`/`qvel10` so `stage2_localize_encoder_cube.py` reproduces step-10 renders verbatim.
- **Visual marker invariance:** Training frames in `lewm-cube` datasets do **not** show the translucent target-cube marker (`rgba[3] = 0.0`). Visually hide target markers (`rgba[3] = 0.0` / `_visualize_info = False`) during **both** offline reproduction and closed-loop CEM evaluation, while keeping `mocap_pos`/`mocap_quat` intact for `CubeEnv._compute_successes()`.
- **Mixed-DOF physical metric (App. D.1):** Scale translational DOFs (slide + freejoint linear tangent) by `0.1 m` and rotational DOFs (hinge/ball + freejoint angular tangent) by `1.0 rad`, normalized by `1/sqrt(nv)`.

### 1.3 Mechanistic Analysis & Control Architecture
- **Shared adapter contract:** All encoder/predictor hooks, Logit-Lens projections, and AdaLN patching go through `world_model_lens.backends.LeWMAdapter` (zero duplicated forward logic across scripts).
- **Zero-retraining lens controls:** Evaluate intermediate predictor blocks with:
  1. Raw hidden-state Gram (intrinsic geometry, readout-free),
  2. Logit-Lens (frozen `pred.norm` + `pred.out_proj`),
  3. Affine Tuned-Lens (`W_l h + b_l`, ridge-regularized, fit on disjoint 50% training episodes),
  4. Residual Tuned-Lens (`logit_lens(h + W_l h + b_l)`, zero-initialized, fit on disjoint 50% training episodes) to rule out nonlinear-projector basis artifacts.
- **Non-oracle steering discipline:** Any calibration-split AdaLN gate scale `η` is selected strictly on the 50% episode-disjoint training split and reported strictly on the held-out 50% test episodes.
- **Closed-loop CEM scalability:** Run multi-episode MuJoCo+EGL Cube CEM evaluations in **chunks of 10–20 environments** and merge per-episode results rather than spawning 50 simultaneous EGL render contexts in one `swm.World`.

### 1.4 Artifacts Produced
| Artifact | Role | Tracked in Git? |
|---|---|---|
| `artifacts/datasets/cube_single_expert_states.h5` | Full 10k-ep non-image state bank | No (regenerable) |
| `artifacts/datasets/cube_single_expert_eval100.h5` | 100-ep CEM eval bank (`pixels`, `target_pos`, `target_quat`) | No (regenerable) |
| `artifacts/datasets/cube_action_stats.json` | Full-dataset action mean/std | Optional / small |
| `artifacts/banks/cube_anchors_v1.npz` | Shared `N=500` counterfactual bank (`mocap/ctrl` included) | No (regenerable) |
| `artifacts/caches/cube_{enc,pred}_layers.npz` | Per-layer Jacobians & Grams | No (regenerable) |
| `artifacts/cube_2610_repro_n500.json` | Baseline tables, repeatability, CIs, Table 6 & provenance | Yes |
| `artifacts/cube_stage2_{encoder,predictor}.json` | Ext. 1–3 summaries, blur check, lens controls | Yes |
| `artifacts/patching/cube_adaln_patch.json` | Ext. 4 necessity/sufficiency/prefix/suffix & steering | Yes |
| `artifacts/cube_cem_eval*.json` | Baseline closed-loop Cube CEM success & rollout checks | Yes |
| `our_Research_viz_res/05_*`–`09_*` (`.png` + `.pdf`) | Publication figures (overview, baseline, Ext. 1–4) | Yes |

---

## 2. Reference Targets & Verification Gates

### 2.1 `arXiv:2610.31716` Parity Targets (`N=500`, `d_a=5`, `ε ∈ {1e-3, 3e-3, 1e-2}`)
| Metric | `arXiv:2610.31716` Target | Verified Reference (`N=500`) | Acceptance Guidance |
|---|---|---|---|
| `D_G` (`ε=1e-3`) | `0.508` `[0.487, 0.529]` | `0.504` `[0.483, 0.520]` | Within `±0.06` (`test_cube_analysis.py`) |
| `θ₁` (`ε=1e-3`) | `41.52°` | `41.28°` `[38.8°, 44.2°]` | Within `±6°` |
| `Top-2` (`ε=1e-3`) | `40.27°` | `39.01°` `[36.5°, 42.1°]` | Within `±6°` |
| `D_G` / `θ₁` (`ε=1e-2`) | `0.271` / `20.96°` | `0.267` / `21.55°` | Within `±0.05` / `±5°` |
| `κ_env` / `κ_model` (`ε=1e-3`) | `2.84e3` / `1.07e4` | `2.26e3` / `1.08e4` | Same order; `model >> env` |
| `Gain ratio` (`ε=1e-3`) | `~0.50` | `0.466` | Within `±0.15` |
| `Model WAPE` / `Oracle` (`ε=1e-3`) | `56.4%` / `32.3%` | `55.1%` / `31.6%` | Within `±6 pts` |
| `Env` / `Iso` / `One-sided` WAPE (`ε=1e-3`) | `28.0%` / `38.2%` / `43.0%` | `28.3%` / `37.3%` / `42.6%` | Close tracking |
| `Paired model − shuffle` (`ε=1e-3`) | `-0.059` `[-0.074, -0.029]` | `-0.065` `[-0.081, -0.046]` | CI strictly `< 0` |
| **Table 6** Pose / Pose+Vel / Pix (`1e-3→1e-2`) | `0.027` / `0.0266` / `0.0808` | `0.0278` / `0.0259` / `0.0840` | Close match |
| **Table 6** Env Emb / Model rot | `0.485` (`39.0°`) / `~0.01°` | `0.499` (`40.0°`) / `0.0098°` | Close match |
| Pixel WAPE / Pose WAPE (`ε=1e-3`) | `14.83%` / `<0.04%` | `14.83%` / `0.044%` | Close match |
| Repeatability ICC (50×3) | `1.000` | `0.99982 / 0.99994 / 0.99997` | `> 0.99` |
| Cross-scale ICC (`D_G`) | `0.220` | `0.223` | Close match |

### 2.2 Engineering & Parity Gates
- **Replay gates (`reproduce_cube_2610.py`):** `max_ctx_pix_diff <= 1`, `max_branch_pix_diff <= 1`, `max_branch_qpos_diff < 1e-12`, `max_branch_qvel_diff < 1e-12`, `max_resp_rel_diff (vs ||z||) < 0.01`.
- **Encoder parity (`stage2_localize_encoder_cube.py`):** `max_ctx_pix_diff <= 1`, `median DG@1e-2 < 1e-2`, outlier count (`DG@1e-2 >= 5e-2`) `<= max(5, 2% * N)`.
- **Predictor & AdaLN parity:** `max_out_proj_DG_diff < 1e-3`, `max_full_model_DG_diff < 1e-3`.
- **CEM rollout sanity check:** `emb_mean ≈ 0`, `emb_std ≈ 1`, `mse_1step_true << mse_1step_zero < mse_1step_copy`, `mse_5step_true << mse_5step_zero < mse_5step_copy`.
- **Dataset-vs-live visual parity:** `emb MSE` between stored eval frames and marker-hidden live MuJoCo renders `<< mse_1step_true` (e.g., `< 1e-3`).
- **Automated test suite:** `python tests/test_cube_analysis.py -v` passes all non-skipped tests.

---

## 3. Reusable End-to-End Checklist (OGBench Cube Pipeline)

### Phase A — Environment & Checkpoint
- [ ] Python 3.10 venv with CUDA PyTorch, `mujoco==3.11.0`, `dm-control==1.0.44`, `ogbench==1.2.1`.
- [ ] Verify the installed WorldModelLens revision.
- [ ] Optionally run the upstream adapter validation suite.
- [ ] On Linux/Colab, verify `MUJOCO_GL=egl` initializes cleanly. On Windows, leave `MUJOCO_GL` unset.
- [ ] Frozen checkpoint downloaded to `./lewm-cube` (`config.json` + `weights.pt`, `18,034,628` params).
- [ ] Confirm `scripts/render_stage2_cube_plots.py` has no leftover notebook magic lines (`%%writefile`).

#### Reproducible Cube setup (Linux, CUDA 13.0)

An optional dependency lockfile is provided for the Cube reproduction
environment, tested with Python 3.10, PyTorch 2.14.1+cu130 and an
NVIDIA RTX 4090.

From the repository root, create a fresh virtual environment and install
the locked dependencies:

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate

uv pip install --torch-backend=cu130 -r requirements-cube-cu130.txt
uv pip check
```

#### Verify the WorldModelLens installation

WorldModelLens is installed directly from GitHub at the revision pinned
in `requirements.txt`. Verify the installed revision and adapter source:

```bash
python -I - <<'PY'
import inspect
import json
from importlib.metadata import distribution

from world_model_lens.backends import LeWMAdapter

dist = distribution("world-model-lens")
metadata = json.loads(dist.read_text("direct_url.json"))

print("WorldModelLens:", dist.version)
print("Adapter source:", inspect.getfile(LeWMAdapter))
print("Git commit:", metadata["vcs_info"]["commit_id"])
PY
```

The Git commit must match the revision specified in `requirements.txt`. The adapter source should resolve inside the active virtual environment's `site-packages` directory.

#### Configure rendering and prepare the Cube checkpoint

For headless MuJoCo rendering on Linux:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

Download and verify the frozen Cube checkpoint:

```bash
python scripts/prepare_checkpoint_cube.py
```

The script downloads `config.json` and `weights.pt` from a pinned revision of `quentinll/lewm-cube`, validates the model configuration and verifies the weights against the published SHA-256 checksum.
Verified files are reused on subsequent runs, including offline.

Run the checkpoint preparation tests without network access:

```bash
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p test_prepare_checkpoint_cube.py -v
```

#### Optional WorldModelLens adapter validation

The upstream test suite requires a checkout of WorldModelLens at the
same revision as the installed dependency. An editable installation
is unnecessary.

For a fresh checkout, run the following from the ICWM repository root.

```bash
revision=$(sed -n 's/^world-model-lens @ .*@//p' requirements.txt)

git clone https://github.com/Bhavith-Chandra/WorldModelLens.git
git -C WorldModelLens switch --detach "$revision"
```

After preparing the frozen Cube checkpoint and reviewing its
`config.json`, including nested Hydra targets, run:

```bash
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
HF_HUB_OFFLINE=1 \
LEWM_CKPT_DIR="$PWD/lewm-cube" \
python -I WorldModelLens/tests/test_lewm_adapter.py -v
```

The pinned revision should pass all 11 tests without skips:

- 10 synthetic adapter unit tests.
- 1 real checkpoint integration test covering hooks and patching parity.

These checks validate adapter behaviour against the native LeWM model.
Closed-loop planning performance requires separate evaluation.

#### Regenerating the lockfile

The lockfile extends the shared project dependencies through
`requirements-cube.in`. To regenerate it after dependency changes:

```bash
uv pip compile requirements-cube.in --torch-backend=cu130 --output-file requirements-cube-cu130.txt
```

For other CUDA versions or platforms, adapt the PyTorch backend and resolve the dependencies for the target environment.

### Phase B — Dataset Preparation & Sanity Check
- [ ] Run `python scripts/prepare_dataset_cube.py --eval-episodes 100`.
- [ ] Confirm `n_eps=10000`, `total_steps=2,010,000`, terminal actions masked to `NaN` (`frac_nan=1.000`).
- [ ] Confirm `cube_single_expert_eval100.h5` contains `action`, `qpos` (21-d), `qvel` (20-d), `pixels` (224×224×3 uint8), `target_pos` (3-d), and `target_quat` (4-d).
- [ ] Verify dataset-frame vs. marker-hidden live MuJoCo render `emb MSE` is negligible (`< 1e-3`, not `~1.0`).

### Phase C — Code-Path Smoke / Quick Check (Before Full `N=500`)
- [ ] Run `python scripts/reproduce_cube_2610.py --quick` (`N=30`, ~90s): confirm `qpos`/`qvel` branch diff `== 0.0`, `repeat_ICC > 0.99`, and `D_G`/`WAPE` in the ballpark of Section 2.1 targets.
- [ ] Run `eval_cube_cem.py` on `10–20` episodes with full planner budget (`eval_budget=50`, `cem_samples=300`, `cem_steps=30`, `cem_topk=30`): confirm `Inferred callables` includes **both** `set_target_pos` (before `set_state`) and `set_state`, rollout MSE checks pass, and success rate is healthy (`~60–75%`).

### Phase D — Full `N=500` Stage 2 Suite
- [ ] `python scripts/reproduce_cube_2610.py` (~24 min) → verify replay gates, `repeat_ICC`, and Table 1–6 parity.
- [ ] `python scripts/stage2_localize_encoder_cube.py --trust-config` (~13 min) → verify `median DG@1e-2 < 1e-2` and low/zero outliers.
- [ ] `python scripts/stage2_localize_predictor_cube.py --trust-config` (~1 min) → verify `max_out_proj_DG_diff < 1e-3`, `RS R²` high (`> 0.89`), and `pred.out_proj` `κ` behavior logged.
- [ ] `python scripts/stage2_adaln_patching_cube.py --trust-config` (~9 min) → verify `max_full_model_DG_diff < 1e-3`, steering `eta` optimum is **not** clipped at the grid boundary (unless explicitly noted).
- [ ] `python scripts/render_stage2_cube_plots.py` → inspect all 5 PNGs (`05_`–`09_`) for axis scaling, readable log ticks, and label collisions.
- [ ] Run the test suite. Checkpoint-dependent tests require explicit authorisation of the reviewed checkpoint directory.
  ```bash
  ICWM_TRUSTED_LEWM_DIR="$PWD/lewm-cube" python tests/test_cube_analysis.py -v
  ```
  Confirm that `test_cube_bank_and_2610_parity` passes without being skipped. This requires the trusted checkpoint and the full counterfactual bank.

### Phase E — Provenance & Archiving
- [ ] Confirm `ckpt_sha256`, `worldmodellens_git_sha`, `mujoco_version`, `torch_version`, and `eps_grid` are recorded in all JSON reports.
- [ ] Copy/back up `artifacts/` (especially `banks/*.npz`, `caches/*.npz`, and JSON reports) and `our_Research_viz_res/` off ephemeral Colab storage.
- [ ] Keep appendix notes for known benign caveats (1-level EGL rounding vs strict coordinate-response denominator; single-anchor `max_arch_qvel_drift` outlier; minor `0.0008` JPEG MSE if applicable).

---

## 4. Key Engineering Quirks Solved & Pitfalls to Remember

### 1. Translucent Target-Cube Marker Causes Massive OOD Shift (`emb MSE ≈ 1.13`)
- **Symptom:** Systematic bias in every embedding-dependent metric (`D_G` inflated `~+0.09`, `WAPE` inflated `~+15 pts`, `κ_model` depressed `~3.5×`) **and** `0%` CEM planning success—even though pixel MAE is only `0.18/255`!
- **Cause:** `CubeEnv` renders a faint translucent target cube marker (`rgba[3] = 0.2`) at `mocap_pos` by default, whereas `lewm-cube` was trained without that marker (`rgba[3] = 0.0`).
- **Fix:** Always zero `geom.rgba[3]` on `_cube_target_geom_ids_list` (via `hide_target_markers(env_unwrapped)` inside `render_cube_rgb` for offline scripts, and setting `_visualize_info = False` + `rgba[3] = 0.0` on every eval env in CEM scripts). Never move `mocap_pos` off-table during CEM, because `_compute_successes()` checks cube pose against `mocap_pos`.
- **Takeaway for future envs (e.g., Push-T, new checkpoints):** Before trusting any offline Jacobian or CEM run, always run a 3-frame `dataset_frame vs live_render` `emb MSE` check!

### 2. `stable_worldmodel` `_extract_init_goal` Skips `goal*` Columns
- **Symptom:** `TypeError: CubeEnv.set_target_pos() missing 1 required positional argument: 'target_pos'` even when `goal_target_pos` exists in the HDF5.
- **Cause:** `World._evaluate_from_dataset` calls `_extract_init_goal`, which explicitly ignores any dataset column starting with `'goal'`, and automatically prefixes every other column `k` at the goal step as `goal_<k>`.
- **Fix:** Store non-prefixed columns `target_pos` and `target_quat` in the HDF5, then reference `"goal_target_pos"` and `"goal_target_quat"` in `callables`. Pass literal constants (like `cube_id=0`) using `{"value": 0, "in_dataset": False}`. Place `set_target_pos` **before** `set_state` so `set_state`'s internal `mj_forward` syncs `mocap_pos`/`mocap_quat` before the first render.

### 3. Re-Fetch `MjData` Handles *After* `env.reset()`
- **Symptom:** Spurious large `k=0` state mismatches right after `set_cube_state(qpos, qvel)` in ad-hoc diagnostics.
- **Cause:** Holding a `mj_data` reference grabbed before `env.reset()` can point to stale/reset data.
- **Fix:** Always call `mj_model, mj_data = get_mujoco_handles(env_unwrapped)` *after* `env.reset()`. Also note `CubeEnv.set_state` only writes `qpos`/`qvel`; `set_control` computes PD targets purely from `site_xpos`, `site_xmat`, `qpos`, and IK (so stale `ctrl`/`mocap_pos` do not break physics stepping, though `float32` input quantization causes a tiny `~7e-4` median settling drift over 10 prefix steps).

### 4. MuJoCo EGL 1-Level RGB Rounding & Gate Design
- **Observed:** On MuJoCo 3.11 + EGL, identical restored states occasionally differ by `±1` RGB level (`max_ctx_pix_diff = 1`, `max_branch_pix_diff = 1`) while physics is bit-exact (`qpos/qvel diff = 0.0`).
- **Downstream effects:**
  - Strict App. D.4 coordinate-response ratio (`||z_rep - z|| / median_coord_resp`) appears large on near-null DOFs at `ε=1e-3` (e.g., `417/500 > 1%`), even though `||z_rep - z|| / ||z|| = 2.98e-4` and `repeat_ICC = 0.99982`. Log both denominators rather than aborting on the strict one.
  - Cross-run `enc.proj` parity checks should assert on **median + outlier count** (`median DG@1e-2 < 1e-2`, outliers `<= max(5, 2% * N)`), not a single-anchor hard assert that can kill a 13-minute run on one EGL pixel flip.

### 5. Occasional Contact-Spike Drift Against Archived `qvel10`
- **Observed:** `median_arch_qvel_drift` is tiny (`~7.3e-4`), while `max_arch_qvel_drift` can spike (`~2.5`) on an isolated anchor over the 10-step prefix due to `float32` + contact solver sensitivity. Live counterfactual branching from `snap10` remains exact (`0.0`). Report both median and max in Appendix provenance.

### 6. Large Vectorized `num_envs=50` Cube CEM Runs Can Silently Interrupt on Colab
- **Symptom:** `num_eval=50` stops during the first silent solve (~`90–100s`), whereas `num_eval=20` completes cleanly (`~74s`, `3.7s/ep`).
- **Fix for Stage 3:** Always evaluate the locked 50-episode Cube set in **chunks of `10` or `20`** environments and aggregate `episode_successes` into the 50-episode JSON report.

### 7. Sample Size & Grid Range Notes for Stage 2/3 Scripts
- **Tuned-Lens overfitting on small `N`:** Fitting a full `192×192` residual lens on `--quick` (`N_train=15`) overfits heavily; only trust Tuned-Lens controls on full `N=500` (`N_train=250`, where `RS R² = 0.896–0.996`).
- **Steering `η` grid boundary:** On Cube at `ε=1e-3`, `all_layers` peaks around `η=2.25` and `peak_layer_L1` reaches `η=4.5`. Always check whether optimal `η` sits at a grid edge and widen the grid if needed.
- **Notebook magics in scripts:** Remove `# @title` / `%%writefile` lines before executing any script via `python scripts/...`.

### 8. Harmless Console Noise (Safe to Ignore)
- `Exception ignored in: <function Renderer.__del__>` / `AttributeError: 'NoneType' object has no attribute 'eglGetCurrentContext'` — runs during Python interpreter teardown *after* `world.close()` and file saves.
- `ale-py not found` (Atari envs unused), `HF_TOKEN` unauthenticated rate-limit warning, and Gymnasium `Box float32` / `render_mode` / `Casting input x` warnings.

---

## 5. Stage 3 Handoff Summary (Ready to Start)

Verified baseline & circuit targets entering closed-loop CEM interventions:
- **Reacher (`N=458`, `d_a=2`):** Baseline CEM `80.0%` (`40/50`); AdaLN additive integrator (`Σ suff = 1.013`) peaking at **`L3–L4` (`44.3%`)** vs low-impact **`L0, L5`**.
- **OGBench Cube (`N=500`, `d_a=5`):** Baseline CEM `65.0%` (`13/20`, `70.0%` on 10-ep subset); AdaLN additive integrator (`Σ suff = 1.064`) peaking at **`L1–L2` (`47.5%`)** vs low-impact **`L4, L5`**; non-oracle steering candidates `η ∈ {1.2, 1.4}` (all/`L1`, safe at `ε=1e-2` where both WAPE and `D_G` improve) and `η=2.25` (all, `ε=1e-3` optimum).
- **Primary paper-ready polish item (non-blocking):** Small label-offset tweaks in `icwm/plots.py` for Figs `06` (`55.1%` / angle labels), `08` (Panel A/D text), and `09` (Panel D annotation box) prior to final camera-ready export.