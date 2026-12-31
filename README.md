# ICWM 2027 — Mechanistic Localization of Local Action Geometry in JEPA World Models

> **Repository:** [`https://github.com/Hindolch/icwm`](https://github.com/Hindolch/icwm)  
> **Anchor Paper:** Vasilev & Nayak (`arXiv:2610.31716`, *Does LeWorldModel Preserve Local Action Geometry?*, stored in [`papers/LocalActionGeometry_2610.31716.pdf`](papers/LocalActionGeometry_2610.31716.pdf))  
> **Model & Interpretability Stack:** Frozen [LeWM](https://github.com/lucas-maes/le-wm) checkpoints and [WorldModelLens](https://github.com/Bhavith-Chandra/WorldModelLens), pinned in `requirements.txt`.
> **Full Research Plan, Equations & 4-Person Team Split:** [`RESEARCH.md`](docs/RESEARCH.md)

---

## 1. Executive Summary — What Is Done & What We Have Found So Far

We have completed **Stage 0** (environment parity, frozen LeWM native CEM planning, exact `arXiv:2610.31716` reproduction on Reacher) and **Stage 1 / Gate 1** (all 4 mechanistic extensions + publication figures on Reacher, `N = 458` anchors, zero replay drift). Our LeWMAdapter contribution has been merged upstream in [WorldModelLens PR #88](https://github.com/Bhavith-Chandra/WorldModelLens/pull/88).

![Stage 1 Executive Dashboard](our_Research_viz_res/00_reacher_stage1_executive_dashboard.png)

### 1.1 Stage 0 — Baseline Reproduction Parity (DMC Reacher)

| Check | Reference Target (`2610.31716` / LeWM) | Our Reproduced Result | Status |
|---|---|---|---|
| **Native Frozen LeWM CEM Planning (50 eps, lossless HDF5)** | `~80–88%` success | **`80.0%` (40/50)** · 1-step MSE `0.0145`, 5-step MSE `0.0463` | **PASS** |
| **Snapshot Replay Audit (`N=458` anchors)** | `qpos/qvel < 1e-12`, exact pixels | `ctx_pix_diff = 0`, `branch_pix_diff = 0`, `qpos/qvel diff = 0.0` | **PASS** |
| **$\epsilon = 10^{-3}$:** $D_G$ / $\theta_1$ / $\kappa_{\text{env}}$ / $\kappa_{\text{mod}}$ / Model WAPE | `0.465` / `36.0°` / `4.49` / `4.50` / `33.2%` | **`0.4325`** `[0.406, 0.473]` / **`33.91°`** / `4.12` / `4.12` / **`32.5%`** (Env `16.2%`, Iso `24.2%`, Oracle `26.4%`) | **PASS** |
| **$\epsilon = 3\times 10^{-3}$:** $D_G$ / $\theta_1$ / Model WAPE | `0.308` / `20.7°` / `20.6%` | **`0.2711`** / **`18.47°`** / **`20.5%`** | **PASS** |
| **$\epsilon = 10^{-2}$:** $D_G$ / $\theta_1$ / Model WAPE | `0.141` / `8.9°` / `10.3%` | **`0.1381`** `[0.127, 0.147]` / **`8.49°`** / **`10.0%`** | **PASS** |
| **Table 6 Cross-Scale (`1e-3 → 1e-2`):** Pose / Pixels / Env Emb / Model Emb | `9.3e-7` / `0.113` / `0.433` / `~0.01°` | **`9.23e-7`** / **`0.1173`** / **`0.4150`** (`31.9°`) / **`7.96e-5`** (`0.004°`) | **PASS** |

---

### 1.2 Stage 1 — Four Headline Mechanistic Discoveries (Reacher, `N = 458`)

1. **Extension 1 — The `4×` Cross-Scale Jump Is NOT Patch-Boundary Noise; It Localizes to Late CLS Aggregation (`enc.blocks.9..11`) + `enc.proj`:**
   - **Patch tokens stay flat across all 12 ViT blocks:** Cross-scale $\Delta\tilde{G}(10^{-3}\to 10^{-2})$ is `0.1173` (`6.41°`) in RGB pixels, `0.1230` (`6.47°`) at `enc.patch_embed`, and only `0.1531` (`8.47°`) at `enc.norm [patches]`.
   - **Sharp late-CLS phase transition:** Inside the CLS token, `blocks.0..6` remain flat (`0.18–0.21`, `8°–10°`) and pixel-aligned (`D_G vs Model(1e-2) = 0.76–0.88`). Then across **`enc.blocks.9..11`**, cross-scale rotation explodes **`15.69° (L8) → 28.29° (L9) → 33.89° (L10) → 40.71° (L11)`** (`ΔG: 0.230 → 0.366`) at the exact layers translating pixels into physical pose (`D_G vs Model(1e-2)` drops `0.586 → 0.222`).
   - **SIGReg projector (`enc.proj`):** Adds the final step (`ΔG: 0.368 → 0.415`, **`κ` jumps `2.66 → 4.12`**) while snapping `D_G vs Model(1e-2)` to `0.1381`.
   - **True kinematics match:** `D_G(model, phys.pose) = 0.0656`—the frozen predictor learned clean, scale-invariant joint kinematics; the `ε=1e-3` gap is injected by the frozen encoder's late CLS + projector compression.
   - **Sub-pixel Gaussian blur (`σ = 1.0 px`) diagnostic:** Reduces `ΔG` from `0.415 → 0.350` (`31.9° → 25.3°`) and `D_G(1e-3)` from `0.4325 → 0.3780` (~16–20% sub-pixel quantization, ~80% learned late-CLS nonlinearity).

2. **Extensions 2 & 3 — Isotropic Action Encoder, Instant `L0` Pose Lock, Linear ODE-Like Gain Integration, Zero Sign Flips, and Matched `pred_proj` `κ` Jump:**
   - **`act.embed` is isotropic (`κ = 1.05`, `D_G(pose) = 0.361`)** — state-dependent local geometry is not in the action encoder.
   - **`pred.blocks.0` forms 72% of physical pose geometry in a single block:** `D_G(pose)` drops `0.361 → 0.100`, `D_G(1e-2)` drops `0.399 → 0.205` (`θ₁ = 11.73°` via Logit-Lens).
   - **Linear gain integration (Logit-Lens, `ε=1e-2`):** Gain climbs almost uniformly across all 6 blocks: `0.137 (L0) → 0.316 (L1) → 0.500 (L2) → 0.694 (L3) → 0.865 (L4) → 0.980 (L5)`. Directional alignment converges by `L1` (`Oracle-gain WAPE = 9.89%` vs final `8.65%`), while raw WAPE tracks gain (`86.4% → 9.97%`).
   - **Sign-blindness gap (Appendix B of `2610.31716`) closed:** Zero sign flips at any layer or scale—`cos_signed` climbs `+0.701 → +0.977` (`c1 = +0.9907`, `c2 = +0.9472` at `ε=1e-2`; `+0.8065` / `+0.9282` at `ε=1e-3`).
   - **Matched projector `κ` jump:** Raw predictor `κ` stays `2.27–2.76` through `L0..L5` + `pred.norm`, then jumps **`2.76 → 4.12`** inside `pred.out_proj` (`pred_proj` BN-MLP)—mirroring `enc.proj` (`2.66 → 4.12`).

3. **Extension 4 — Causal AdaLN Circuit Is a Near-Exact *Parallel Additive Integrator* Peaking at Mid-Late `L3–L4`:**
   - **Near-exact additive superposition:** Single-layer sufficiency norm fractions `||J_l|| / ||J_full||` are `L0: 0.127`, `L1: 0.147`, `L2: 0.174`, **`L3: 0.221`**, **`L4: 0.222`**, `L5: 0.123` (**sum = `1.013`**). Leave-one-out necessity losses (`1 - ||J_{-l}|| / ||J_full||`) match to `< 0.005` (`L0: 0.125`, `L1: 0.145`, `L2: 0.172`, **`L3: 0.218`**, **`L4: 0.220`**, `L5: 0.118`; **sum = `0.997`**).
   - **Every block writes in the same direction:** Single-layer sufficiency `cos_signed(J_l, J_full) = +0.972 to +0.994` (`c1 = +0.968 to +0.986` at `ε=1e-2`).
   - **Peak causal sensitivity at `L3–L4` (`44.3%`):** Clamping action input at `L3` or `L4` alone more than doubles `1e-2` WAPE (`9.97% → 23.2% / 23.9%`, vs `15.2%` for `L0`/`L5`).
   - **Non-oracle calibration-split AdaLN gate steering (50/50 disjoint episodes):** Improves held-out test `ε=1e-3` WAPE from `33.31% → 32.16%` (peak `L4` alone) and `31.81%` (all layers).

### 1.3 Honest Hypothesis Audit (What Held vs. What Surprised Us)

| Initial Hypothesis | Reacher Verdict | Impact on Next Experiments (Cube + CEM) |
|---|---|---|
| Encoder causes `4×` scale jump (patch edges or projector) | **Held & sharpened** — patch edges falsified; late CLS (`L9–L11`) + `enc.proj` confirmed | Check if Cube's `0.08 → 0.49` jump also localizes to late CLS (`L9–L11`) |
| Predictor aligns with true kinematics (`D_G` small) | **Strongly held** (`D_G(model, phys.pose) = 0.0656`) | Check `D_G(model, phys.pose)` on 5-D Cube |
| Mid-layers might beat final layer before readout degrades them | **Falsified on Reacher** (`L4 ≈ L5`), **BUT** found `1.5×` `κ` jump in `pred_proj` (`2.76 → 4.12`) | **High-priority Cube test:** does `pred_proj` or an AdaLN block cause Cube's `4×` `κ` blow-up (`2,840 → 10,700`)? |
| Sparse mid-layer AdaLN circuit | **Sharpened:** parallel additive integrator (`Σ = 1.01`) peaking at `L3–L4` (`44.3%`) | Test peak `L3/L4` vs low-impact `L0/L5` ablations in closed-loop CEM + check if Cube has the same additive structure |
| Non-oracle AdaLN gate steering improves WAPE | **Modest on Reacher** (`-1.5` pts, since Reacher gain is already `0.80–0.98`) | **Main test is Cube**, where `50%` gain under-reaction accounts for **24.1 pts** of WAPE! |

---

## 2. What Experiments Are Left (Actionable Next Steps)

### Priority 1 — WorldModelLens integration ✅
The `LeWMAdapter` contribution has been merged upstream. All teammates
install the same pinned revision through the shared project requirements.

### Priority 2 — Closed-Loop CEM Causal Verification on Reacher (`scripts/intervene_reacher_cem.py`)
- **Goal:** Close Section 4 of `2610.31716` by proving the localized `L3–L4` AdaLN circuit causally drives **closed-loop planning**, not just offline Jacobians.
- **Experiment:** Run 50 locked Reacher CEM episodes (`artifacts/datasets/reacher_random_eval.h5`) × 3 seeds using `adapter.adaln_intervention(...)`:
  1. Baseline (`no intervention`, `80%` reference).
  2. Single-layer & pair gate ablation (`gate=0`): **peak causal layers (`L3`, `L4`, `{L3, L4}`)** vs. **low-impact layers (`L0`, `L5`, `{L0, L5}`)**.
  3. Non-oracle calibration-split gate steering (`η` fit strictly on training episodes).
- **Output:** `artifacts/interventions/reacher_wape_cem.json` + CEM bar/trajectory figure in `our_Research_viz_res/`.

### Priority 3 — Stage 2: Scale Everything to OGBench Cube (`N = 500`, `d_a = 5`)
- **Checkpoint & Env:** Download frozen `quentinll/lewm-cube`, install `ogbench==1.2.1` alongside pinned `mujoco==3.11.0`.
- **Step 2A — Build Cube Bank & Reproduce `2610.31716` (`scripts/reproduce_cube_2610.py`):**
  - Implement Appendix D.4 replay verification gates (`qpos/qvel < 1e-12`, 1-level RGB & 1% response gates, exact held-out seed `20261021 + sample_id`).
  - **Pass criterion:** $\epsilon=10^{-3}$: $D_G \approx 0.508$, $\theta_1 \approx 41.5^\circ$, Top-2 $\approx 40.3^\circ$, $\kappa_{\text{env}} \approx 2.84\times 10^3$, $\kappa_{\text{model}} \approx 1.07\times 10^4$, Model WAPE $\approx 56.4\%$ (Oracle $\approx 32.3\%$); $\epsilon=10^{-2}$: $D_G \approx 0.271$, $\theta_1 \approx 21.0^\circ$.
  - Save `artifacts/banks/cube_anchors_v1.npz` + `artifacts/cube_2610_repro_n500.json`.
- **Step 2B — Run Extensions 1–4 on Cube:**
  - `stage2_localize_encoder_cube.py` → localize Cube's `0.08 → 0.49` (`39.0°`) encoder jump.
  - `stage2_localize_predictor_cube.py` → localize **where Cube's `4×` `κ` amplification and `50%` gain drop happen** + check signed alignment (`cos_signed`, `c1..c5`)!
  - `stage2_adaln_patching_cube.py` → necessity/sufficiency/prefix/suffix + **non-oracle calibration-split AdaLN gate steering** attacking Cube's 24.1-pt WAPE gain gap!

### Priority 4 — Stage 3: Cube Closed-Loop CEM, Controls & Paper Drafting
- Closed-loop Cube CEM (50 locked episodes × 3 seeds) under peak vs. non-peak AdaLN ablations & non-oracle gain steering.
- **Residual Tuned-Lens control:** Fit `pred_proj(norm(h + W_l h + b_l))` on disjoint training episodes (since linear `AffineTunedLens` underfit nonlinear `pred_proj` on Reacher).
- *(Optional stretch)* Push-T (`d_a=2`, contact-rich) or Sub-JEPA (`intcomp/sub-jepa`) cross-checkpoint comparison.
- Generate combined Reacher + Cube publication figures via `icwm.plots` and draft the 8-page ICWM 2027 paper.

---

## 3. Repository Layout

```text
ICWM/
├── README.md                          # Complete status, findings, setup & next steps
├──	requirements.txt				   # Pinned Python dependencies
├── docs/
│	├── RESEARCH.md                    # Full ICWM 2027 plan, equations, gates & 4-person split
│	└── AUDIT.md              	
├── icwm/                              # ICWM-specific analysis & plotting package
│   ├── __init__.py
│   ├── action_geometry.py             # Gram D_G, signed cosine, WAPE, Tuned-Lens, CounterfactualBank
│   └── plots.py                       # 5 publication figure builders (Reacher, Cube, Push-T)
├── scripts/
│   ├── eval_reacher_cem.py            # Frozen LeWM native CEM planning reproduction (80% / 50 eps)
│   ├── reproduce_reacher_2610.py      # arXiv:2610.31716 baseline reproduction + Reacher bank builder
│   ├── stage1_localize_encoder.py     # Extension 1: ViT-tiny encoder depth & blur scan
│   ├── stage1_localize_predictor.py   # Extensions 2 & 3: Predictor depth, Logit/Tuned-Lens & signed cosine
│   ├── stage1_adaln_patching.py       # Extension 4: AdaLN necessity/sufficiency/prefix/suffix & steering
│   └── render_stage1_plots.py         # Re-render all Stage 1 figures into our_Research_viz_res/
├── tests/
│   └── test_icwm_analysis.py          # Unit & bank-parity tests for icwm/ (7/7 passing)
├── artifacts/                         # Lightweight JSON result reports + provenance (tracked in git)
│   ├── reacher_cem_eval_50_lossless.json
│   ├── reacher_2610_repro_n458.json
│   ├── reacher_stage1_encoder.json
│   ├── reacher_stage1_predictor.json
│   └── patching/reacher_adaln_patch.json
│   # Gitignored (large regenerable binaries): artifacts/datasets/*.h5, banks/*.npz, caches/*.npz
├── our_Research_viz_res/              # All 5 publication figures (300 DPI PNG + vector PDF)
└── papers/                            # Anchor paper (LocalActionGeometry_2610.31716.pdf) & references
```

> **Note:** Virtual environments, model checkpoints and optional external source checkouts are intentionally excluded from version control.
> WorldModelLens is installed automatically through the project requirements.

---

## 4. Complete Teammate Setup Guide (Windows / Linux / macOS)

### Step 1 — Clone this repo & create a Python 3.10 environment
```bash
git clone https://github.com/Hindolch/icwm.git
cd icwm

# Create Python 3.10 venv (using uv — recommended; or python3.10 -m venv .venv)
uv venv --python 3.10 .venv

# Activate:
#   Windows PowerShell: .\.venv\Scripts\Activate.ps1
#   Linux / macOS:      source .venv/bin/activate
```

### Step 2 — Install dependencies

Git and uv are required for installation. WorldModelLens is installed directly from GitHub at the commit pinned in `requirements.txt`.

For the general project environment:

```bash
uv pip install -r requirements.txt
uv pip check
```

For the reproducible Cube environment (Linux, Python 3.10, CUDA 13.0), use the dedicated lockfile instead:

```bash
uv pip install --torch-backend=cu130 -r requirements-cube-cu130.txt
uv pip check
```

See the [Cube pipeline guide](docs/CUBE_PIPELINE.md) for detailed environment setup and checkpoint preparation.

### Step 3 — Verify WorldModelLens

Verify that the LeWM adapter is available:

```bash
python -c "from world_model_lens.backends import LeWMAdapter; print(LeWMAdapter)"
```

A separate WorldModelLens checkout is only required for running its upstream test suite or contributing to its development.

### Step 4 — Download frozen LeWM Reacher checkpoint
Download [`quentinll/lewm-reacher`](https://huggingface.co/quentinll/lewm-reacher) (`config.json` + `weights.pt`, ~72 MB) into `./lewm-reacher/`:
```bash
huggingface-cli download quentinll/lewm-reacher config.json weights.pt --local-dir ./lewm-reacher
```

> **Checkpoint security:** WorldModelLens uses Hydra to instantiate checkpoint configurations, which can execute Python code. Review the checkpoint's `config.json`, including nested Hydra targets, before passing `--trust-config`. Only use checkpoints from trusted sources.

### Step 5 — Verify ICWM unit tests & regenerate banks/results/figures
```bash
# Run ICWM analysis & plotting unit tests
python tests/test_icwm_analysis.py -v

# 1. Reproduce frozen LeWM CEM planning on 50 Reacher episodes (~6 min on 4GB GPU)
python scripts/eval_reacher_cem.py --num-eval 50 --out-json artifacts/reacher_cem_eval_50_lossless.json

# 2. Reproduce arXiv:2610.31716 on 458 Reacher anchors + build local bank (~5 min)
python scripts/reproduce_reacher_2610.py --num-anchors 458 --save-bank artifacts/banks/reacher_anchors_v1.npz

# Verify Reacher checkpoint parity using the reviewed checkpoint
ICWM_TRUSTED_LEWM_DIR="$PWD/lewm-reacher" python tests/test_reacher_analysis.py -v

# 3. Stage 1 / Extension 1: Encoder-depth scale-curvature & blur scan (~3 min)
python scripts/stage1_localize_encoder.py --trust-config

# 4. Stage 1 / Extensions 2 & 3: Predictor-depth & Signed Jacobian Alignment (~1 min)
python scripts/stage1_localize_predictor.py --trust-config

# 5. Stage 1 / Extension 4: Causal AdaLN action-path patching (~1 min)
python scripts/stage1_adaln_patching.py --trust-config

# 6. Re-render all 5 publication figures into our_Research_viz_res/ (~15 sec)
python scripts/render_stage1_plots.py
```

---

## 5. Saved Stage 1 Figures (`our_Research_viz_res/`)

| Figure | File | What It Shows |
|---|---|---|
| **Overview** | [`00_reacher_stage1_executive_dashboard.png`](our_Research_viz_res/00_reacher_stage1_executive_dashboard.png) | 4-panel executive summary across Encoder, Predictor, AdaLN Circuit & Projector `κ` |
| **Baseline** | [`01_reacher_baseline_reproduction_2610.png`](our_Research_viz_res/01_reacher_baseline_reproduction_2610.png) | Exact parity with `arXiv:2610.31716` Tables 1–3, null baselines, signed cosine & WAPE |
| **Ext. 1** | [`02_reacher_ext1_encoder_scale_curvature.png`](our_Research_viz_res/02_reacher_ext1_encoder_scale_curvature.png) | Patch tokens (flat) vs. late-CLS (`L9–L11`) jump, pixel-to-pose handoff, `κ`, blur check |
| **Ext. 2 & 3** | [`03_reacher_ext2_ext3_predictor_depth_signed.png`](our_Research_viz_res/03_reacher_ext2_ext3_predictor_depth_signed.png) | Raw Gram (`act.embed → L0` pose lock), ODE-like gain, zero sign flips, `pred_proj` `κ` jump |
| **Ext. 4** | [`04_reacher_ext4_adaln_patching_circuit.png`](our_Research_viz_res/04_reacher_ext4_adaln_patching_circuit.png) | Additive superposition (`Σ=1.01`, `L3–L4` peak `44.3%`), prefix/suffix, gate ablation & steering |

*(Vector `.pdf` versions of all 5 figures are stored alongside the 300 DPI `.png` files for direct LaTeX inclusion.)*

---

## 6. Critical Engineering Gotchas (Already Solved — Don't Re-Hit!)

1. **Pin `mujoco==3.11.0` AND `dm-control==1.0.44`:** MuJoCo `3.17.0` drops Reacher's 2×2 checkerboard floor texture, breaking encoder BatchNorm stats and tanking CEM/Gram parity. `mujoco==3.11.0` with `dm-control==1.0.50` raises an XML texture schema error—both must be pinned together.
2. **Use ImageNet normalization (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`):** Never use `0.5/0.5`—it silently corrupts encoder embeddings and breaks `enc.proj` parity.
3. **`transformers >= 5.x` ViT key remap:** Official `quentinll/lewm-*` checkpoints use `transformers` v4 ViT keys (`encoder.encoder.layer.*`). `LeWMAdapter.from_checkpoint(...)` automatically remaps them bit-exactly (`max_abs_diff == 0.0`).
4. **Use lossless HDF5 (never PIL JPEG q=75) for CEM goal datasets:** Lossy JPEG injects `0.0236` embedding MSE into goal frames—larger than Reacher's `0.05 rad` `qpos_match` threshold—dropping CEM success from `80%` to `70%`.
5. **Rendering backend:** On Windows, leave `MUJOCO_GL` unset (auto-selects `glfw`; `MUJOCO_GL=egl` is Linux-only). Always `.copy()` `env.render()` arrays before wrapping in `tv_tensors.Image` (negative strides).
6. **Per-anchor reset & snapshot restore:** Reset `env.reset(seed=0)` per anchor (prevents Gymnasium's `max_episode_steps=300` wraparound) and restore via `mujoco.mj_copyData` without an extra `mj_forward` to preserve `0` pixel drift and `< 1e-4` Gram parity across all 458 anchors.
