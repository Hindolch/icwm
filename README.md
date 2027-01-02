# ICWM 2027 — Mechanistic Localization of Local Action Geometry in JEPA World Models

> **Repository:** [`https://github.com/Hindolch/icwm`](https://github.com/Hindolch/icwm)  
> **Anchor Paper:** Vasilev & Nayak (`arXiv:2610.31716`, *Does LeWorldModel Preserve Local Action Geometry?*, [`papers/LocalActionGeometry_2610.31716.pdf`](papers/LocalActionGeometry_2610.31716.pdf))  
> **Model & Interpretability Stack:** Frozen [LeWM](https://github.com/lucas-maes/le-wm) checkpoints (`reacher`, `cube`, `pusht`, `tworooms`) + [WorldModelLens](https://github.com/Bhavith-Chandra/WorldModelLens) (`LeWMAdapter` merged upstream in [PR #88](https://github.com/Bhavith-Chandra/WorldModelLens/pull/88), pinned in `requirements.txt`)  
> **Detailed Specs & Pipeline Docs:** [`docs/RESEARCH.md`](docs/RESEARCH.md) · [`docs/CUBE_PIPELINE.md`](docs/CUBE_PIPELINE.md) · [`docs/PUSHT_PIPELINE.md`](docs/PUSHT_PIPELINE.md) · [`docs/TWOROOMS_PIPELINE.md`](docs/TWOROOMS_PIPELINE.md)

---

## 1. Where We Stand Right Now (~88–90% Complete)

| Phase | Scope | Status | Key Artifact / Proof |
|---|---|---|---|
| **Stage 0 — Foundation & Upstream PR** | `LeWMAdapter` (15 enc + 33 pred/AdaLN hooks, Logit-Lens, AdaLN patching/steering) merged into `WorldModelLens` | **Done** | [WorldModelLens PR #88](https://github.com/Bhavith-Chandra/WorldModelLens/pull/88) · pinned `a7ce31f` |
| **Stage 1 — Reacher Full Pipeline** | Native CEM (`80.0%`, 40/50), `2610.31716` parity (`N=458`), Extensions 1–4 + Residual Tuned-Lens (`L5 R²=0.999`) | **Done** | `artifacts/reacher_*.json` · Figs. `00_–04_` |
| **Stage 2 — Cube, Push-T & Two-Rooms** | `2610.31716` Cube parity (`N=500`), Push-T (`N=500`, Free-Space vs Contact), Two-Rooms (`N=500`, Free-Space vs Wall-Contact), Extensions 1–4 + Residual Tuned-Lens | **Done** | `artifacts/{cube,pusht,tworooms}_*.json` · Figs. `05_–21_` |
| **Stage 3A — Reacher Closed-Loop CEM Dissociation & Dose-Response** | **30 locked 50-ep CEM runs (`1,500` eps)**: all 6 single layers (`action_clamp` vs `block_ablate`), matched pairs/triples, & $\lambda / \eta$ dose-response | **Done** | `artifacts/interventions/reacher_cem_interventions_n50.json` · Figs. `22_–23_` |
| **Stage 4 — AdaLN Anatomy, Zero-Retraining Depth Pruning & DP-Aware AdaLN** | Open-skull AdaLN channel anatomy + **8-condition × 500 eps × 2 seeds (`8,000` eps)** closed-loop CEM pruning & DP-aware `soft_clamp_band` suite | **Done** | `artifacts/interventions/reacher_stage4_*.json` · Figs. `24_–25_` |
| **Stage 3B — Cube & Push-T Closed-Loop CEM** | Chunked 50-ep Cube baseline + **Cube `{L1,L2}` vs Push-T `{L4,L5}` double dissociation** + Cube non-oracle steering CEM | **Next (Final Exp!)** | Uses shared `icwm/interventions.py` + `eval_cube_cem.py` |
| **Paper Assembly & Drafting** | Unified cross-env summary figure + 8-page ICWM 2027 manuscript | **Pending Stage 3B** | `our_Research_viz_res/` (26 figs ready) |

---

## 2. Unified Scientific Findings Across All 4 Environments (`N = 1,958` Anchors)

### 2.1 Cross-Environment Offline Localization Summary (Stages 0–2)

| Dimension | **DMC Reacher** (`N=458, d_a=2`) | **OGBench Cube** (`N=500, d_a=5`) | **Push-T** (`N=500, d_a=2`) | **Two-Rooms** (`N=500, d_a=2`) |
|---|---|---|---|---|
| **Baseline CEM Success** | **80.0%** (`40/50`) | **65.0%** (`13/20`, chunked 50-ep pending) | **82.0%** (`41/50`) | **94.0%** (`47/50`) |
| **Small→Large Scale $D_G$** | `0.432 → 0.138` *(ref `0.465 → 0.141`)* | `0.504 → 0.267` *(ref `0.508 → 0.271`)* | `0.427 → 0.197` *(`3e-3 → 3e-2`)* | `0.205 → 0.056` |
| **Top-1 Angle $\theta_1$** | `33.9° → 8.5°` | `41.3° → 20.6°` *(Top-2 `39.0°`)* | `35.0° → 17.6°` | `11.5° → 2.3°` |
| **Model WAPE (Oracle)** | `32.5% (26.4%) → 10.0%` | `55.1% (31.6%) → 27.9%` | `50.3% → 18.0%` | `27.7% → 6.3%` |
| **Ext. 1 — Encoder Scale Jump** | Patches flat (`0.12→0.15`); late CLS (`L9–11`) + `enc.proj` (`0.415`); blur **`-16–20%`** | Patches flat (`0.09–0.13`); late CLS + `enc.proj` (`0.501`); blur **`-3%` (~97% learned 3D curvature!)** | Patches jump mid-depth (`L5→L6`, `0.17→0.26`); blur **`-29–33%`** | Patches jump (`L5→L9`, `0.06→0.24` > proj `0.179`); blur **`-29%`** |
| **Ext. 2 — `pred_proj` $\kappa$ Jump** | `2.76 → 4.12` (`1.5×`, mirrors `enc.proj`) | **`1,712 → 10,825` (`6.3×`!!)** *(isolates Cube's 4× $\kappa$ blow-up)* | `1.88 → 2.00` *(none)* | `3.02 → 3.51` *(mild)* |
| **Ext. 3 — Signed Alignment** | `+0.81 → +0.98` (`c1=+0.99`) · **0 sign flips** | `+0.61 → +0.89` · **0 sign flips** | `+0.57 → +0.91` · **0 sign flips** | `+0.77 → +0.97` · **0 sign flips** |
| **Ext. 4 — AdaLN Integrator (`Σ suff / Σ nec`)** | `1.013 / 0.997` · Peak **`L3–L4` (`44.3%`)** | `1.064 / 0.947` · Peak **`L1–L2` (`47.5%`)** | `1.085 / 0.947` · Peak **`L4–L5` (`43.3%`, Contact `49.4%`)** | `1.014 / 0.989` · Peak **`L3–L4` (`42.6%`)** |
| **Non-Oracle Test Steering WAPE** | `33.3% → 31.8%` (`η=1.25`) | **`53.8% → 38.6%` (all, `η=2.25`) / `37.0%` (`L1`, `η=4.5`)** | **`50.4% → 38.7%`** (`η=1.8`) | **`28.6% → 24.3%`** (`η=1.8`) |

**Four Headline Cross-Environment Mechanistic Laws:**
1. **3D vs. 2D Encoder Fragility Split (Resolves `2610.31716` Table 6):** In 3D MuJoCo (**Cube**, **Reacher**), patch tokens stay flat across all 12 ViT blocks and small-scale fragility localizes to **late CLS aggregation (`L9–L11`) + `enc.proj`** (~97% learned 3D curvature on Cube, ~80% on Reacher). In 2D planar sprites (**Push-T**, **Two-Rooms**), patch tokens jump mid-depth (`L5→L9`) and sub-pixel blur removes `29–33%` of fragility.
2. **Cube's Eccentricity Explosion Isolates to `pred_proj`:** Across depth, Cube's raw predictor $\kappa$ stays `~1,700–1,900` through `pred.norm`, then jumps **`6.3×` (`1,712 → 10,825`) inside `pred_proj`**—matching Reacher's `1.5×` projector jump (`2.76 → 4.12`) while Push-T shows none.
3. **Zero Sign Flips Anywhere (Closes `2610.31716` Appendix B):** Signed Jacobian alignment (`cos_signed`, `c1`) is strictly positive from `L0` to `L5` across all 4 frozen models.
4. **Universal Parallel Additive AdaLN Integrator with Task- & Contact-Dependent Peak Depth:** Every LeWM predictor sums parallel, directionally aligned (`cos ≥ 0.97`) action writes across all 6 AdaLN blocks (`Σ ≈ 1.01–1.08`), while peak depth shifts systematically: **early `L1–L2` on 3D Cube**, **mid-late `L3–L4` on Reacher & Two-Rooms**, and **late `L4–L5` on Push-T** (with contact/wall-collision actively shifting weight later inside the same frozen weights; Figs. `15_`, `21_`).

---

### 2.2 Stage 3A — Closed-Loop CEM Causal Dissociation & Dose-Response (Reacher, `N = 50` Locked Eps)

To prove whether offline action-sensitivity layers causally drive closed-loop control—and **dissociate action processing from general state computation**—we ran **30 locked 50-episode CEM conditions (`1,500` episodes)** comparing:
- **`action_clamp` (`c_l ← c_l(0)`):** Clamps ONLY AdaLN action conditioning to the neutral mean action while keeping attention, MLP, and baseline state dynamics bit-exact (**neutral 5-step drift `~3×10⁻¹⁴`**).
- **`block_ablate` (`gate = 0`):** Zeroes `gate_msa` and `gate_mlp`, turning block $l$ into a pure skip (**neutral 5-step drift `3.3×10⁻³` to `1.25×10⁻²`**, peaking at `L5`).

![Stage 3 Causal Dissociation](our_Research_viz_res/22_reacher_stage3_cem_dissociation.png)

| Key Test (`N = 50` Locked Reacher Episodes) | Result | What It Proves |
|---|---|---|
| **6-Layer Offline ↔ Closed-Loop Correlation (`L0..L5`)** | `action_clamp` Mean `qpos L2`: **Spearman $\rho = +0.771$, Pearson $r = +0.780$**<br>`block_ablate` Mean `qpos L2`: **$\rho = +0.771$, $r = +0.752$** (`SR drop`: $\rho = +0.714$) | Offline AdaLN sensitivity strongly predicts closed-loop control error across all 6 blocks. |
| **Action Processing vs. State Computation (`L3–L4` vs. `L5`)** | `block_ablate_L5` *(highest open-loop state drift `1.25e-2`)*: **`84.0%`, `L2 = 0.0553`** *(0 harm!)*<br>`action_clamp_peak_L3_L4` *(state drift `3e-14`)*: **`54.0%`, `L2 = 0.1894`** *(harder hit than `block_ablate_peak_L3_L4` = `64.0%`, `L2 = 0.0750`!)* | `{L3, L4}` matters specifically for **action processing**, not generic state propagation; `L2` carries dual state+action routing (`block_ablate_L2 = 58%`, `{L2,L3,L4} = 38%`). |
| **Matched Pairs & Triples (Peak vs. Low)** | Low `{L0, L5}`: **`76%` (`action_clamp`), `80%` (`block_ablate`, 0 drop!)**<br>Peak `{L3, L4}`: **`54%` (`action_clamp`, −22 pts, 3.0× L2)**, **`64%` (`block_ablate`)**<br>Bot-3 `{L0,L1,L5}` vs Top-3 `{L2,L3,L4}`: `60–64%` vs **`38%` (`block_ablate`) / `L2=0.421` (`action_clamp`)** | Deleting 1/3 of the predictor (`{L0, L5}`) leaves CEM intact (`80%`); clamping `{L3, L4}` collapses planning by −26 pts. |
| **Dose-Response ($\lambda \in [0, 1.5]$) & Gate Steering ($\eta$)** | `λ = 0.0/0.25/0.5/0.75/1.0/1.25/1.5`: **`22% / 40% / 58% / 70% / 80% / 70% / 56%`**<br>Offline `1e-3` WAPE steering (`η=1.25`): **`70.0%` (−10 pts vs baseline `80%`)** | **Symmetric inverted-U peaking cleanly at $\lambda = 1.0$.** Because Reacher's macroscopic (`1e-2`) gain is already `0.98`, steering $\eta=1.25$ over-amplifies planning gain—confirming Reacher's `1e-3` gain gap is a frozen-encoder artifact! |

![Stage 3 Dose-Response](our_Research_viz_res/23_reacher_stage3_cem_dose_response.png)

---

### 2.3 Stage 4 — Inside-the-Skull AdaLN Anatomy, Zero-Retraining Depth Pruning & DP-Aware AdaLN-Zero (`N = 1,000` Eps/Condition)

Opening all 6 AdaLN modulation channels (`shift/scale/gate` for MSA & MLP) across `L0..L5` (`scripts/stage4_adaln_redundancy_diag.py`) and testing true physical block-skipping + residual gate gain reallocation + vectorized DP-aware `soft_clamp_band` (`icwm/pruning.py`, Huang et al. `arXiv:2602.22610` §4.4.2) across **8,000 closed-loop Reacher CEM episodes (`500 eps × 2 seeds = 1,000 eps/condition`, disjoint 600-ep lossless dataset)** yields three new results:

![Stage 4 Offline Anatomy](our_Research_viz_res/24_reacher_stage4_adaln_anatomy_and_offline_pruning.png)
![Stage 4 Closed-Loop CEM Pareto](our_Research_viz_res/25_reacher_stage4_pruned_cem_pareto.png)

| Condition (`N = 1,000`, `500 × 2` Seeds) | Layers | Pooled Succ% `[95% CI]` | Seeds (`42` / `123`) | Mean `qpos L2` | Progress | Real CEM Speedup | Paired Test vs. Reference |
|---|---:|---:|---:|---:|---:|---:|---|
| **`base_6L_vanilla`** | 6 | **81.3%** `[78.8, 83.6]` | `81.8%` / `80.8%` | `0.0692` | `+0.856` | `1.00×` | Reference (`7.54 s/ep`) |
| **`prune4L_keep1234_eta1p35`** | **4** | **79.2%** `[76.6, 81.7]` | `79.4%` / `79.0%` | **`0.0699`** | **`+0.854`** | **`1.40×`** | vs 6L: **NS** (McNemar $p=0.212$, Wilcoxon $p=0.235$) |
| `base_6L_dp_soft` | 6 | **79.3%** `[76.7, 81.7]` | `78.6%` / `80.0%` | `0.0717` | `+0.855` | `0.91×` | vs 6L: **NS** ($p=0.192$, Wilcoxon $p=0.122$) |
| **`prune3L_keep234_eta1p75_soft`** | **3** | **76.4%** `[73.7, 79.0]` | `77.8%` / `75.0%` | `0.0805` | `+0.845` | **`1.57×`** | vs 3L Raw: **`+25.6 pp`** ($p=3.0\times 10^{-34}$)<br>vs Outer Ctrl: **`+12.9 pp`** ($p=1.3\times 10^{-10}$) |
| `prune4L_keep1234_eta1p35_soft` | 4 | **76.3%** `[73.7, 78.9]` | `77.6%` / `75.0%` | `0.0732` | `+0.854` | `1.27×` | vs 4L unb: `-2.9 pp` ($p=0.078$, NS) |
| **`prune3L_keep234_eta1p75`** | **3** | **75.6%** `[72.9, 78.3]` | `76.4%` / `74.8%` | `0.0807` | `+0.847` | **`1.69×`** | vs 3L+DP-soft: `-0.8 pp` ($p=0.667$, NS) |
| `prune3L_ctrl015_eta2p20` *(outer ctrl)* | 3 | **63.5%** `[60.6, 66.5]` | `64.2%` / `62.8%` | `0.1284` | `+0.786` | `1.66×` | Confirms `{L2,L3,L4}` core is irreplaceable |
| `prune3L_keep234_raw` *(no gain)* | 3 | **50.8%** `[47.7, 53.8]` | `50.8%` / `50.8%` | `0.1911` | `+0.725` | `1.59×` | Uncompensated 50% pruning baseline |

- **AdaLN Channel Handoff & `L5` Heavy-Tail Spike:** `L0–L3` inject action via **`scale_mlp`** (`29.7% → 43.8%` energy), handing off at `L4–L5` to **`scale_msa`** (`38.1% → 50.9%`); `L5`'s `shift_msa` exhibits a **`19.0×` p99/p50 heavy-tail ratio** (`max = 3.61`), explaining `L5`'s peak neutral-state drift.
- **Zero-Retraining Depth Pruning Works Live in Closed-Loop CEM:** Dropping 33% of predictor blocks (`{L0, L5}`, `η=1.35`) is **statistically indistinguishable from full 6L** (`79.2%` vs. `81.3%`, $p=0.212$; `L2 = 0.0699` vs. `0.0692`, $p=0.235$) at **`1.40×` real end-to-end CEM speedup**; dropping 50% (`{L0, L1, L5}`, `η=1.75`) retains **93–94%** of full 6L success at **`1.57×–1.69×` speedup**, beating raw pruning by **`+25.6 pp` ($p=3.0\times 10^{-34}$)** and gain-matched outer `{L0, L1, L5}` by **`+12.9 pp` ($p=1.3\times 10^{-10}$)**.
- **DP-Aware AdaLN-Zero Nuance on Frozen Weights:** Naive `M·tanh(x/M)` shrinks in-distribution bulk gain by `-8%` (offline WAPE `10.0% → 14.0%`), whereas §4.4.2 **`soft_clamp_band`** preserves bulk identity (`10.2%` offline WAPE) and causes **zero statistically significant closed-loop degradation across all depths** (`p = 0.192` at 6L, `p = 0.078` at 4L, `p = 0.667` / `+0.8 pp` at 3L).

---

## 3. What Remains Before Paper Freeze (Stage 3B & Writing)

Only **one focused experimental block** remains before freezing figures and writing the 8-page ICWM 2027 manuscript:

1. **Chunked 50-Episode Locked Cube CEM Baseline**
   - Re-run `scripts/eval_cube_cem.py --chunk-size 20 --num-eval 50 --eval-seed 42` (PR #5 already added `--chunk-size` and `LeWMAdapter` wiring; current `cube_cem_eval.json` is `20` episodes = `65.0%`).
2. **Closed-Loop Double Dissociation on Cube & Push-T (using shared `icwm/interventions.py`)**
   - **Cube (`N=50` locked):** `action_clamp` & `block_ablate` on **early peak `{L1, L2}` (`47.5%`)** vs. **late low `{L4, L5}`**, PLUS **non-oracle gate steering (`η ∈ {1.25, 1.5, 2.25}`)** — directly testing whether fixing Cube's *genuine* macroscopic gain attenuation (`0.83` at `1e-2`, `~0.50` at `1e-3`) improves closed-loop Cube CEM (in sharp contrast to Reacher where `η=1.25` hurt!).
   - **Push-T (`N=50` locked):** `action_clamp` & `block_ablate` on **late peak `{L4, L5}` (`43.3%`, Contact `49.4%`)** vs. **early low `{L0, L1}`**, PLUS steering `η ∈ {1.25, 1.8}`.
   - *(Why this is the killer paper result:)* Together with Reacher (`{L3, L4}` vs `{L0, L5}`), **Cube (`{L1, L2}` peak) vs. Push-T (`{L4, L5}` peak)** gives a **closed-loop cross-environment double dissociation** proving the localized AdaLN circuits are task-specific and causally control planning!
   - *(Optional quick check)* Two-Rooms `{L3, L4}` vs `{L0, L5}` (fast 2D env, baseline `94%`) + Cube single-layer `L1` steering `η ∈ {5.0, 6.0}` ceiling check.
3. **Final Paper Assembly**
   - Generate a unified cross-environment comparison figure (4-env AdaLN profiles + closed-loop double dissociation) and draft the 8-page ICWM 2027 paper (outline in [`docs/RESEARCH.md`](docs/RESEARCH.md)).

---

## 4. Repository Layout

```text
ICWM/
├── README.md                              # Project overview, findings, setup & remaining tasks
├── requirements.txt                       # General Python 3.10 deps (pins WorldModelLens@a7ce31f)
├── requirements-cube-cu130.txt            # Reproducible Linux/CUDA 13.0 Cube lockfile
├── docs/
│   ├── RESEARCH.md                        # Full ICWM 2027 program, equations & team split
│   ├── CUBE_PIPELINE.md                   # OGBench Cube setup, parity gates & caveats
│   ├── PUSHT_PIPELINE.md                  # Push-T setup, Contact stratification & shifted eps grid
│   ├── TWOROOMS_PIPELINE.md               # Two-Rooms setup, Wall-Contact & interior resampling
│   └── AUDIT.md                           # Initial pre-PR #88 WorldModelLens design audit
├── icwm/                                  # Shared ICWM analysis, interventions & plotting package
│   ├── action_geometry.py                 # D_G, θ₁, top-k, κ, signed cosine, WAPE, ICC, Tuned-Lens, banks
│   ├── interventions.py                   # action_clamp, action_scale (λ), block_ablate, gate_scale (η)
│   ├── plots.py                           # Camera-ready figure builders (Stages 1–3)
│   └── wml_support.py                     # --trust-config flag & WorldModelLens revision helper
├── scripts/                               # 29 reproducible scripts across Reacher, Cube, Push-T, Two-Rooms
│   ├── eval_{reacher,cube,pusht,tworooms}_cem.py
│   ├── prepare_dataset_{cube,pusht,tworooms}.py & prepare_checkpoint_cube.py
│   ├── reproduce_{reacher_2610,cube_2610,pusht,tworooms}.py
│   ├── stage1_{localize_encoder,localize_predictor,adaln_patching}.py
│   ├── stage2_{localize_encoder,localize_predictor,adaln_patching}_{cube,pusht,tworooms}.py
│   ├── stage3_reacher_cem_interventions.py
│   └── render_{stage1,stage2_cube,stage2_pusht,stage2_tworooms,stage3_reacher}_plots.py
├── tests/                                 # 8 unit & consistency test suites (all passing)
│   ├── test_artifact_json_consistency.py  # Cross-env JSON parity & invariant checks
│   ├── test_icwm_analysis.py              # Core action-geometry unit tests
│   ├── test_interventions.py              # action_clamp vs block_ablate dissociation invariants
│   └── test_{reacher,cube,pusht,tworooms}_analysis.py & test_prepare_checkpoint_cube.py
├── artifacts/                             # Tracked JSON reports & provenance (large .h5/.npz gitignored)
│   ├── {reacher,cube,pusht,tworooms}_*.json
│   ├── patching/{reacher,cube,pusht,tworooms}_adaln_patch.json
│   └── interventions/reacher_cem_interventions_n50.json
├── our_Research_viz_res/                  # 24 publication figures (00_–23_, 300 DPI PNG + vector PDF)
└── papers/                                # Anchor paper (2610.31716) & related JEPA papers
```

---

## 5. Teammate Setup & Verification Guide

### Step 1 — Clone & create Python 3.10 environment
```bash
git clone https://github.com/Hindolch/icwm.git
cd icwm
uv venv --python 3.10 .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
```

### Step 2 — Install pinned dependencies (includes upstream `WorldModelLens@a7ce31f`)
```bash
# General environment (Reacher, Push-T, Two-Rooms):
uv pip install -r requirements.txt
uv pip check

# Or reproducible Linux + CUDA 13.0 Cube environment:
# uv pip install --torch-backend=cu130 -r requirements-cube-cu130.txt
```
*(If PyTorch installs CPU-only on Windows, reinstall CUDA wheels for `torch` + `torchvision`, keeping `mujoco==3.11.0` and `dm-control==1.0.44` pinned.)*

### Step 3 — Verify installation & run full offline test suite
```bash
python -c "from world_model_lens.backends import LeWMAdapter; print(LeWMAdapter)"
python -m unittest discover -s tests -v
```

### Step 4 — Reproduce Reacher (Stage 1 + Stage 3) or Cube / Push-T / Two-Rooms (Stage 2)
> **Checkpoint security:** Review a checkpoint's `config.json` before passing `--trust-config`.

```bash
# Download frozen Reacher checkpoint (~72 MB)
huggingface-cli download quentinll/lewm-reacher config.json weights.pt --local-dir ./lewm-reacher

# Stage 1 Reacher localization & plots
python scripts/reproduce_reacher_2610.py --num-anchors 458 --save-bank artifacts/banks/reacher_anchors_v1.npz
python scripts/stage1_localize_encoder.py --trust-config
python scripts/stage1_localize_predictor.py --trust-config
python scripts/stage1_adaln_patching.py --trust-config
python scripts/render_stage1_plots.py

# Stage 3 Reacher closed-loop CEM causal dissociation & dose-response (crash-safe resume)
python scripts/stage3_reacher_cem_interventions.py --trust-config --suite single_layers --num-eval 50
python scripts/stage3_reacher_cem_interventions.py --trust-config --suite pairs --num-eval 50
python scripts/stage3_reacher_cem_interventions.py --trust-config --suite dose_core --num-eval 50
python scripts/render_stage3_reacher_plots.py
```
For **Cube**, **Push-T**, and **Two-Rooms** dataset prep & commands, see [`docs/CUBE_PIPELINE.md`](docs/CUBE_PIPELINE.md), [`docs/PUSHT_PIPELINE.md`](docs/PUSHT_PIPELINE.md), and [`docs/TWOROOMS_PIPELINE.md`](docs/TWOROOMS_PIPELINE.md).

---

## 6. Saved Figures Inventory (`our_Research_viz_res/`)

- **Reacher (Stage 1 & Stage 3):** `00_` Executive Dashboard · `01_` `2610.31716` Baseline · `02_` Ext. 1 Encoder · `03_` Ext. 2–3 Predictor · `04_` Ext. 4 AdaLN Patching · **`22_` Stage 3 CEM Causal Dissociation** · **`23_` Stage 3 CEM Dose-Response & Steering**
- **OGBench Cube (Stage 2):** `05_` Executive Dashboard · `06_` `2610.31716` Baseline · `07_` Ext. 1 Encoder · `08_` Ext. 2–3 Predictor · `09_` Ext. 4 AdaLN Patching
- **Push-T (Stage 2):** `10_` Executive Dashboard · `11_` Baseline · `12_` Ext. 1 Encoder · `13_` Ext. 2–3 Predictor · `14_` Ext. 4 AdaLN Patching · `15_` Free-Space vs. Contact
- **Two-Rooms (Stage 2):** `16_` Executive Dashboard · `17_` Baseline · `18_` Ext. 1 Encoder · `19_` Ext. 2–3 Predictor · `20_` Ext. 4 AdaLN Patching · `21_` Free-Space vs. Wall-Contact

---

## 7. Critical Engineering Gotchas (Already Solved — Don't Re-Hit!)

1. **Pin `mujoco==3.11.0` AND `dm-control==1.0.44`:** MuJoCo `3.17.0` drops Reacher's checkerboard floor; `mujoco==3.11.0` + `dm-control==1.0.50` triggers a texture XML schema error.
2. **Use ImageNet normalization (`[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`):** Never `0.5/0.5`.
3. **Use lossless HDF5 (never PIL JPEG q=75)** for CEM goal datasets (JPEG injects `0.0236` MSE > `0.05 rad` Reacher threshold).
4. **Windows vs. Linux MuJoCo GL:** Leave `MUJOCO_GL` unset on Windows (`glfw`); use `MUJOCO_GL=egl` on Linux/Colab and chunk Cube CEM with `--chunk-size 20`.
5. **Environment visual parity:** On Cube, hide target-cube markers (`rgba[3]=0`, `_visualize_info=False`); on Push-T, keep `with_target=True` and fresh `env.reset(seed=0)` per branch; on Two-Rooms, use `render_target=0`.
6. **Transparent Stage 2 notes for Appendix:** Cube EGL can have `±1` RGB rounding (`max_ctx_pix_diff=1`, `qpos/qvel=0.0`); Push-T uses a `3×` shifted grid (`3e-3, 1e-2, 3e-2`) to stay above rasterization deadzones; Two-Rooms resamples interior branch actions (`U(-0.99, 0.99)²`) because `87.2%` of dataset actions saturate `±1.0`.
