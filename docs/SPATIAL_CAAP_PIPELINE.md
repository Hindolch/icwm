# Stage 2B: Counterfactual Spatial CAAP & Attention Decomposition — Design, Results, Narrative & Engineering Guide

Reference guide for running **Counterfactual CAAP** (`arXiv:2603.13652v3`, Izadi et al., NeurIPS 2026) on frozen action-conditioned LeWM ViT-tiny encoders across **Reacher**, **OGBench Cube**, **Push-T**, and **Two-Rooms**.

This extension runs as a **standalone, zero-retraining Stage 2B analysis** that leaves all frozen Stage 1/2 scripts, `.json`/`.npz` artifacts, and Figs `00`–`21` untouched.

> **Companion docs:** `docs/RESEARCH.md` (equations & roadmap) · `docs/CUBE_PIPELINE.md` · `docs/PUSHT_PIPELINE.md` · `docs/TWOROOMS_PIPELINE.md` · `README.md`

---

## 1. Overall Design Decisions

### 1.1 Adaptation of CAAP (`arXiv:2603.13652v3`) to World-Model Action Geometry
Standard CAAP attributes a ViT's scalar classification logit by splicing `3×3` patch activations from a source image $x$ into a **blank White target image** $x_0$ over early-to-intermediate layers $\{0, \dots, l_e\}$ (default $l_e = \lceil \frac{2}{3} L \rceil = 8$ for $L=12$).

In `icwm/spatial_caap.py`, we adapt CAAP to **paired counterfactual action frames**, which is cleaner and strictly more in-distribution than blank-image patching:
- **Source / target pair:** `source` $= o_{t+5}(+h_i e_i)$ and `target` $= o_{t+5}(-h_i e_i)$ from our existing counterfactual anchor banks (zero OOD blank-image artifact—especially important since Two-Rooms' background is literally white `[255, 255, 255]`).
- **Action-geometry readout ($\alpha$):** Instead of a class logit, we measure **directional fractional recovery** along the counterfactual embedding shift $\Delta z = z_{\text{src}} - z_{\text{tgt}} = 2 h_i J^{\text{env}}_{t,\epsilon} e_i$:
  $$\alpha_i = \frac{\langle z_{\text{patched}, i} - z_{\text{tgt}},\; z_{\text{src}} - z_{\text{tgt}} \rangle}{\|z_{\text{src}} - z_{\text{tgt}}\|_2^2}$$
  calibrated so $\alpha = 0$ at $z_{\text{tgt}}$ (patch nothing) and $\alpha = 1$ at $z_{\text{src}}$ (patch everything through $L-1$). Also logs signed cosine and normalized shift magnitude (`norm_ratio`).
- **Exact parallel multi-CLS masked attention (CAAP Sec. 3.3):** Implemented directly on the frozen HuggingFace `ViTModel` weights (supporting both `transformers` v4 and v5 submodule layouts) with **zero hooks registered on `adapter.model`**. Every independent $\text{CLS}_i$ token passes through `enc.norm → enc.proj` (in `eval` mode, BatchNorm uses running stats so there is zero cross-token leakage).
- **Layer cutoff sweep:** Rather than fixing $l_e = 8$, sweeps `l_e ∈ {2, 4, 6, 8, 10, 11}` to compare spatial transfer directly against our Extension 1 depth transitions.

### 1.2 Three-Way Pixel-Diff Patch Partition & Exact Group Splicing
To avoid simulator-specific segmentation code and prevent CAAP's `3×3` Radius-1 Box padding from falsely labeling border overlap as "background leakage," `partition_patches_by_pixel_diff()` splits the $16\times 16 = 256$ patches (`patch_size = 14` on `224×224`) into **three mutually exclusive, exhaustive** masks:
1. **`moving_core`:** Patch itself contains at least one pixel with $\max_c |o_+ - o_-| > \text{diff\_threshold}$.
2. **`boundary_ring`:** Unchanged patch whose `padding`-box (`3×3` for `padding=1`) overlaps a `moving_core` patch.
3. **`static_background`:** Unchanged patch with **zero** pixel changes anywhere inside its `padding`-box.

For every `(anchor, eps, dim, cutoff)` tuple, `scripts/stage2b_spatial_caap.py` computes **two complementary views**:
- **Per-patch CAAP heatmap (`M = 256`):** Each patch's `3×3` box spliced individually, summarized by mean $|\alpha|$ share across the 3 regions (**Panel C**).
- **Exact 3-group splicing (`M = 3`):** Splices *all* `moving_core` patches together, *all* `boundary_ring` patches together, or *all* `static_background` patches together (**Panel B**). Because `static_background` contains zero changed pixels, any $\alpha_{\text{bg}} > 0$ measures **indirect self-attention propagation** from moving tokens into static background tokens prior to cutoff $l_e$.

### 1.3 Attention-Decomposition Diagnostic (CAAP Sec. 3.2, Eq. 6)
Using `fg_mask = moving_core` and `bg_mask = ~moving_core`, `compute_attention_decomposition()` logs head-averaged attention weights across all 12 ViT encoder blocks (`L0..L11`):
- `fg_to_fg_mean` (intra-object grouping),
- `fg_to_bg_mean` (object-to-background mixing),
- `fg_selectivity = fg_to_fg_mean − fg_to_bg_mean` (CAAP Eq. 6),
- `cls_to_fg_mass` and `cls_to_bg_mass` (total CLS attention landing on moving vs. static patches).

### 1.4 Architecture & Artifacts Produced
One environment-agnostic core module + one parameterized runner (mirroring PR #6's `icwm/interventions.py` design):

| File / Artifact | Role | Tracked in Git? |
|---|---|---|
| `icwm/spatial_caap.py` | Env-agnostic CAAP core, v4/v5 ViT loader, 3-way partition, attention decomposition | Yes |
| `scripts/stage2b_spatial_caap.py` | Unified runner (`--env {reacher,cube,pusht,tworooms}`, `--trust-config`, `--diff-threshold`) | Yes |
| `scripts/render_spatial_caap_plots.py` | Dedicated 4-panel figure renderer (Panels A–D) | Yes |
| `tests/test_spatial_caap.py` | Fast CPU unit tests (exact parallel vs. naive loop on v4 & v5 mocks) | Yes |
| `artifacts/<env>_caap.json` | Aggregated group-splice $\alpha$, `|α|` mean/median shares, attention curves & provenance | Yes |
| `artifacts/caches/<env>_caap_maps.npz` | Per-pair `16×16` $\alpha$ maps, region masks, and 4 example RGB pairs for overlays | No (regenerable) |
| `our_Research_viz_res/25_<env>_spatial_caap.{png,pdf}` | Publication 4-panel Spatial CAAP figures (Reacher, Cube, Push-T, Two-Rooms) | Yes |

*(Note: `caap50_<env>_anchors_v1.npz` banks are regenerable and gitignored; full `artifacts/banks/<env>_anchors_v1.npz` banks can also be passed directly via `--bank`.)*

---

## 2. How Spatial CAAP Fits Into the Broader ICWM 2027 Narrative

Our project answers a single mechanistic question about frozen LeWorldModel (`lucas-maes/le-wm`):
> **Where inside LeWM do the black-box action-geometry failures of `arXiv:2610.31716` originate—and which parts actually drive closed-loop control?**

Each stage now locks one orthogonal piece of that answer:

1. **Stage 0 (Black-Box Baseline & Sign Check):** Reproduced `arXiv:2610.31716` on Reacher and Cube and extended to Push-T and Two-Rooms. Closed **Appendix B's sign blind spot**: **zero sign flips** exist anywhere ($\cos_{\text{signed}} > 0$ at every layer and scale). Errors are purely *rotation, anisotropy ($\kappa$), and gain attenuation*.
2. **Extension 1 — Encoder *By Depth* + Sub-Pixel Blur:** Resolved the anchor paper's Table-6 mystery (`0.08 → 0.50` cross-scale jump between pixels and embeddings), revealing **two distinct regimes**:
   - **3D MuJoCo (Reacher, Cube):** Patch tokens stay flat (`0.09–0.15`); fragility jumps in **late CLS (`L9–L11`) + `enc.proj`**. Blurring ($\sigma=1$ px) removes only **`3%` on Cube** (`~16%` on Reacher) → overwhelmingly *learned encoder compression*, not pixel aliasing.
   - **2D Sprites (Push-T, Two-Rooms):** Patch tokens themselves jump mid-depth (`L5→L6` / `L5→L9`), and blurring removes **`29–33%`** → substantial *local pixel/quantization aliasing*.
3. **Stage 2B — Spatial CAAP — Encoder *By Space* (This Doc!):** Explains **what that 97% learned effect on Cube actually is** and completes a **Depth × Space** mechanistic picture of the ViT-tiny encoder:
   - On **2D sprites (Push-T, Two-Rooms)**, action information stays **almost purely on the moving sprite** ($\alpha_{\text{bg}} \approx 0.00\text{–}0.01$ at every layer). In **Push-T**, intra-object selectivity peaks at **exact `L8`** (CAAP's $\lceil\frac{2}{3}\cdot 12\rceil = 8$) and drops sharply at `L9`, right as `CLS → fg` spikes at `L10` (`~0.48`) and $\alpha_{\text{move}}$ cliffs from `0.18 → 0.91`. So the fragility in 2D sprites is genuinely *local* (consistent with `29–33%` blur reduction).
   - On **3D MuJoCo (Reacher, and dramatically Cube)**, the moving arm/gripper/cube **bleed action information into static background tokens during `L4–L6`**, and later CLS tokens read that indirect signal back out:
     - **Reacher:** Modest indirect propagation ($\alpha_{\text{bg}} \approx 0.07$ at `L11`), with `CLS → fg` spiking right at **`L9`**—the exact layer of Extension 1's rotation jump (`15.7° → 28.3°`).
     - **OGBench Cube:** `fg_selectivity` and `CLS → fg` both peak early (`L2, L4–L5`) and **collapse in `L6–L9`** (`fg_selectivity ≈ 0.0002`, `CLS → fg ≈ 0.06` at `L9`—over **90%** of CLS attention moves off moving patches!). Meanwhile **$\alpha_{\text{bg}}$ jumps to `0.24` at `ε=0.001` vs. `0.18` at `ε=0.01`** (`1.33×` stronger at tiny $\epsilon$!), and pure `Static background` share of per-patch $|\alpha|$ rises from `~15% (L4) → ~32% (L11)`.
   - **Unified Encoder Story:** The anchor paper's small-scale fragility splits cleanly into **local rasterization/quantization noise** (2D sprites: `α_bg ≈ 1%`, blur `-29–33%`) vs. **late-layer global background mixing + projector compression** (3D MuJoCo Cube: `α_bg = 24%` at `ε=1e-3`, blur `-3%`).
4. **Extensions 2 & 3 — Predictor *By Depth*:** Action gain integrates linearly across `L0..L5` with zero sign flips; Cube's notorious **`~4×` $\kappa$ blow-up isolates specifically to `pred_proj`** (`1,712 → 10,783`, `6.3×`), while Push-T (`1.87→1.99`) and Two-Rooms (`3.02→3.50`) show virtually no projector blow-up.
5. **Extension 4 + Stage 3 — AdaLN Causal Control:** Across all 4 environments, the predictor is a **parallel additive integrator** ($\sum\text{Suff} \approx 1.01\text{–}1.09$) with **task-specific peak depths** (`Cube: L1–L2`, `Reacher/Two-Rooms: L3–L4`, `Push-T: L4–L5`). Stage 3A (PR #6) proved this causally drives closed-loop CEM planning on Reacher (`ρ = +0.771`; deleting `{L0, L5}` gives `0%` drop, clamping `{L3, L4}` drops `80% → 54%` with `3×` worse joint error). **Stage 3B** will test Cube (including macroscopic gain steering) and Push-T.

### Framing & Caveats
- **What $\alpha_{\text{bg}} > 0$ means:** Static background pixels did *not* change between $o_+$ and $o_-$. $\alpha_{\text{bg}} = 0.24$ on Cube proves **indirect self-attention propagation**—moving patches wrote action information into static background/table tokens during earlier blocks (`L0..L5`), and CLS later read that diffused representation back out (especially at $\epsilon=10^{-3}$).
- **OOD splicing caveat (mirrors CAAP Sec. 5):** Spliced intermediate patch tokens combine two slightly different counterfactual frames; while paired $(o_+, o_-)$ frames are far more in-distribution than CAAP's blank White image, internal activations remain mildly off-manifold—keep this note alongside our `action_clamp` / `action_scale (λ > 1)` discussion.
- **Diagnostic subset size:** Verified runs use `N = 50` anchors per environment (`100–250` pairs per env across `ε` and action dims), not yet the full `N = 458/500` banks.
- **Panel C vs. Panel B interpretation:** In Panel C (`padding=1`), `boundary_ring` carries a large share (`~34–48%` on Reacher/Cube/Push-T) purely because each ring patch's `3×3` box overlaps a `moving_core` patch; Panel B splices each region *exclusively* (`α_ring ≈ 0.00–0.03`). The clean leakage indicator in Panel C is the **red `Static background` slice**.

---

## 3. Verified Reference Results & Verification Gates

### 3.1 Verified Stage 2B Summary Across All 4 Environments (`N=458/500`, `pad=1`)
*(Exact values from `artifacts/spatial/<env>_caap.json`; `α_move / α_ring / α_bg` report medians with means in parentheses where noted.)*

| Metric | Push-T (`N=500`, `ε=0.003 / 0.03`) | Two-Rooms (`N=500`, `ε=0.001 / 0.01`) | Reacher (`N=458`, `ε=0.001 / 0.01`) | Cube (`N=500`, `ε=0.001 / 0.01`, `diff_thr=1.0`) |
|---|---|---|---|---|
| **Pairs evaluated (skipped zero-diff)** | `2,000` (`0`) | `1,839` (`161`, `8.1%`) | `1,832` (`0`) | `4,695` (`305`, `6.1%`) |
| **ViT `max_enc_parity_diff` / `max_ctx_pix_diff`** | `8.34e-07` / `0` | `9.66e-06` / `0` | `2.15e-06` / `0` | `7.75e-07` / `1` |
| **Mean patch counts (move / ring / bg)** | `9.8 / 18.2 / 228.0` (`ε=0.003`) | `33.2 / 28.4 / 194.4` (`ε=0.001`) | `11.8 / 23.1 / 221.1` (`ε=0.001`) | `36.8 / 38.7 / 180.5` (`ε=0.001`) |
| **Median `α_move` (`L2→L4→L6→L8→L10→L11`, `ε_min`)** | `0.010 → 0.029 → 0.079 → 0.176 → 0.908 → 0.980` | `0.018 → 0.036 → 0.194 → 0.418 → 0.818 → 0.987` | `0.055 → 0.252 → 0.419 → 0.600 → 0.840 → 0.898` | `0.070 → 0.162 → 0.543 → 0.627 → 0.821 → 0.864` |
| **Median `α_move` at `L11` (`ε_min` / `ε_max`)** | `0.980` / `0.984` | `0.987` / `0.992` | `0.898` / `0.928` | `0.864` / `0.903` |
| **Median `α_ring` at `L11` (`ε_min` / `ε_max`)** | `0.004` / `0.006` | `0.002` / `0.001` | `0.025` / `0.019` | `0.034` / `0.029` |
| **Median `α_bg` at `L11` (`ε_min` / `ε_max`)** | **`0.010` / `0.007`** | **`0.011` / `0.006`** | **`0.078` / `0.053`** (`1.46×`) | **`0.087` / `0.056`** (`1.56×`) |
| **Mean `α_bg` at `L11` (`ε_min` / `ε_max`)** | `0.018` / `0.010` | `0.020` / `0.013` | `0.089` / `0.070` (`1.28×`) | **`0.120` / `0.090`** (`1.32×`) |
| **`α_bg` signed cos median at `L11` (`ε_min`)** | `+0.172` | `+0.205` | **`+0.552`** | **`+0.574`** |
| **Mean `L11` `|α|` share (move / ring / bg, `ε_min`)** | `49.8% / 46.5% / 3.7%` | `92.9% / 4.0% / 3.1%` | `48.8% / 40.4% / 10.8%` | **`45.7% / 39.9% / 14.4%`** |
| **`L11` mean conservation (`α_m + α_r + α_bg`, `ε_min`)** | `0.9998` | `1.0000` | `1.0000` | `1.0000` |
| **`fg_selectivity` peak → late dip (`ε_min`)** | **`L8` (`0.0251`)** → `L9` (`0.0080`) | **`L9` (`0.0080`)** → `L11` (`0.0025`) | **`L3` (`0.0099`)**, `L6` (`0.0051`) → `L11` (`0.0011`) | `L4` (`0.0068`) → **`L8` (`0.00014`)** |
| **`CLS → fg` mass peaks / dips (`ε_min`)** | `L7` (`0.141`) → **`L10` (`0.430`)** | `L5` (`0.601`), **`L8–L9` (`0.735–0.708`)** | **`L3` (`0.396`)**, `L9` (`0.237`) | `L4` (`0.548`) → **`L8` (`0.178`)** → `L10` (`0.301`) |
| **Runtime (Colab GPU, `s`)** | `1,150 s` (`19.2 min`) | `1,057 s` (`17.6 min`) | `985 s` (`16.4 min`) | `2,981 s` (`49.7 min`) |

#### Regime-Stratified Highlights (`report["regimes"]`, `ε_min`, `L11`)
- **Push-T Free-Space (`n=482`, median `4` moving patches) vs. Contact (`n=518`, median `17` patches):**
  - `α_bg`: **`0.019` med (`0.027` mean)** vs. **`0.004` med (`0.009` mean)** — **`4.7×` higher** median background propagation in Free-Space.
  - `|α|_bg%` mean share: **`5.19%`** vs. **`1.30%`** (`4.0×` higher in Free-Space; **`38.0%`** vs. `4.9%` at `L8`!).
  - `CLS → fg` at `L8`: **`0.0066`** (`0.66%`!) in Free-Space vs. **`0.843`** (`84.3%`!) in Contact; Free-Space jumps **`52×`** to `0.341` at `L10`.
- **Two-Rooms Free-Space (`n=506`) vs. Wall-Contact (`n=413`):**
  - `α_move`: `0.987` vs. `0.987`; `α_bg`: `0.0113` vs. `0.0119`; `|α|_bg%` mean share: `3.18%` vs. `3.02%` (virtually identical spatial grounding).

### 3.2 Engineering & Parity Gates
- **Unit tests (`tests/test_spatial_caap.py`):** 4/4 passing — verifies both `transformers` v4 and v5 layouts, full/empty identities (`< 1e-5`), exact parallel multi-CLS vs. naive sequential loop (`< 1e-5`), 3-way partition mutual exclusivity/exhaustiveness, attention decomposition bounds/empty-mask `NaN`s, and `count_active_hooks == 0`.
- **Real-checkpoint ViT parity (`stage2b_spatial_caap.py`):** `max_enc_parity_diff < 1e-4` against native `adapter.encode(...)` on the `16×16` (`patch_size = 14`) ViT-tiny grid *(verified `2.15e-06` on Reacher)*.
- **Context replay gate:** `max_ctx_pix_diff == 0` (Reacher, Push-T, Two-Rooms) and `<= 1` (Cube EGL).
- **Zero-hook leak gate:** `count_active_hooks(adapter.model) == 0` verified in `finally:`.
- **Cube EGL diff gate:** Always run Cube with **`--diff-threshold 1.0`** (prevents `±1` EGL rounding flips from polluting `moving_core`).
- **Panel C sum check:** Mean shares (`moving_core + boundary_ring + static_background`) sum to `100.0%` at every cutoff.

---

## 4. Reusable End-to-End Checklist (Stage 2B Spatial CAAP)

### Phase A — Unit Tests & Environment
- [ ] Verify `python -m unittest tests/test_spatial_caap.py -v` passes (`4/4 OK`).
- [ ] Confirm frozen checkpoints exist at `./lewm-{reacher,cube,pusht,tworooms}`.
- [ ] On Linux/Colab: `export MUJOCO_GL=egl` (Reacher/Cube) and `export SDL_VIDEODRIVER=dummy` (Push-T/Two-Rooms).
- [ ] Confirm `trust_config=args.trust_config` is forwarded to `LeWMAdapter.from_checkpoint(...)` in `scripts/stage2b_spatial_caap.py`.

### Phase B — Anchor Banks (Skip If Already Restored From Backup)
- [ ] **Reacher (no `.h5` needed):**
  `python scripts/reproduce_reacher_2610.py --num-anchors 50 --save-bank artifacts/banks/caap50_reacher_anchors_v1.npz --out-json artifacts/tmp_reacher_repro50.json`
- [ ] **Cube / Push-T / Two-Rooms (states-only `.h5`, skips eval images & repeatability):**
  - `python scripts/prepare_dataset_<env>.py --eval-episodes 0`
  - `python scripts/reproduce_<env>.py --num-anchors 50 --skip-repeatability --save-bank artifacts/banks/caap50_<env>_anchors_v1.npz --out-json artifacts/tmp_<env>_repro50.json`
  - *(Verify `[Bank] WARNING: Dataset not found...` does NOT appear and `skipped=0 / 50` on Push-T!)*

### Phase C — Fast Smoke Check (Reacher, ~10s)
- [ ] `python scripts/reproduce_reacher_2610.py --num-anchors 10 --save-bank artifacts/banks/smoke_reacher_anchors_v1.npz --out-json artifacts/smoke_reacher_2610_repro.json`
- [ ] `python scripts/stage2b_spatial_caap.py --env reacher --bank artifacts/banks/smoke_reacher_anchors_v1.npz --smoke --trust-config`
- [ ] `python scripts/render_spatial_caap_plots.py --env reacher --smoke`
- [ ] Confirm `max_enc_parity_diff < 1e-4`, `skipped=0`, and Panel A overlay aligns with the arm.

### Phase D — Full `N=50` Spatial CAAP Suite & Plots
- [ ] **Reacher:**
  `python scripts/stage2b_spatial_caap.py --env reacher --bank artifacts/banks/caap50_reacher_anchors_v1.npz --limit 50 --trust-config`
- [ ] **Cube (`--diff-threshold 1.0` required!):**
  `python scripts/stage2b_spatial_caap.py --env cube --bank artifacts/banks/caap50_cube_anchors_v1.npz --limit 50 --diff-threshold 1.0 --trust-config`
- [ ] **Push-T:**
  `python scripts/stage2b_spatial_caap.py --env pusht --bank artifacts/banks/caap50_pusht_anchors_v1.npz --limit 50 --trust-config`
- [ ] **Two-Rooms:**
  `python scripts/stage2b_spatial_caap.py --env tworooms --bank artifacts/banks/caap50_tworooms_anchors_v1.npz --limit 50 --trust-config`
- [ ] Render all 4 figures:
  `for e in reacher cube pusht tworooms; do python scripts/render_spatial_caap_plots.py --env $e; done`
- [ ] Inspect `25_<env>_spatial_caap.png` (confirm clean green contours on Cube, `100%` stacked bars in Panel C, readable legends).

### Phase E — Archiving
- [ ] Back up `artifacts/<env>_caap.json`, `artifacts/caches/<env>_caap_maps.npz`, and `our_Research_viz_res/25_<env>_spatial_caap.{png,pdf}`.

---

## 5. Key Engineering Quirks Solved & Pitfalls to Remember

1. **MuJoCo EGL `±1` rounding pollutes Cube `moving_core` at `--diff-threshold 0.0`:**
   Any static wall/table pixel flipping by `±1` uint8 level gets contoured as `moving_core` unless **`--diff-threshold 1.0`** is passed on Cube. Switching from `0.0 → 1.0` removes all spurious contours and sharpens Cube's true finding (`α_bg: 0.21 → 0.24`, `Static background` share `21% → 32%`).
2. **HF `ViTModel` v4 vs. v5 API differences avoided cleanly:**
   Rather than passing custom 4D attention masks into `transformers` SDPA/eager APIs, `icwm/spatial_caap.py` runs an explicit masked-attention loop directly over frozen `q_proj/k_proj/v_proj/o_proj/layernorm/mlp` (v5) or `query/key/value/output.dense/intermediate/output` (v4) submodules—verified to `2.15e-06` against native `adapter.encode`.

---

## 6. Optional Follow-Ups

- **`--padding 0` ablation control** on Reacher/Push-T/Cube to quantify how much of Panel C's `boundary_ring` share (`34–48%`) comes purely from `3×3` box overlap vs. true adjacent-patch context.
- **Regime-stratified Spatial CAAP plots** (`Free-Space` vs. `Contact` on Push-T and `Free-Space` vs. `Wall-Contact` on Two-Rooms — already logged under `report["regimes"]` in the JSONs).
- **Cube semantic object masks** separating `arm/gripper` vs. `red cube` vs. `arm shadow` vs. `table/background` (and visually confirming why the faint hidden target-cube marker caused `emb MSE ≈ 1.13`).
