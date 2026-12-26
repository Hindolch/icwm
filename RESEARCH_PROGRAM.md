# Shared Research Program — ICWM 2027
## Mechanistic Localization of Local Action Geometry in JEPA World Models
**Target Venue & Area:** International Conference on World Models (ICWM 2027) — *Representations and Architectures* (co-fit: *Identifiability, Causality, and Counterfactual Reasoning*)  
**Primary Anchor Paper:** Vasilev & Nayak (NeurReps 2026), *Does LeWorldModel Preserve Local Action Geometry?* (`arXiv:2610.31716`, saved in `papers/LocalActionGeometry_2610.31716.pdf`)  
**Model & Tooling Stack:** Frozen `lucas-maes/le-wm` (LeWorldModel / LeWM, 15M–18M params) + `Bhavith-Chandra/WorldModelLens`  
**Team Size:** 4 Researchers · **Zero Retraining Required**

---

## 1. Scientific Motivation & Exact Novelty Gap

Vasilev & Nayak (`arXiv:2610.31716`) evaluate pretrained LeWorldModel (LeWM) strictly as a **black box** ($H_t, A_t \to F_t^{\text{model}}$) on DMC Reacher and OGBench Cube across three finite-difference perturbation scales $\epsilon \in \{10^{-3}, 3\times 10^{-3}, 10^{-2}\}$. Their key black-box findings—and the exact gaps they explicitly leave unresolved—are:

1. **Small-Scale Directional Misalignment:** At $\epsilon = 10^{-3}$, the model's most sensitive action direction differs from the environment's by a median **$36.0^\circ$** on Reacher and **$41.5^\circ$** on Cube (median normalized Gram discrepancy $D_G = 0.465$ and $0.508$).
2. **The Table-6 Scale-Curvature Smoking Gun (Unresolved Encoder vs. Predictor Attribution):** Increasing $\epsilon$ tenfold ($10^{-3} \to 10^{-2}$) cuts $D_G$ by **70% on Reacher** ($36.0^\circ \to 8.9^\circ$) and **47% on Cube** ($41.5^\circ \to 21.0^\circ$), even though the **model's** dominant direction moves by only **$0.01^\circ$**! Meanwhile, the **environment's** Gram changes by $<10^{-6}$ (Reacher) / $0.027$ (Cube) in physical pose, $0.08\text{–}0.11$ in RGB pixels, and then **explodes $4\text{–}6\times$ to $0.43\text{–}0.49$** ($39.0^\circ$ rotation on Cube) in **frozen encoder embeddings**. Section 3 explicitly leaves this unresolved: *"rendering, encoding and nonlinear dynamics may each contribute; their individual effects remain unresolved."*
3. **Gain Attenuation & Eccentricity Amplification:** On Cube, LeWM exhibits **$\sim 4\times$ higher condition number** ($\kappa_{\text{model}} = 1.07\times 10^4$ vs. $\kappa_{\text{env}} = 2.84\times 10^3$) and **$\sim 50\%$ absolute sensitivity under-reaction** ($\sqrt{\operatorname{tr}(G^{\text{model}})/\operatorname{tr}(G^{\text{env}})}$), which alone accounts for **24.1 percentage points** of held-out embedding response WAPE ($56.4\% \to 32.3\%$ under oracle trace scaling).
4. **The Sign & Control Blind Spot (Section 4 & Appendix B):** Gram matrices $G = J^\top J$ measure relative magnitude/shape only—$J_{\text{model}} = -J_{\text{env}}$ produces identical Grams ($D_G = 0$) yet opposite physical movement! Closed-loop control relevance is left completely open.

### Our Core Mechanistic Thesis
Just as mid-layer circuits in transformers localize structured representations (e.g., numerical orderliness in small LLMs), **local action geometry in JEPA world models is neither uniformly distributed across depth nor solely a predictor phenomenon**:
* **Inside the ViT-tiny Encoder (12 blocks + SIGReg projector):** We localize *where* the $4\text{–}6\times$ cross-scale curvature jump ($0.08 \to 0.49$) enters—testing whether patch-boundary sensitivity or final SIGReg projection layers inject high-frequency $\epsilon=10^{-3}$ anisotropy into $F_t^{\text{env}}$.
* **Inside the 6-Layer AdaLN Predictor:** We localize *which* predictor blocks form the macroscopic action geometry, *where* Cube's $4\times$ eccentricity amplification and 50% gain drop occur, and whether intermediate layers already align better before final projection/normalization.
* **Causal Proof via WorldModelLens:** Because LeWM injects actions into **every** predictor block via **AdaLN-zero modulation**, we perform **layer-selective AdaLN action-path patching** to prove causal necessity/sufficiency of specific layers for dominant action eigenvectors, **signed** Jacobian alignment (closing Appendix B), held-out WAPE (via non-oracle calibration-split rescaling), and **closed-loop CEM planning**.

### Anti-Scoop Verification (Late 2026)
No 2026 paper (`2610.31716`, `2610.02860`, `2610.26979`, `2609.03565`, `Sub-JEPA`, `SD-JEPA`, `Progress-JEPA`, `ReWorldModel`) performs **layer-wise encoder/predictor action-Gram localization**, **signed Jacobian Lens alignment**, or **AdaLN action-path patching** on frozen LeWM checkpoints.

---

## 2. Exact Metrics & Mechanistic Probes

### 2.1 Reproduced Baseline Protocol (`arXiv:2610.31716` Exact Match)
Given a 3-frame context $H_t$, recorded 5-action block $A_t = (a_t, \dots, a_{t+4})$, and action std diagonal $D = \operatorname{diag}(\sigma_a)$:
$$A_t(u) = (a_t + Du, \dots, a_{t+4} + Du), \qquad h_i = \frac{\epsilon(a_i^{\max} - a_i^{\min})}{2 D_{ii}}, \qquad \epsilon \in \{10^{-3}, 3\times 10^{-3}, 10^{-2}\}$$
$$J_{t,\epsilon}^b e_i = \frac{F_t^b(h_i e_i) - F_t^b(-h_i e_i)}{2 h_i}, \qquad G_{t,\epsilon}^b = (J_{t,\epsilon}^b)^\top J_{t,\epsilon}^b \in \mathbb{R}^{d_a \times d_a}, \qquad \tilde{G} = \frac{G}{\operatorname{tr}(G)}$$
* **Baseline Metrics:** Trace-normalized discrepancy $D_G = \|\tilde{G}^{\text{model}} - \tilde{G}^{\text{env}}\|_F$, top-1 eigenvector angle $\theta_1 = \cos^{-1}(|(v_1^{\text{env}})^\top v_1^{\text{model}}|)$, top-2 principal angle (Cube), condition number $\kappa(G) = \lambda_{\max}/\max(\lambda_{\min}, 10^{-6}\lambda_{\max}, 10^{-12})$, gain ratio $S^{\text{model}}/S^{\text{env}} = \sqrt{\operatorname{tr}(G^{\text{model}})/\operatorname{tr}(G^{\text{env}})}$, and 8-direction held-out centered response **WAPE** $= \sum_{j=1}^8 |\hat{r}_j - r_j| / \sum_{j=1}^8 r_j$.
* **Reference Targets to Match (`2610.31716` Tables 1–5):**
  * **Reacher ($N=458, d_a=2$):** $\epsilon=10^{-3}$ median $D_G = 0.465$, $\theta_1 = 36.03^\circ$, $\kappa_{\text{env}}=4.49$, $\kappa_{\text{model}}=4.50$, Model WAPE $= 33.2\%$ (Env Gram $= 17.0\%$, Iso $= 26.2\%$); $\epsilon=10^{-2}$ median $D_G = 0.141$, $\theta_1 = 8.89^\circ$.
  * **Cube ($N=500, d_a=5$):** $\epsilon=10^{-3}$ median $D_G = 0.508$, $\theta_1 = 41.52^\circ$, Top-2 $= 40.27^\circ$, $\kappa_{\text{env}} = 2.84\times 10^3$, $\kappa_{\text{model}} = 1.07\times 10^4$, Model WAPE $= 56.4\%$ (Oracle gain $= 32.3\%$, Env Gram $= 28.0\%$); $\epsilon=10^{-2}$ median $D_G = 0.271$, $\theta_1 = 20.96^\circ$.

### 2.2 Mechanistic Extension 1 — Encoder-Depth Scale-Curvature Localization
Pass the simulator counterfactual frames $o_{t+5}(\pm h_i e_i)$ through the frozen ViT-tiny encoder and extract intermediate representations at every depth:
$$s \in \{\text{physical pose},\; \text{RGB pixels},\; \text{patch\_embed},\; \text{ViT}_1, \dots, \text{ViT}_{12},\; \text{enc\_norm},\; \text{SIGReg\_proj}\}$$
Compute the **cross-scale Gram rotation** $\|\tilde{G}^{\text{env}}_{s, 10^{-3}} - \tilde{G}^{\text{env}}_{s, 10^{-2}}\|_F$, cross-scale $\theta_1$, and condition number $\kappa_s$ at every stage $s$.
* **What it resolves:** Pinpoints the exact encoder stage where pixel-space smoothness ($0.08\text{–}0.11$) turns into embedding-space scale fragility ($0.43\text{–}0.49$).
* **Zero-retraining diagnostic check:** Compare model $\tilde{G}^{\text{model}}$ against $\tilde{G}^{\text{env}}_{s}$ across encoder stages AND test whether tiny sub-pixel input smoothing/jitter on $F_t^{\text{env}}$ collapses the $\epsilon=10^{-3}$ gap.

### 2.3 Mechanistic Extension 2 — Predictor-Depth Action-Geometry Localization
Hook the 6-layer AdaLN Transformer predictor at every residual stream checkpoint:
$$l \in \{\text{in\_proj},\; \text{Block}_1, \dots, \text{Block}_6,\; \text{final\_norm},\; \text{out\_proj}\}$$
Compute **two complementary layer-wise geometries** (no retraining):
1. **Raw Hidden-State Gram (Intrinsic Geometry — zero readout needed):** $G^{(l,\text{raw})}_{t,\epsilon} = (J^{(l)}_{t,\epsilon})^\top J^{(l)}_{t,\epsilon} \in \mathbb{R}^{d_a \times d_a}$ directly yields layer-wise $D_G^{(l)}$, $\theta_1^{(l)}$, and $\kappa^{(l)}$ against both $G^{\text{env}}_{t, 10^{-3}}$, $G^{\text{env}}_{t, 10^{-2}}$, and $G^{\text{phys}}_{t}$!
2. **WorldModel-Lens Projected Gram (Logit-Lens & Tuned-Lens into 192-d output space):** Apply the frozen final LayerNorm + output projection head ($\text{LogitLens}(h^{(l)})$) — and as a control, a lightweight affine Tuned-Lens $W_l h^{(l)} + b_l$ fitted on a disjoint calibration split — so every layer $l$ lives in the **exact same 192-d space** as $F_t^{\text{env}}$, unlocking layer-wise **Gain Ratio** $S^{(l)}/S^{\text{env}}$ and layer-wise **Held-Out WAPE**.

### 2.4 Mechanistic Extension 3 — Closing the Sign / Direction Blind Spot (Appendix B)
In the shared 192-d embedding space (at final output and via Logit-Lens / Tuned-Lens across layers $l=1\dots 6$), compute **Signed Jacobian Alignment**:
$$\cos_{\text{signed}}\!\bigl(J^{(l)}, J^{\text{env}}\bigr) = \frac{\operatorname{tr}\!\bigl((J^{(l)})^\top J^{\text{env}}\bigr)}{\|J^{(l)}\|_F\,\|J^{\text{env}}\|_F} \in [-1, +1]$$
and **Per-Eigenvector Signed Cosine** along each leading environment action eigenvector $v_k^{\text{env}}$:
$$c_k^{(l)} = \frac{\langle J^{(l)} v_k^{\text{env}},\; J^{\text{env}} v_k^{\text{env}} \rangle}{\|J^{(l)} v_k^{\text{env}}\|_2\,\|J^{\text{env}} v_k^{\text{env}}\|_2} \in [-1, +1].$$
This immediately detects sign flips ($J_{\text{model}} = -J_{\text{env}} \implies c_k = -1$ even when $D_G = 0$) and tracks the exact predictor layer where signed physical response direction aligns with the true simulator.

### 2.5 Mechanistic Extension 4 — Causal Interventions via WorldModelLens
1. **AdaLN Layer-Selective Action-Path Patching (Necessity & Sufficiency):**
   In LeWM's predictor, actions enter every block via AdaLN modulation $(\gamma_l(a), \beta_l(a), \alpha_l(a))$.
   * *Sufficiency of layer $l$:* Inject perturbed actions $A_t(\pm h_i e_i)$ **only** into layer $l$'s AdaLN hook; clamp all other layers $l' \neq l$ to unperturbed $A_t(0)$. Measure the resulting output $G^{\text{suff}}_l$, $\cos_{\text{signed}}$, and gain $S^{\text{suff}}_l$.
   * *Necessity of layer $l$:* Clamp **only** layer $l$'s AdaLN hook to $A_t(0)$ while perturbing all other layers $l' \neq l$. Measure degradation $\Delta D_G$, $\Delta \theta_1$, $\Delta \cos_{\text{signed}}$, and $\Delta \text{WAPE}$.
   * *(Also run cumulative prefix/suffix patching $l \in \{1..k\}$ and $\{k..6\}$ to map the full causal write curve!)*
2. **Non-Oracle Calibration-Split Steering Intervention (Held-Out WAPE):**
   Using a disjoint calibration split (e.g., 50% of episodes) and evaluating on the held-out 50% of episodes (no per-state simulator oracle!), test:
   * Layer-localized **AdaLN gain rescaling** ($\alpha_l \leftarrow \eta_l \alpha_l$ at the peak action-writing layer(s) identified by patching) to test how much of Cube's 24-pt gain-error WAPE is fixed by a single non-oracle layer-level intervention.
   * **Peak-layer residual readout / skip scaling** if mid-layers outperform the final layer on $D_G$ or $\cos_{\text{signed}}$.
3. **Closed-Loop CEM Control Verification (Closing Section 4):**
   Run locked 50-episode CEM planning on Reacher & Cube while applying WorldModelLens AdaLN interventions:
   * Compare ablating/damping the **top causal action-geometry layers** vs. **low-impact layers** (matched norm perturbation) $\implies$ proves the localized circuit causally drives closed-loop planning success, not just offline Jacobian metrics.
   * Test whether non-oracle gain calibration at the peak layer preserves or improves closed-loop CEM success and goal-progress correlation.

---

## 3. WorldModelLens Integration & Shared Artifact Contracts

All model internals are accessed through one thin `WorldModelLens` adapter (`lewm_lens/`) so all 4 teammates work against identical hook names and cached arrays.

### Adapter & Hook API (`lewm_lens/`)
* **`LeWMLensAdapter`** (subclasses `WorldModelLens` base model wrapper):
  * Hook points exposed:
    * Encoder: `enc.patch_embed`, `enc.blocks.{0..11}`, `enc.norm`, `enc.proj`
    * Predictor: `pred.in_proj`, `pred.blocks.{0..5}.adaln_cond`, `pred.blocks.{0..5}.resid_post`, `pred.norm`, `pred.out_proj`
  * Built-in lens helpers:
    * `run_with_cache(obs_or_z, actions, hook_names)` $\to$ outputs + dict of cached tensors
    * `logit_lens(h_l)` $\to$ passes predictor residual `h_l` through frozen `pred.norm` + `pred.out_proj`
    * `run_adaln_patch(z_hist, a_base, a_patch, patch_layers)` $\to$ layer-selective AdaLN action-path patching!
* **Shared On-Disk Artifact Layout:**
```text
artifacts/
  banks/<env>_anchors_v1.npz          # context_imgs, qpos/qvel, a_base, D_std, eps_grid, u_heldout, env_endpoints, meta.json
  caches/<env>_enc_layers.npz         # per-layer encoder counterfactual Jacobians J_enc[stage, N, eps, dim, d_a]
  caches/<env>_pred_layers.npz        # per-layer predictor raw & logit-lens Jacobians J_pred[layer, N, eps, dim, d_a]
  patching/<env>_adaln_patch.json     # necessity, sufficiency, prefix/suffix curves (D_G, theta_1, cos_signed, gain, WAPE)
  interventions/<env>_wape_cem.json   # non-oracle held-out WAPE + closed-loop CEM success under layer interventions
```

---

## 4. Phased Execution Roadmap & Go / No-Go Gates

*(Hardware note: Local Windows workstation has GTX 1650 4 GB with CPU PyTorch right now. Install CUDA PyTorch locally for fast dev/unit tests—15M-param LeWM fits easily in 4 GB VRAM in fp16/bf16!—and use Colab T4/L4 or team GPU for the full 500-anchor Cube counterfactual bank.)*

### Stage 0 — Repo Setup & Reacher Vertical Slice *(Days 1–3)*
* Clone `lucas-maes/le-wm` and `Bhavith-Chandra/WorldModelLens` into `D:\ICWM\`.
* Implement `LeWMLensAdapter` and verify bit-exact equivalence (`max_abs_diff < 1e-6`) with native `le-wm` forward passes.
* Build the **Reacher** simulator counterfactual bank first (458 anchors; zero replay issues in `2610.31716`, state error $<3\times 10^{-15}$) and reproduce Reacher Tables 1, 2, 3, 5, 6.
* **Gate 0:** Reacher $D_G \approx 0.465$, $\theta_1 \approx 36.0^\circ$, Model WAPE $\approx 33.2\%$ reproduced within bootstrap CI; adapter hooks verified on all 12 encoder + 6 predictor blocks.

### Stage 1 — Full Layer-Wise Localization on Reacher *(Days 4–6)*
* Run **Encoder-depth scale-curvature scan** (`pose -> pixels -> patch_embed -> ViT 1..12 -> proj`) across $\epsilon \in \{10^{-3}, 3\times 10^{-3}, 10^{-2}\}$.
* Run **Predictor-depth raw & Logit-Lens scan** (`in_proj -> Block 1..6 -> norm -> out_proj`) for $D_G$, $\theta_1$, $\kappa$, gain ratio $S^{(l)}/S^{\text{env}}$, and **Signed Jacobian Alignment** $\cos_{\text{signed}}$.
* Run **AdaLN Action-Path Patching** (necessity + sufficiency across all 6 predictor blocks).
* **Gate 1 (Key Scientific Check):** Inspect the first real curves! Confirm (a) which exact encoder layer drives the pixel-to-embedding scale jump, (b) whether predictor action geometry & signed alignment peak or concentrate in specific layers, and (c) whether AdaLN patching reveals a clean sparse/mid-layer causal circuit. *(This immediately locks the exact narrative of the paper!)*

### Stage 2 — Scale to OGBench Cube (+ Optional Push-T) *(Days 7–12)*
* Build the **Cube** counterfactual bank (500 anchors, MuJoCo 3.11 + OGBench 1.2.1) implementing `2610.31716` Appendix D.4's replay verification gates (`qpos/qvel` $<10^{-12}$, 1-level RGB & 1% response gates) and reproduce Cube Tables 1–6 ($D_G \approx 0.508$, $\theta_1 \approx 41.5^\circ$, WAPE $\approx 56.4\%$).
* Run the exact same Stage-1 pipeline on Cube—specifically pinpointing where Cube's **$4\times$ condition-number amplification** ($\kappa$) and **50% gain attenuation** originate across predictor depth and AdaLN blocks!
* *(Optional bonus if fast)* Add **Push-T** (2D contact-rich manipulation) as a third environment beyond `2610.31716`!

### Stage 3 — Actionable Causal Interventions, Closed-Loop CEM & Paper Drafting *(Days 13–21)*
* Run **Non-Oracle Calibration-Split AdaLN / Gain Steering** on Cube & Reacher (50/50 episode split, 2,000 episode-cluster bootstrap CIs) measuring held-out response WAPE & signed alignment.
* Run **Closed-Loop CEM Planning** (50 locked episodes $\times$ 3 seeds) under WorldModelLens AdaLN ablations & gain steering on peak vs. non-peak layers.
* Run **Tuned-Lens control** (checking that Logit-Lens mid-layer findings aren't merely basis-alignment artifacts) + **Cross-checkpoint check** (optional: run on 1 frozen **Sub-JEPA** checkpoint `intcomp/sub-jepa` to see how subspace regularization shifts the layer-wise geometry profile!).
* Freeze figures, package `LeWMLensAdapter` into `WorldModelLens`, and draft the 8-page ICWM paper.

---

## 5. 4-Person Team Division & Coordination Rules

| Member / Role | Primary Ownership | Concrete Deliverables | Handoff Contract |
|---|---|---|---|
| **Member 1 (You — WorldModelLens & Adapter Lead)** | `LeWMLensAdapter`, encoder/predictor residual hooks, **AdaLN action-patching hook**, Logit-Lens / Tuned-Lens utilities, CEM hook integration. | Clean `WorldModelLens` PR/module + unit tests (`test_lewm_adapter.py`). | Provides Python API consumed by Members 2, 3, and 4. |
| **Member 2 (Simulator Bank & `2610.31716` Reproduction Lead)** | MuJoCo/OGBench state-restoration harness, Reacher (458) & Cube (500) counterfactual banks with Appendix D.4 verification gates, baseline reproduction tables. | `build_bank.py`, `artifacts/banks/*.npz`, verified reproduction table matching `2610.31716`. | Produces `artifacts/banks/*.npz` consumed by Members 3 & 4. |
| **Member 3 (Layer-Wise Localization & Signed Geometry Lead)** | Encoder-depth scale-curvature scan, Predictor-depth raw & Logit/Tuned-Lens Gram + $\kappa$ + gain scan, **Signed Jacobian Alignment** ($\cos_{\text{signed}}$ & per-eigenvector $c_k$), episode-cluster bootstrap CIs. | `localize_layers.py`, `artifacts/caches/*.npz`, main localization & encoder-vs-predictor figures. | Consumes `banks/*.npz`; hands peak-layer circuit targets to Member 4. |
| **Member 4 (Causal Patching, Steering & Closed-Loop CEM Lead)** | AdaLN layer-selective necessity/sufficiency patching, non-oracle calibration-split gain/AdaLN intervention on held-out WAPE, closed-loop CEM ablation/steering on Reacher & Cube, final paper figures/tables. | `adaln_patching.py`, `intervene_cem.py`, `artifacts/patching/*.json`, `artifacts/interventions/*.json`, publication figures. | Consumes `banks/*.npz` + `LeWMLensAdapter`; owns closed-loop & causal figures. |

### Shared Team Engineering Rules
1. **Strict Seed & Bootstrap Parity with `2610.31716`:** Use identical held-out direction seeds (`20261021 + sample_id`, `+ 100000` for Reacher) and 2,000 episode-cluster bootstrap resamples (`seed 42`) so every baseline number is directly comparable to Vasilev & Nayak.
2. **Never Leak Simulator Trace in Interventions:** All calibration-split gain/AdaLN rescaling must fit strictly on training-episode anchors and report WAPE / CEM metrics strictly on held-out test episodes.
3. **Checkpoint & Replay Provenance:** Every `.npz`/`.json` stores git SHA, LeWM checkpoint hash, MuJoCo/OGBench versions, and max replay `qpos/qvel` drift.
4. **Gate Syncs:** Day 3 (Gate 0: Reacher reproduced), Day 6 (Gate 1: Reacher layer curves + AdaLN circuit locked), Day 12 (Gate 2: Cube bank + localization done), Day 18 (Gate 3: causal interventions + CEM complete -> writing freeze).

---

## 6. Target ICWM 2027 Paper Outline (8 Pages)
1. **Introduction:** Black-box action-geometry mismatch in LeWM (`2610.31716`), the unresolved encoder-vs-predictor mystery (Table 6), the sign/control gap (Appendix B), and our WorldModelLens mechanistic localization approach.
2. **Background & Experimental Setup:** Matched finite-scale Gram metric ($D_G, \theta_1, \kappa$, WAPE), LeWM's ViT-tiny + 6-layer AdaLN Transformer architecture, and WorldModelLens hooking primitives.
3. **Where Does Scale Sensitivity Come From? Encoder vs. Predictor Localization:** Depth-wise trace from physical pose $\to$ pixels $\to$ 12 ViT blocks $\to$ SIGReg projector $\to$ 6 AdaLN predictor blocks across $\epsilon \in \{10^{-3}, 3\times 10^{-3}, 10^{-2}\}$.
4. **Closing the Sign Gap: Signed Jacobian & Gain Evolution Across Predictor Depth:** Raw vs. Logit-Lens / Tuned-Lens alignment ($\cos_{\text{signed}}$, per-eigenvector $c_k$, gain $S^{(l)}/S^{\text{env}}$, Cube $\kappa$ amplification).
5. **Causal Localization via AdaLN Action-Path Patching:** Necessity & sufficiency heatmaps across layers 1–6; non-oracle calibration-split gain steering on held-out WAPE; closed-loop CEM verification under peak-layer vs. non-peak-layer ablations.
6. **Discussion & Limitations:** Generalization beyond LeWM (optional Sub-JEPA comparison), single-checkpoint seed variance, and practical implications for action-conditioned JEPA architecture design.
