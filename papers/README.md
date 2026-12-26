# Recent JEPA / SIGReg World Model Papers (2026)

This folder stores five 2026 arXiv papers overlapping with **LeJEPA** (Balestriero & LeCun, 2025) and **LeWorldModel / LeWM** (Maes et al., 2026) on isotropic Gaussian regularization (SIGReg), subspace decomposition, temporal-distance planning, linear identifiability, and Active Inference (VFE/EFE) analyses.

> **arXiv Terms & License Notice:** Papers were retrieved from arXiv respecting arXiv's Terms of Use (<https://info.arxiv.org/help/api/index.html>). Please check each paper's individual arXiv license before redistributing or reusing its contents.

## Stored Files

| # | Short Name | File | arXiv URL | Official Code / Checkpoints |
|---|---|---|---|---|
| 1 | **Sub-JEPA** | `Sub-JEPA_2605.09241.pdf` | <https://arxiv.org/abs/2605.09241> | Code: <https://github.com/intcomp/sub-jepa> · Checkpoints: Hugging Face (`intcomp/sub-jepa`) |
| 2 | **SD-JEPA** | `SD-JEPA_2605.31111.pdf` | <https://arxiv.org/abs/2605.31111> | Code: <https://github.com/LucasStill/SD-JEPA> · Checkpoints: Training scripts/configs only (no separate pre-trained weights hub release confirmed) |
| 3 | **TD-JEPA / Progress-JEPA** | `TD-JEPA_2607.25337.pdf` | <https://arxiv.org/abs/2607.25337> | Code: <https://github.com/HKBU-KnowComp/Progress-JEPA> (earlier versions: `HKBU-KnowComp/Temporal-Distance-JEPA`) · Checkpoints: Training/eval scripts + LeWM-format local checkpoints |
| 4 | **Klindt et al. (2026)** | `Klindt_etal_LeJEPA_Identifiability_2605.26379.pdf` | <https://arxiv.org/abs/2605.26379> | Code & Lean 4 proofs: <https://github.com/klindtlab/lejepa-identifiability> · Checkpoints: Simulation code & Lean proofs (no pretrained world-model weights) |
| 5 | **Arnez & Gomez-Villa (2026)** | `Arnez_GomezVilla_SIGReg_VFE_2607.13612.pdf` | <https://arxiv.org/abs/2607.13612> | Lean 4 proofs: <https://github.com/FabioArnez/sigreg-vfe-correspondence-lean> · Checkpoints: N/A (purely theoretical paper) |

Metadata JSON: `arxiv_metadata.json`

---

## Detailed Paper Summaries

### 1. Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models
- **Authors / Date:** Kai Zhao, Dongliang Nie, Yuchen Lin, Zhehan Luo, Yixiao Gu, Deng-Ping Fan, Dan Zeng (May 2026, `arXiv:2605.09241v1`)
- **Exact Regularization & Planning Objective:**
  - Keeps LeWM's encoder-predictor backbone ($D=192$) and CEM latent-$\ell_2$ planner, replacing full-space SIGReg with **Multi-Subspace Gaussian Regularization** over $K$ frozen row-orthonormal random projections $\{P_k \in \mathbb{R}^{d_s \times D}\}_{k=1}^K$ ($d_s = \lfloor D/K \rceil$, constructed via QR decomposition of random Gaussian matrices and kept frozen):
    $$Z^{(k)} = Z P_k^\top \in \mathbb{R}^{N \times B \times d_s}, \qquad z_{n,b}^{(k,m)} = \langle Z_{n,b,:}^{(k)}, u^{(m)} \rangle, \quad u^{(m)} \sim \text{Unif}(\mathbb{S}^{d_s-1})$$
    $$\mathcal{L}_{\text{reg}} = \frac{1}{KM}\sum_{k=1}^K \sum_{m=1}^M T\!\left(\{z_{n,b}^{(k,m)}\}_{n=1,b=1}^{N,B}\right), \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pred}}(\hat{z}_{t+1}, z_{t+1}) + \lambda \mathcal{L}_{\text{reg}}(Z)$$
    where $T$ is the univariate Epps–Pulley normality statistic and $\mathcal{L}_{\text{pred}}$ is MSE.
- **Official Code / Checkpoints:** GitHub `https://github.com/intcomp/sub-jepa`; pretrained checkpoints available on Hugging Face (`hf download intcomp/sub-jepa`).
- **Stated Limitations (Over-Complete Latent Spaces & Controllable Distractors):**
  - *Over-complete latent spaces:* Explicitly targets LeWM's ambient-vs-intrinsic dimension mismatch (showing lower effective rank correlates with planning gains), **but** aggressive partitioning causes severe collapse when $d_s$ becomes too narrow (e.g., PushT drops from 89.0% at $K=16, d_s=12$ to 28.0% at $K=32, d_s=6$ and 9.0% at $K=64, d_s=3$) due to unreliable normality estimates in very low-dimensional subspaces. Linear decodability of rotational quantities (PushT block angle) slightly degrades relative to LeWM due to angular fragmentation across subspaces, and optimal $K$ is task-dependent.
  - *Controllable distractors:* Not discussed or tested (all four benchmarks—Two-Room, Reacher, PushT, OGB-Cube—are distractor-free).

---

### 2. Subspace-Decomposed JEPAs: Disentangling Progression and Content in Latent World Models (SD-JEPA)
- **Authors / Date:** Lucas Thil, Jesse Read, Rim Kaddah, Guillaume Doquet (May 2026; v3 Oct 2026, `arXiv:2605.31111v3`)
- **Exact Regularization & Planning Objective:**
  - Splits LeWM's $D=192$ latent into orthogonal blocks $z_t = [z_t^{\text{prog}}; z_t^{\text{cont}}]$ with $z_t^{\text{prog}} \in \mathbb{R}^k$ ($k \in \{2,4,8\}$, 1–4% of latent) and $z_t^{\text{cont}} \in \mathbb{R}^{D-k}$:
    $$\mathcal{L}_{\text{SD}} = \mathcal{L}_{\text{pred}}(z) + \lambda_S\,\text{SIGReg}(z^{\text{cont}}) + \lambda_T\,\mathcal{L}_{\text{trip}}(z^{\text{prog}})$$
    $$\mathcal{L}_{\text{trip}}(z^{\text{prog}}) = \mathbb{E}_{(a,p,n)}\!\left[\max\!\left(0,\, m - \cos(z_a^{\text{prog}}, z_p^{\text{prog}}) + \cos(z_a^{\text{prog}}, z_n^{\text{prog}})\right)\right]$$
    with $\lambda_S = 0.09$, $\lambda_T = 0.10$, margin $m = 0.2$, anchor $a$ = middle frame of 4-frame window, positive $p$ = next frame, negative $n$ = same position in another trajectory in the batch.
  - **Planning:** Unchanged LeWM CEM planner using content-block MSE $\|\hat{z}_H^{\text{cont}} - z_g^{\text{cont}}\|_2^2$ (default) or full-latent MSE $\|\hat{z}_H - z_g\|_2^2$. Progression angle $\theta_t = \text{atan2}(z_{t,2}^{\text{prog}}, z_{t,1}^{\text{prog}})$ serves as a readout/surprise anchor; angular planning costs, polar predictor conditioning, and explicit straightening on full $z$ all hurt or failed to improve planning (App. D).
- **Official Code / Checkpoints:** GitHub `https://github.com/LucasStill/SD-JEPA` (built on LeWM/Hydra); local checkpoint generation via `train.py` (`$STABLEWM_HOME/checkpoints/`), no standalone pre-trained Hugging Face weight pack advertised.
- **Stated Limitations (Over-Complete Latent Spaces & Controllable Distractors):**
  - *Over-complete latent spaces:* Optimal $k$ must be selected per environment; if $k$ is too large, $z^{\text{prog}}$ absorbs scene content and pollutes $(\theta_t, r_t)$ (App. A.5). They do not verify that $z^{\text{cont}}$ is free of progression information (Sec. 8). Pooled cross-episode linear probes overfit catastrophically on the 184-d $z^{\text{cont}}$ ($R^2=-1.762$) and 192-d full $z$ ($R^2=-1.777$), and $\theta_t$ is not calibrated across episodes. Applying triplet or straightening losses on the full latent conflicts with SIGReg on $z^{\text{cont}}$.
  - *Controllable distractors:* Not evaluated in training/planning. Perturbation tests (Sec. 7.4, App. F–G) only apply post-hoc exogenous swaps, splices, single-frame teleports, frame reversals, and action shuffles (where $z$-MSE outperforms $|\Delta\theta_t|$). Also explicitly fails on purely exploratory rollouts lacking episodic progression or tasks with branching multi-goal structure (App. A.5).

---

### 3. Progress-JEPA (formerly Temporal-Distance JEPA / TD-JEPA): Plan-Aware Representation Learning for Latent World Model Predictive Control
- **Authors / Date:** Jiaxin Bai, Jiaxuan Xiong (Jul 2026; v4 Dec 2026, accepted at KDD 2027, `arXiv:2607.25337v4`)
- **Exact Regularization & Planning Objective:**
  - Retains LeWM's ViT-tiny encoder, action-conditioned predictor ($D=192$), and SIGReg ($\lambda_{\text{sig}}=0.09$), adding a Metric Residual Network (MRN) directed cost head $d_\psi(z_s, z_g)$ and horizon-aligned rollout consistency ($H=5$):
    $$d_\psi(z_s, z_g) = \|\phi_{\text{sym}}(z_s) - \phi_{\text{sym}}(z_g)\|_2 + \max_k \operatorname{ReLU}\!\left(\phi_{\text{asym},k}(z_s) - \phi_{\text{asym},k}(z_g)\right)$$
    $$\mathcal{L}_{\text{td}} = \mathbb{E}_{i<j}\!\left[\rho\!\left(d_\psi(z_i, z_j) - (j - i)\right)\right] + \mathbb{E}_{i, g' \sim \mathcal{N}}\!\left[\operatorname{ReLU}\!\left(m - d_\psi(z_i, z_{g'})\right)\right]$$
    $$\mathcal{L}_{\text{roll}} = \frac{1}{H}\sum_{h=1}^H \|\hat{z}_{t+h} - \operatorname{sg}(z_{t+h})\|_2^2, \qquad \mathcal{L} = \mathcal{L}_{\text{pred}} + \lambda_{\text{roll}}\mathcal{L}_{\text{roll}} + \lambda_{\text{td}}\mathcal{L}_{\text{td}} + \lambda_{\text{sig}}\operatorname{SIGReg}(z)$$
    with $\rho$ = Smooth L1, cross-trajectory negative permutation $\mathcal{N}$, margin $m = \eta(T-1)$, $\lambda_{\text{roll}}=0.5$, $\lambda_{\text{td}}=1.0$, $\lambda_{\text{sig}}=0.09$.
  - **Planning:** Dual-role CEM/iCEM planning minimizing $a_{1:H}^\star = \arg\min_{a_{1:H}} c(\hat{z}_H(a_{1:H}), z_g)$, where $c = d_\psi$ for topology-dominated tasks (Two-Room, Reacher) and $c = \ell_2$ on the temporally shaped checkpoint for contact-rich tasks (Push-T, OGB-Cube), or diagnostic blend $(1-\alpha)d_\psi + \alpha\ell_2$.
- **Official Code / Checkpoints:** GitHub `https://github.com/HKBU-KnowComp/Progress-JEPA` (v1–v3 repo: `https://github.com/HKBU-KnowComp/Temporal-Distance-JEPA`), built on LeWM (`$STABLEWM_HOME`); provides full training/evaluation recipes (reuses released LeWM Push-T checkpoint for baseline comparison; lab datasets hosted under `HKBU-KnowComp` on Hugging Face).
- **Stated Limitations (Over-Complete Latent Spaces & Controllable Distractors):**
  - *Over-complete latent spaces & cost geometry:* Does not directly analyze ambient-vs-intrinsic latent dimensionality ($D=192$ fixed), but demonstrates that high temporal-rank accuracy ($\rho \approx 0.91\text{–}0.95$) does **not** translate to contact-rich planning: pure $d_\psi$ fails heavily post-contact on Push-T (69.0% vs. 86.0% for latent $\ell_2$), and neither fixed blends nor hard/soft contact gates recover pure $\ell_2$, requiring per-task or validation-based cost selection. Cross-trajectory hinge negatives admit false negatives when distinct trajectories share reachable states, and step count $\tau(i,j)=j-i$ is only an upper bound on shortest-path distance $D^\star$.
  - *Controllable distractors:* Not evaluated or modeled (uses clean, distractor-free LeWM offline datasets).

---

### 4. When Does LeJEPA Learn a World Model?
- **Authors / Date:** David Klindt, Yann LeCun, Randall Balestriero (May 2026; v2 Nov 2026, NeurIPS 2026 camera-ready, `arXiv:2605.26379v2`)
- **Exact Regularization & Planning Objective:**
  - Idealized LeJEPA population objective on composed map $h = f \circ g : \mathbb{R}^N \to \mathbb{R}^N$ over Ornstein–Uhlenbeck positive pairs $z' = \rho z + \sqrt{1-\rho^2}\eta$ ($\eta \sim \mathcal{N}(0, I_N)$):
    $$\min_h \mathcal{L}(h) = \mathbb{E}\!\left[\|h(z') - h(z)\|^2\right] \quad \text{s.t.} \quad h(z) \sim \mathcal{N}(0, I_N)$$
    empirically trained as $\mathcal{L} = \lambda \mathcal{L}_{\text{SIG}} + (1-\lambda)\mathcal{L}_{\text{inv}}$.
  - **Main Theoretical Guarantees (machine-verified in Lean 4):**
    - *Thm. 1 (Linear Identifiability):* $\mathcal{L}(h) \ge 2(1-\rho)N$ with equality iff $h(z) = Qz$, $Q \in O(N)$ (via Hermite/Mehler spectral decomposition where degree-$d$ harmonics attenuate as $\rho^d$).
    - *Thm. 2 (Gaussian Uniqueness):* Among stationary, independent, additive-noise worlds, linear identifiability holds iff $z$ is Gaussian (Sturm–Liouville converse).
    - *Thm. 3 (Approximate Identifiability):* Under alignment gap $\delta$ and covariance error $\varepsilon = \|\operatorname{Cov}(h(z)) - I_N\|_F$, $\mathbb{E}[\|h(z)-Qz\|^2] \le D + (\varepsilon + D)^2$ with $D = \delta/(2\rho(1-\rho))$.
    - *Thm. 4 (Optimal Latent Planning):* For any $O(N)$-invariant stage/terminal costs $\ell(Rz,a)=\ell(z,a)$, $\ell_T(Rz)=\ell_T(z)$ (e.g., Euclidean goal-reaching, LQR), optimal values and plans coincide: $\hat{V}^\star(h(z_0)) = V^\star(z_0)$ and $\hat{a}_{1:T}^\star(h(z_0)) = a_{1:T}^\star(z_0)$.
- **Official Code / Checkpoints:** GitHub `https://github.com/klindtlab/lejepa-identifiability` (Lean 4 proofs compiling with zero `sorry` on Lean v4.28.0 + Mathlib, plus simulation/experiment scripts; no large pre-trained world-model weight checkpoints).
- **Stated Limitations (Over-Complete Latent Spaces & Controllable Distractors):**
  - *Over-complete latent spaces (explicitly analyzed in Sec. 6.5 & App. H.13):* All main theorems assume matched dimension $M=N$. For over-complete encoders ($M > N$), recovery $R^2(h \to z)$ saturates near 1, but behavior is mixing-dependent: on RealNVP ($N=8$), surplus dimensions collapse ($PR \approx N$, with some seeds losing a latent at $M=32,64$), whereas on the spiral mixing ($N=2$), **surplus dimensions fill with nonlinear functions of $z$** (encoding $R^2(z \to h)$ drops to $0.61\text{–}0.73$, $PR \approx 4$). Furthermore, when batch size $B < N$ (e.g., $N=4096, B=256$), batch statistics become rank-deficient and SIGReg/VICReg recovery collapses unless batch size is increased. For nonlinear MLP predictors (App. H.14), no theorem prevents an expressive predictor from absorbing nonlinear distortions of $h$.
  - *Controllable distractors & dynamics (explicitly scoped in Sec. 7–8, App. D.2 & F):* Theorems cover passive state-encoder identifiability only, not action-conditioned transition identifiability (Reacher experiments explicitly fix the target to remove it as a confound). Crucially, App. F proves **anisotropic transition rates** ($\max_\alpha K_\alpha \ge 2\min_\beta K_\beta$) break simultaneous identifiability—the encoder recovers higher Hermite harmonics of slow variables instead of the linear first harmonic of faster variables (implying slow distractors/nuisances can displace faster controllable factors). Real goal-directed RL trajectories on Reacher also break identifiability ($R^2 \le 0.50$) due to non-Gaussianity, anisotropy, and low-entropy policy marginals.

---

### 5. The SIGReg Objective as Variational Free Energy: A Theoretical Active-Inference Account of JEPA World Models
- **Authors / Date:** Fabio Arnez, Alexandra Gomez-Villa (Jul 2026, `arXiv:2607.13612v1`)
- **Exact Regularization & Planning Objective:**
  - Formalizes LeJEPA/LeWM under a constant-noise encoder $Z = f_\phi(X) + \epsilon$ ($\epsilon \sim \mathcal{N}(0, \sigma_{\text{noise}}^2 I_d)$, $C_\epsilon = \frac{d}{2}\ln(2\pi e\sigma_{\text{noise}}^2)$) as a **SIGReg-modular Variational Free Energy**:
    $$\mathcal{F}_{\text{SIG-mod}} = \frac{1}{2\sigma^2}\|\hat{z}_t - z_t\|_2^2 + C_{\text{KL}} - \lambda I^\star\!\left[1 - \operatorname{SIGReg}_T(\mathcal{A}, \{z_n\})\right]$$
    which matches $\mathcal{L}_{\text{LeJEPA}} = \|\hat{z}_t - z_t\|_2^2 + \lambda_{\text{SIG}}\operatorname{SIGReg}_T$ up to constants with $\lambda_{\text{SIG}} = 2\sigma^2 \lambda I^\star$ and $I^\star = \frac{d}{2}\ln(2\pi e c/d) - C_\epsilon$. When SIGReg enforces $p_Z = \mathcal{N}(0, \frac{c}{d}I_d)$, the prior-miscalibration gap $\Delta_{\text{SIG}} = 0$, giving exact Information Bottleneck and preserved AIF surprise bound $\mathcal{F}_{\text{SIG-mod}} = \mathcal{F}^+ \ge -\ln p(x)$ (unlike upper-bound proxies VICReg/LogDet, which are unsafe and retain $O(\delta^2)$ anisotropy error).
  - **Multi-Step Planning / Expected Free Energy (EFE) Objective:**
    $$G_\pi^{\text{full}} = \underbrace{\frac{1}{2\sigma_g^2}\sum_\tau \|z_\tau - z_g\|_2^2}_{\text{pragmatic value } (\propto C_{\text{goal}})} - \underbrace{\sum_\tau \left[h(Z_\tau \mid \pi) - C_\epsilon\right]}_{\text{state epistemic (absent in JEPA)}} - \underbrace{\frac{1}{2\sigma^2}\sum_\tau\sum_j \operatorname{Var}_k[P_j^k]}_{\text{param. info gain } (\propto C_{\text{unc}})} + \text{const.}$$
    plus an amortised policy objective $\mathcal{L}_\pi = \mathbb{E}_{a\sim\pi_\phi}[\sum_\tau \gamma^\tau G_\pi^{\text{SIG},(\tau)}] - \frac{1}{\zeta}H[\pi_\phi]$ generalizing CEM ($\zeta \to \infty$) and MPPI ($\zeta = 1/\lambda$).
- **Official Code / Checkpoints:** GitHub `https://github.com/FabioArnez/sigreg-vfe-correspondence-lean` (Lean 4 v4.32.0 + Mathlib formal verification of 37 declarations across 746 lines, zero `sorry`, 1 axiom: Hadamard's determinant inequality). Purely theoretical paper—no neural network training code or checkpoints (empirical tests of TP1–TP5 deferred to separate work).
- **Stated Limitations (Over-Complete Latent Spaces & Controllable Distractors):**
  - *Over-complete latent spaces (explicitly flagged in Sec. 4.6 & Sec. 5.1):* The latent-distance pragmatic-value precondition imports Klindt et al.'s identifiability theorem, which is proven **only for matched dimension** ($d=n$), whereas LeWorldModel operates at $d=192 \gg n$. In the over-complete regime, driving $p_Z$ to an isotropic Gaussian does **not** fix which subspace carries the true world latents; whether SIGReg yields usable approximate identifiability there is explicitly stated as an unproven open problem. Also, the finite-sample rate $O(M^{-2\alpha/(d-1)} + N^{-1/2})$ relies on a qualitative-only Cramér–Wold step with implicit $d$-dependent constants, and scaling to $d \ge 1024$ is unverified.
  - *Controllable distractors & planning gaps:* Does not directly model visual/controllable distractors, but highlights two structural control limitations: (i) **State-epistemic gap** (Prop. 6)—no current JEPA computes the policy-conditioned future-state entropy $h(Z_\tau \mid \pi) - C_\epsilon$ (SIGReg only enforces the training-time *marginal* $h(Z)$, which says nothing about whether a policy explores or collapses into a region); (ii) **Symmetric pragmatic value vs. irreversible dynamics** (Sec. 5.1)—symmetric Euclidean terminal cost only proxies cost-to-go when dynamics are approximately reversible, whereas optimal goal-reaching cost-to-go under irreversible transitions is an asymmetric quasimetric.
