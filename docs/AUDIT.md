 1. Audit of WorldModelLens Today

  • No LeWM support exists yet: There are 0 references in world_model_lens/ to lewm, adaln, sigreg, logit_lens,
  tuned_lens, or action-Jacobian / Gram analysis. WorldModelLens is also not yet installed into D:\ICWM\.venv.
  • How existing JEPA adapters work (and why LeWM is different):
      • The library has IJEPAAdapter and VJEPAAdapter under WorldModelFamily.JEPA, registered via
      WorldModelLens/world_model_lens/backends/registry.py and subclassing BaseModelAdapter + HookedRootModule.
      • Both I-JEPA and V-JEPA are action-free, masked-patch JEPAs (uses_actions=False, EMA target_encoder,
      context_ids/target_ids). In fact, ForwardRunner currently sends any WorldModelFamily.JEPA model into
      _run_forward_patch_axis, which assumes masked spatial patches.
      • LeWM is an action-conditioned temporal autoregressive JEPA: CLS-token ViT-tiny + SIGReg BN-MLP projector,
      action_encoder, a 6-layer AdaLN-zero causal Predictor, BN-MLP pred_proj, and rollout/get_cost for CEM planning.
  • What existing analysis/patching modules cover vs. miss:
      • WorldModelLens/world_model_lens/probing/geometry.py has trajectory PCA, curvature, and temporal coherence —
      no finite-difference action Jacobians, action Grams (G = J^⊤J), κ, eigenspace angles, signed Jacobian alignment
      (cos_{signed}, cₖ), or held-out WAPE.
      • WorldModelLens/world_model_lens/patching/path_patching.py implements I-JEPA inter-batch patch swapping on
      attn/mlp — no layer-selective AdaLN conditioning-path patching (clamping/replacing per-layer action
      conditioning cₗ or modulating AdaLN gates αₗ).
      • WorldModelLens/world_model_lens/hub/model_hub.py has IRIS, I-JEPA, V-JEPA, DreamerV3 — no lewm-* entries.

  ──────
  2. Proposed Foundation to Build in WorldModelLens First

  1. Editable install into .venv: Install D:\ICWM\WorldModelLens with --no-deps so it never disturbs our pinned
  torch==2.14.1+cu126, mujoco==3.11.0, and dm-control==1.0.44.
  2. Backend Adapter — world_model_lens/backends/lewm_adapter.py (registered as "lewm" under WorldModelFamily.JEPA
  with supports_planning=True, exported in backends/__init__.py, __init__.py, and WorldModelConfig):
      • LeWMAdapter.from_checkpoint(ckpt_dir, device=...) loading official HF config.json + weights.pt strictly
      (including automatic transformers v4→v5 ViT key remapping).
      • Exact hook points matching RESEARCH.md:70-78:
          • Encoder: enc.patch_embed, enc.blocks.{0..11} (CLS + full tokens), enc.norm, enc.proj
          • Action encoder: act.embed
          • Predictor: pred.in_proj, pred.blocks.{0..5}.adaln_cond, pred.blocks.{0..5}.adaln_params (shift/scale/gate
          for MSA & MLP), pred.blocks.{0..5}.attn_out, pred.blocks.{0..5}.mlp_out, pred.blocks.{0..5}.resid_post,
          pred.norm, pred.out_proj
      • Core interpretability primitives on the adapter:
          • run_with_cache(pixels_or_z, actions, hook_names) — caches any subset of encoder/predictor hooks in one
          batched pass.
          • logit_lens(h_l) — projects any intermediate predictor residual stream h_l through frozen pred.norm +
          pred.out_proj into the shared 192-d target embedding space.
          • run_adaln_patch(z_hist, a_base, a_patch, patch_layers, gate_scales=None) — layer-selective AdaLN action-
          path patching (necessity, sufficiency, prefix/suffix curves, plus gate-scaling steering αₗ ← ηₗαₗ).
          • Native rollout / get_cost passthrough with active hooks/interventions so the same adapter plugs directly
          into swm.solver.CEMSolver for Stage 3 closed-loop experiments.
      • Guard ForwardRunner so action-conditioned temporal JEPAs don't fall into I-JEPA's spatial patch-masking
      branch.
  3. Reusable Analysis Module — world_model_lens/analysis/action_geometry.py (works across Reacher, Cube, Push-T, and
  future Sub-JEPA checkpoints):
      • Local action-geometry metrics (D_G, θ₁, top-k principal angles, κ, gain ratio, held-out WAPE, calibration
      refs, episode-cluster bootstrap CIs).
      • Signed Jacobian alignment: cos_{signed}(J^{(l)}, J^{env}) and per-eigenvector cₖ^{(l)} (closing Appendix B).
      • AffineTunedLens: calibration-split affine readout Wₗh^{(l)} + bₗ → zₜ₊₁ (control for Logit-Lens).
      • AdaLN Patching Evaluator: runs necessity, sufficiency, and prefix/suffix curves over pred.blocks.{0..5}.
  4. Unit Tests — WorldModelLens/tests/test_lewm_adapter.py:
      • Bit-exact equivalence (max_abs_diff < 1e-6) against native LeWM.encode, predict, rollout, and get_cost on
      D:\ICWM\lewm-reacher.
      • Hook verification on all 12 encoder + 6 predictor blocks + zero lingering handles after context exit.
      • Patching invariants: patch_layers=[] matches a_base (diff == 0), patch_layers=[0..5] matches a_patch (diff ==
      0).
      • Sign-flip unit test (J_{model} = -J_{env} ⟹ D_G = 0, cos_{signed} = -1).
