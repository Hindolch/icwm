"""Stage 4: Mechanistic Depth Pruning, Gain Reallocation & DP-Aware AdaLN-Zero Bounding.

Implements true physical block-skipping on frozen LeWM predictor blocks combined with:
  1. Residual gate / action-path gain reallocation (eta / lambda) onto surviving core blocks.
  2. DP-aware AdaLN-Zero bounding (Huang et al., arXiv:2602.22610):
       - Norm projection on conditioning vector: c_hat = Proj_{||c||_2 <= c_max}(c)
       - Channel-wise smooth bounding on all 6 AdaLN modulation channels
         (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp):
           * `tanh`: B_M^tanh(x) = M * tanh(x / M) (Eq. 6)
           * `soft_clamp_band`: exact identity for |x| <= M*(1 - band_frac),
             C^1-smooth tanh saturation onto [-M, M] for |x| > M*(1 - band_frac) (§4.4.2).
             Preserves exact in-distribution bulk on frozen pretrained weights while
             strictly bounding extreme out-of-distribution modulation tails.

All per-channel bounding and gate-scaling operations are vectorized into single
fused `(1, 1, 6*D)` tensor ops (cached per layer/device/dtype) so pruned + bounded
blocks preserve the real wall-clock speedup of physical block skipping.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from icwm.interventions import compute_null_action_cond

CHANNEL_NAMES: tuple[str, ...] = (
    "shift_msa",
    "scale_msa",
    "gate_msa",
    "shift_mlp",
    "scale_mlp",
    "gate_mlp",
)


def bound_tanh(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """DP-aware AdaLN-Zero smooth tanh bounding: B_M^tanh(x) = M * tanh(x / M)."""
    m_safe = torch.clamp(m, min=1e-6)
    return m_safe * torch.tanh(x / m_safe)


def bound_soft_clamp_band(
    x: torch.Tensor,
    m: torch.Tensor,
    band_frac: float = 0.15,
) -> torch.Tensor:
    """DP-aware AdaLN-Zero `soft_clamp_band` (§4.4.2).

    Exact identity for |x| <= M * (1 - band_frac); C^1-smooth tanh saturation
    into [-M, M] for |x| > M * (1 - band_frac).
    """
    m_safe = torch.clamp(m, min=1e-6)
    core = m_safe * (1.0 - band_frac)
    delta = torch.clamp(m_safe * band_frac, min=1e-6)
    ax = x.abs()
    excess = torch.clamp(ax - core, min=0.0)
    capped = core + delta * torch.tanh(excess / delta)
    return torch.where(ax > core, x.sign() * capped, x)


@torch.inference_mode()
def calibrate_dp_adaln_bounds(
    adapter: Any,
    z_context: torch.Tensor,
    a_actions: torch.Tensor,
    quantile: float = 99.0,
    band_frac: float = 0.15,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Calibrate per-layer DP-aware AdaLN-Zero bounds strictly on a calibration set.

    Parameters
    ----------
    adapter:
        Loaded frozen `LeWMAdapter`.
    z_context:
        Calibration context embeddings of shape `(N, T, D)`.
    a_actions:
        Calibration action sequences of shape `(N, T, D_a)`.
    quantile:
        Target absolute magnitude percentile (e.g. `99.0`).
    band_frac:
        Transition band width fraction for `soft_clamp_band` (default `0.15`).
        `channel_M_soft = raw_q / (1.0 - band_frac)` so exact identity holds up to `raw_q`.
    """
    n_layers = len(adapter.model.predictor.transformer.layers)
    hook_names = (
        ["pred.blocks.0.adaln_cond"]
        + [f"pred.blocks.{l}.adaln_params" for l in range(n_layers)]
    )

    n = int(z_context.shape[0])
    c_norms_list: list[np.ndarray] = []
    params_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in range(n_layers)}

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        _, cache = adapter.run_with_cache(
            z_context[s:e], a_actions[s:e], hook_names=hook_names
        )
        c0 = cache["pred.blocks.0.adaln_cond"][:, -1, :]
        c_norms_list.append(torch.linalg.norm(c0, dim=-1).cpu().numpy())
        for l in range(n_layers):
            p = cache[f"pred.blocks.{l}.adaln_params"][:, -1, :].abs().cpu().numpy()
            params_by_layer[l].append(p)

    c_norms = np.concatenate(c_norms_list, axis=0)
    c_q = float(np.percentile(c_norms, quantile))
    c_max_soft = float(c_q / max(1.0 - band_frac, 1e-3))

    layers_raw_q: dict[str, list[float]] = {}
    layers_soft_m: dict[str, list[float]] = {}
    for l in range(n_layers):
        arr = np.concatenate(params_by_layer[l], axis=0)  # (N, 6*D)
        d = arr.shape[-1] // 6
        q_list, m_list = [], []
        for ci in range(6):
            ch = arr[:, ci * d : (ci + 1) * d]
            q_val = float(np.percentile(ch, quantile))
            q_list.append(q_val)
            m_list.append(float(q_val / max(1.0 - band_frac, 1e-3)))
        layers_raw_q[str(l)] = q_list
        layers_soft_m[str(l)] = m_list

    return {
        "quantile": float(quantile),
        "band_frac": float(band_frac),
        "n_calibration_samples": n,
        "c_norm_p50": float(np.median(c_norms)),
        "c_max_raw": c_q,
        "c_max_soft": c_max_soft,
        "channel_names": list(CHANNEL_NAMES),
        "layers_raw_q": layers_raw_q,
        "layers_soft_m": layers_soft_m,
    }


def _skip_block_forward(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Identity pass physically bypassing attention, MLP, and AdaLN compute."""
    return x


@contextmanager
def pruned_dp_adaln_context(
    adapter: Any,
    keep_layers: Sequence[int],
    c_null: torch.Tensor | None = None,
    action_lam: float = 1.0,
    gate_eta: float = 1.0,
    dp_calibration: Mapping[str, Any] | None = None,
    bound_mode: str = "none",
):
    """Apply physical block pruning + gain reallocation + vectorized DP-aware AdaLN bounding.

    Order of operations on each surviving block `l in keep_layers`:
      1. Pre-hook on `adaLN_modulation`:
           - If `action_lam != 1.0`: `c <- (1 - action_lam) * c_null + action_lam * c`
           - If `bound_mode != "none"`: project `||c||_2 <= c_max`
      2. Post-hook on `adaLN_modulation` (vectorized across all `6*D` dims in one op):
           - If `bound_mode == "soft_clamp_band"`: apply §4.4.2 `soft_clamp_band(out, M_soft)`
           - If `bound_mode == "tanh"`: apply Eq. 6 `bound_tanh(out, M_raw)`
           - If `gate_eta != 1.0`: multiply `gate_msa` and `gate_mlp` channels by `gate_eta`

    Dropped layers (`l not in keep_layers`) have `blk.forward` replaced by an identity pass
    for true wall-clock speedup, and are always restored in `finally`.
    """
    if bound_mode not in ("none", "tanh", "soft_clamp_band"):
        raise ValueError(f"Unsupported bound_mode={bound_mode!r}")
    if bound_mode != "none" and dp_calibration is None:
        raise ValueError("dp_calibration must be provided when bound_mode != 'none'")

    pred_blocks = adapter.model.predictor.transformer.layers
    n_layers = len(pred_blocks)
    keep_set = {int(l) for l in keep_layers}
    for l in keep_set:
        if not (0 <= l < n_layers):
            raise ValueError(f"Layer index {l} out of range [0, {n_layers - 1}]")

    if action_lam != 1.0 and c_null is None:
        c_null = compute_null_action_cond(adapter)

    use_bounds = bound_mode != "none"
    c_max: float | None = None
    band_frac = 0.15
    if use_bounds and dp_calibration is not None:
        band_frac = float(dp_calibration.get("band_frac", 0.15))
        c_max = float(
            dp_calibration["c_max_soft"]
            if bound_mode == "soft_clamp_band"
            else dp_calibration["c_max_raw"]
        )

    saved_forwards: dict[int, Any] = {}
    handles: list[Any] = []

    def _make_pre_hook(lam: float, cmax: float | None):
        ref_cache: dict[tuple[Any, Any], torch.Tensor] = {}

        def _pre(_mod, inp):
            c_in = inp[0]
            c_mod = c_in
            if lam != 1.0:
                key = (c_in.device, c_in.dtype)
                if key not in ref_cache:
                    ref_cache[key] = c_null.to(device=c_in.device, dtype=c_in.dtype)
                ref_base = ref_cache[key]
                t_len = c_in.shape[1]
                if ref_base.shape[1] >= t_len:
                    ref = ref_base[:, :t_len]
                else:
                    pad = ref_base[:, -1:].expand(-1, t_len - ref_base.shape[1], -1)
                    ref = torch.cat([ref_base, pad], dim=1)
                c_mod = (1.0 - lam) * ref + lam * c_mod
            if cmax is not None:
                norm = torch.linalg.norm(c_mod, dim=-1, keepdim=True).clamp(min=1e-8)
                scale = torch.clamp(cmax / norm, max=1.0)
                c_mod = c_mod * scale
            return (c_mod,)

        return _pre

    def _make_post_hook(
        eta: float,
        channel_bounds: list[float] | None,
        mode: str,
        bfrac: float,
    ):
        # Cache vectorized (1, 1, 6*D) tensors per (device, dtype, hidden_dim)
        vec_cache: dict[tuple[Any, Any, int], tuple[torch.Tensor | None, torch.Tensor | None]] = {}

        def _post(_mod, _inp, out: torch.Tensor):
            six_d = out.shape[-1]
            d = six_d // 6
            key = (out.device, out.dtype, d)
            if key not in vec_cache:
                m_full = None
                if channel_bounds is not None:
                    m_ch = torch.tensor(channel_bounds, device=out.device, dtype=out.dtype)
                    m_full = m_ch.repeat_interleave(d).view(1, 1, six_d)
                eta_full = None
                if eta != 1.0:
                    e_ch = torch.tensor(
                        [1.0, 1.0, eta, 1.0, 1.0, eta], device=out.device, dtype=out.dtype
                    )
                    eta_full = e_ch.repeat_interleave(d).view(1, 1, six_d)
                vec_cache[key] = (m_full, eta_full)

            m_full, eta_full = vec_cache[key]
            res = out
            if m_full is not None:
                if mode == "soft_clamp_band":
                    res = bound_soft_clamp_band(res, m_full, band_frac=bfrac)
                else:
                    res = bound_tanh(res, m_full)
            if eta_full is not None:
                res = res * eta_full
            return res

        return _post

    try:
        for l in range(n_layers):
            blk = pred_blocks[l]
            if l not in keep_set:
                saved_forwards[l] = blk.forward
                blk.forward = _skip_block_forward
            else:
                if action_lam != 1.0 or c_max is not None:
                    handles.append(
                        blk.adaLN_modulation.register_forward_pre_hook(
                            _make_pre_hook(float(action_lam), c_max)
                        )
                    )
                ch_bounds = None
                if use_bounds and dp_calibration is not None:
                    table = (
                        dp_calibration["layers_soft_m"]
                        if bound_mode == "soft_clamp_band"
                        else dp_calibration["layers_raw_q"]
                    )
                    ch_bounds = [float(v) for v in table[str(l)]]
                if gate_eta != 1.0 or ch_bounds is not None:
                    handles.append(
                        blk.adaLN_modulation.register_forward_hook(
                            _make_post_hook(float(gate_eta), ch_bounds, bound_mode, band_frac)
                        )
                    )
        yield adapter
    finally:
        for h in handles:
            h.remove()
        for l, orig_fwd in saved_forwards.items():
            pred_blocks[l].forward = orig_fwd


def make_pruning_spec(
    name: str,
    keep_layers: Sequence[int],
    *,
    action_lam: float = 1.0,
    gate_eta: float = 1.0,
    bound_mode: str = "none",
    group: str = "pruning",
) -> dict[str, Any]:
    """Create a JSON-serializable Stage 4 pruning/DP-AdaLN experiment spec."""
    kept = [int(l) for l in keep_layers]
    return {
        "name": str(name),
        "keep_layers": kept,
        "n_layers": len(kept),
        "pruned_pct": round((1.0 - len(kept) / 6.0) * 100.0, 1),
        "action_lam": float(action_lam),
        "gate_eta": float(gate_eta),
        "bound_mode": str(bound_mode),
        "group": str(group),
    }


@contextmanager
def pruning_context_from_spec(
    adapter: Any,
    spec: Mapping[str, Any],
    c_null: torch.Tensor | None = None,
    dp_calibration: Mapping[str, Any] | None = None,
):
    """Apply a Stage 4 pruning spec created by `make_pruning_spec`."""
    with pruned_dp_adaln_context(
        adapter,
        keep_layers=spec["keep_layers"],
        c_null=c_null,
        action_lam=float(spec.get("action_lam", 1.0)),
        gate_eta=float(spec.get("gate_eta", 1.0)),
        dp_calibration=dp_calibration if spec.get("bound_mode", "none") != "none" else None,
        bound_mode=str(spec.get("bound_mode", "none")),
    ):
        yield adapter


def build_stage4_reacher_specs() -> list[dict[str, Any]]:
    """Priority-ordered Stage 4 closed-loop CEM pruning + DP-aware AdaLN specs.

    Ordered so the core scientific comparisons finish first even on partial runs:
      1. base_6L_vanilla                 (full 6L reference)
      2. prune4L_keep1234_eta1p35_soft   (33% pruned + gain reallocation + DP soft_clamp_band)
      3. prune3L_keep234_eta1p75_soft    (50% pruned + gain reallocation + DP soft_clamp_band)
      4. prune3L_ctrl015_eta2p20         (50% pruned outer control: proves {2,3,4} irreplaceable)
      5. prune3L_keep234_raw             (50% pruned uncompensated: proves gain recovery)
      6. prune3L_keep234_eta1p75         (50% pruned unbounded: isolates DP soft_clamp_band delta)
      7. prune4L_keep1234_eta1p35        (33% pruned unbounded: isolates DP soft_clamp_band delta)
      8. base_6L_dp_soft                 (full 6L + DP soft_clamp_band: isolates DP at 6L)
    """
    return [
        make_pruning_spec("base_6L_vanilla", [0, 1, 2, 3, 4, 5], group="baseline"),
        make_pruning_spec(
            "prune3L_keep234_eta1p75_soft",
            [2, 3, 4],
            gate_eta=1.75,
            bound_mode="soft_clamp_band",
            group="prune3L_core",
        ),
        make_pruning_spec(
            "prune4L_keep1234_eta1p35_soft",
            [1, 2, 3, 4],
            gate_eta=1.35,
            bound_mode="soft_clamp_band",
            group="prune4L",
        ),
        make_pruning_spec(
            "prune3L_ctrl015_eta2p20",
            [0, 1, 5],
            gate_eta=2.20,
            bound_mode="none",
            group="prune3L_control",
        ),
        make_pruning_spec(
            "prune3L_keep234_raw",
            [2, 3, 4],
            gate_eta=1.0,
            bound_mode="none",
            group="prune3L_core",
        ),
        make_pruning_spec(
            "prune3L_keep234_eta1p75",
            [2, 3, 4],
            gate_eta=1.75,
            bound_mode="none",
            group="prune3L_core",
        ),
        make_pruning_spec(
            "prune4L_keep1234_eta1p35",
            [1, 2, 3, 4],
            gate_eta=1.35,
            bound_mode="none",
            group="prune4L",
        ),
        make_pruning_spec(
            "base_6L_dp_soft",
            [0, 1, 2, 3, 4, 5],
            gate_eta=1.0,
            bound_mode="soft_clamp_band",
            group="baseline",
        ),
    ]
