"""Environment-agnostic AdaLN causal intervention primitives for Stage 3 CEM experiments.

Provides cleanly dissociated causal interventions on any frozen ``LeWMAdapter``:
  - ``action_clamp``: replaces ``c_l(a) -> c_l(0)`` (dataset mean action in normalized
    space) at selected predictor blocks, isolating **action processing** while keeping
    each block's attention, MLP, and baseline state dynamics intact.
  - ``action_scale``: interpolates ``c_l(lambda) = (1 - lambda) c_l(0) + lambda c_l(a)``
    for smooth dose-response (``0 <= lambda < 1``) or pure action amplification (``lambda > 1``).
  - ``block_ablate``: zeroes ``gate_msa`` and ``gate_mlp`` at selected predictor blocks
    (pure skip connection — removes BOTH action processing and general state computation).
  - ``gate_scale``: scales ``gate_msa, gate_mlp <- eta * gate`` (matches offline steering).

All context managers hook directly onto ``adapter.model`` (the exact module shared by
``swm.solver.CEMSolver``) and guarantee zero lingering hooks upon exit.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn


def count_active_hooks(module: nn.Module) -> int:
    """Return total active forward + forward-pre hooks on a module tree."""
    total = 0
    for m in module.modules():
        total += len(m._forward_hooks) + len(m._forward_pre_hooks)
    return total


@torch.inference_mode()
def compute_null_action_cond(adapter: Any, seq_len: Optional[int] = None) -> torch.Tensor:
    """Compute AdaLN conditioning tensor ``c_null`` for the neutral zero normalized action.

    In LeWM's ``StandardScaler`` coordinates, ``0.0`` is the exact training-set mean action.
    Returns shape ``(1, T, D_cond)`` on the adapter's device & dtype.
    """
    model = adapter.model
    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    t_len = int(seq_len or getattr(model.predictor, "num_frames", 3))
    d_action = int(adapter.config.d_action)

    a_zero = torch.zeros(1, t_len, d_action, device=device, dtype=dtype)
    c_raw = model.action_encoder(a_zero)
    cond_proj = getattr(model.predictor.transformer, "cond_proj", None)
    c_null = cond_proj(c_raw) if cond_proj is not None else c_raw
    return c_null.detach()


@contextmanager
def adaln_action_scale_intervention(
    adapter: Any,
    layer_lambdas: Mapping[int, float],
    c_null: Optional[torch.Tensor] = None,
):
    """Interpolate AdaLN action conditioning ``c_l <- (1 - lam) * c_null + lam * c_in``.

    * ``lam = 0.0``: exact Action-Path Clamp (removes action sensitivity only).
    * ``lam = 1.0``: exact identity (no-op).
    * ``0 < lam < 1``: smooth partial action damping.
    * ``lam > 1``: pure action-path amplification.
    """
    if c_null is None:
        c_null = compute_null_action_cond(adapter)

    handles: List[Any] = []
    pred_blocks = adapter.model.predictor.transformer.layers

    def _make_interp_pre_hook(lam: float):
        def _pre(_mod, inp):
            c_in = inp[0]
            t_len = c_in.shape[1]
            ref = c_null[:, :t_len]
            if ref.shape[1] < t_len:
                # Pad by repeating the last neutral frame if rollout window > num_frames
                pad = ref[:, -1:].expand(-1, t_len - ref.shape[1], -1)
                ref = torch.cat([ref, pad], dim=1)
            ref = ref.to(device=c_in.device, dtype=c_in.dtype).expand(c_in.shape[0], -1, -1)
            if lam == 0.0:
                return (ref,)
            if lam == 1.0:
                return (c_in,)
            return ((1.0 - lam) * ref + lam * c_in,)

        return _pre

    try:
        for layer_idx, lam in layer_lambdas.items():
            block = pred_blocks[int(layer_idx)]
            handles.append(
                block.adaLN_modulation.register_forward_pre_hook(_make_interp_pre_hook(float(lam)))
            )
        yield adapter
    finally:
        for h in handles:
            h.remove()


@contextmanager
def adaln_intervention_from_spec(
    adapter: Any,
    spec: Mapping[str, Any],
    c_null: Optional[torch.Tensor] = None,
):
    """Unified context manager driven by a JSON-serializable intervention spec.

    Supported ``spec["kind"]`` values:
      - ``"baseline"``: no intervention
      - ``"action_clamp"``: ``layers`` clamped to neutral action ``c_null`` (``lam = 0.0``)
      - ``"action_scale"``: ``layers`` interpolated with ``strength`` (``lambda``)
      - ``"block_ablate"``: ``layers`` have ``gate_msa = gate_mlp = 0.0``
      - ``"gate_scale"``: ``layers`` have ``gate_msa, gate_mlp`` multiplied by ``strength`` (``eta``)
    """
    kind = str(spec.get("kind", "baseline"))
    layers = [int(l) for l in spec.get("layers", [])]

    if kind == "baseline" or not layers:
        yield adapter
        return

    if kind == "action_clamp":
        with adaln_action_scale_intervention(
            adapter, {l: 0.0 for l in layers}, c_null=c_null
        ):
            yield adapter
        return

    if kind == "action_scale":
        lam = float(spec["strength"])
        with adaln_action_scale_intervention(
            adapter, {l: lam for l in layers}, c_null=c_null
        ):
            yield adapter
        return

    if kind == "block_ablate":
        with adapter.adaln_intervention(ablate_layers=layers):
            yield adapter
        return

    if kind == "gate_scale":
        eta = float(spec["strength"])
        with adapter.adaln_intervention(gate_scales={l: eta for l in layers}):
            yield adapter
        return

    raise ValueError(f"Unknown intervention spec kind: {kind!r}")


def make_intervention_spec(
    name: str,
    kind: str,
    layers: Sequence[int] = (),
    strength: Optional[float] = None,
    group: str = "custom",
) -> Dict[str, Any]:
    """Construct a canonical, JSON-serializable intervention descriptor."""
    spec: Dict[str, Any] = {
        "name": name,
        "kind": kind,
        "layers": [int(l) for l in layers],
        "group": group,
    }
    if strength is not None:
        spec["strength"] = float(strength)
    return spec


def build_standard_reacher_specs(
    suite: str = "all",
    n_layers: int = 6,
) -> List[Dict[str, Any]]:
    """Build standard Stage 3 Reacher intervention specs (peak L3-L4 vs low L0, L5).

    Suites:
      - ``smoke``: baseline + action_clamp_L3 + block_ablate_L3 (3 runs)
      - ``single_layers``: baseline + action_clamp(L0..L5) + block_ablate(L0..L5) (13 runs)
      - ``pairs``: peak/low 2-layer & 3-layer matched pairs under action_clamp & block_ablate (8 runs)
      - ``dose_response``: action_scale lambda sweep on peak {L3,L4}, low {L0,L5}, all {0..5}
                           + gate_scale eta sweep on peak {L3,L4} & all {0..5}
      - ``all``: baseline + single_layers + pairs + dose_response (deduplicated)
    """
    all_l = list(range(n_layers))
    base = [make_intervention_spec("baseline", "baseline", [], group="baseline")]

    single_layers = [
        make_intervention_spec(f"action_clamp_L{l}", "action_clamp", [l], strength=0.0, group="single_action_clamp")
        for l in all_l
    ] + [
        make_intervention_spec(f"block_ablate_L{l}", "block_ablate", [l], strength=0.0, group="single_block_ablate")
        for l in all_l
    ]

    pairs = [
        make_intervention_spec("action_clamp_peak_L3_L4", "action_clamp", [3, 4], strength=0.0, group="pair_action_clamp"),
        make_intervention_spec("action_clamp_low_L0_L5", "action_clamp", [0, 5], strength=0.0, group="pair_action_clamp"),
        make_intervention_spec("block_ablate_peak_L3_L4", "block_ablate", [3, 4], strength=0.0, group="pair_block_ablate"),
        make_intervention_spec("block_ablate_low_L0_L5", "block_ablate", [0, 5], strength=0.0, group="pair_block_ablate"),
        make_intervention_spec("action_clamp_top3_L2_L3_L4", "action_clamp", [2, 3, 4], strength=0.0, group="triple_action_clamp"),
        make_intervention_spec("action_clamp_bot3_L0_L1_L5", "action_clamp", [0, 1, 5], strength=0.0, group="triple_action_clamp"),
        make_intervention_spec("block_ablate_top3_L2_L3_L4", "block_ablate", [2, 3, 4], strength=0.0, group="triple_block_ablate"),
        make_intervention_spec("block_ablate_bot3_L0_L1_L5", "block_ablate", [0, 1, 5], strength=0.0, group="triple_block_ablate"),
    ]

    dose = []
    # Pure action-path dose-response on peak pair vs low pair vs all layers
    for lam in (0.0, 0.25, 0.5, 0.75, 1.25, 1.5):
        tag = f"{lam:g}".replace(".", "p")
        dose.append(
            make_intervention_spec(
                f"action_scale_all_lam{tag}", "action_scale", all_l, strength=lam, group="dose_action_all"
            )
        )
    for lam in (0.25, 0.5, 0.75, 1.25, 1.5):
        tag = f"{lam:g}".replace(".", "p")
        dose.append(
            make_intervention_spec(
                f"action_scale_peak_L3_L4_lam{tag}", "action_scale", [3, 4], strength=lam, group="dose_action_peak"
            )
        )
        dose.append(
            make_intervention_spec(
                f"action_scale_low_L0_L5_lam{tag}", "action_scale", [0, 5], strength=lam, group="dose_action_low"
            )
        )
    # Gate-scale steering (connects directly to offline non-oracle WAPE steering)
    for eta in (0.5, 1.25, 1.5):
        tag = f"{eta:g}".replace(".", "p")
        dose.append(
            make_intervention_spec(
                f"gate_scale_all_eta{tag}", "gate_scale", all_l, strength=eta, group="dose_gate_all"
            )
        )
        dose.append(
            make_intervention_spec(
                f"gate_scale_peak_L3_L4_eta{tag}", "gate_scale", [3, 4], strength=eta, group="dose_gate_peak"
            )
        )

    if suite == "smoke":
        return [
            base[0],
            make_intervention_spec("action_clamp_L3", "action_clamp", [3], strength=0.0, group="single_action_clamp"),
            make_intervention_spec("block_ablate_L3", "block_ablate", [3], strength=0.0, group="single_block_ablate"),
        ]
    if suite == "single_layers":
        return base + single_layers
    if suite == "pairs":
        return base + pairs
    if suite == "dose_core":
        core = [
            sp for sp in dose if sp["group"] in ("dose_action_all", "dose_gate_all")
        ]
        return base + core
    if suite == "dose_response":
        return base + dose
    if suite == "all":
        seen = set()
        out = []
        for sp in base + single_layers + pairs + dose:
            if sp["name"] not in seen:
                seen.add(sp["name"])
                out.append(sp)
        return out
    raise ValueError(f"Unknown suite: {suite!r}")


__all__ = [
    "adaln_action_scale_intervention",
    "adaln_intervention_from_spec",
    "build_standard_reacher_specs",
    "compute_null_action_cond",
    "count_active_hooks",
    "make_intervention_spec",
]
