"""Counterfactual Causal Attribution via Activation Patching (CAAP) for LeWM ViT Encoders.

Adapts CAAP (Izadi et al., NeurIPS 2026, arXiv:2603.13652v3) from single-image
classification to action-geometry localization on frozen ``LeWMAdapter`` checkpoints:

* Uses **paired counterfactual frames** ``(source = o_+(+h_i e_i), target = o_-(-h_i e_i))``
  instead of a blank white target image, avoiding OOD background artifacts.
* Implements CAAP's **exact parallel multi-CLS masked attention** (Sec. 3.3) directly
  on the frozen ``ViTModel`` weights (supporting both ``transformers`` v4 and v5 layer
  layouts) with zero hooks registered on ``adapter.model``.
* Passes every independent ``CLS_i`` token through ``enc.norm -> enc.proj`` (in ``eval``
  mode, BatchNorm uses running stats so there is zero cross-token leakage).
* Provides **3-way pixel-diff patch partitioning** (``moving_core``, ``boundary_ring``,
  ``static_background``) so ``3x3`` Radius-1 Box padding does not conflate border
  overlap with pure background leakage.
* Provides CAAP's **attention-decomposition diagnostic** (Sec. 3.2, Eq. 6) across all
  encoder blocks (intra-object vs. cross-boundary vs. to-background attention).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class _LayerModules:
    ln_before: nn.Module
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    ln_after: nn.Module
    fc1: nn.Linear
    act: Callable[[torch.Tensor], torch.Tensor]
    fc2: nn.Linear
    num_heads: int


@dataclass
class _ViTComponents:
    vit: nn.Module
    layers: List[_LayerModules]
    norm: Optional[nn.Module]
    proj: Optional[nn.Module]
    interp_pos: bool


def _extract_layer_modules(layer: nn.Module, default_heads: int) -> _LayerModules:
    """Extract submodules from either transformers v5 or v4 ``ViTLayer``."""
    ln_before = layer.layernorm_before
    ln_after = layer.layernorm_after

    attn = layer.attention
    if hasattr(attn, "q_proj"):
        # transformers v5 layout
        q_proj, k_proj, v_proj, o_proj = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
        num_heads = int(getattr(attn, "num_attention_heads", default_heads))
    elif hasattr(attn, "attention") and hasattr(attn.attention, "query"):
        # transformers v4 layout
        inner = attn.attention
        q_proj, k_proj, v_proj = inner.query, inner.key, inner.value
        o_proj = attn.output.dense
        num_heads = int(getattr(inner, "num_attention_heads", default_heads))
    else:
        raise AttributeError(f"Unsupported ViT attention layout on {type(layer)}")

    if hasattr(layer, "mlp") and hasattr(layer.mlp, "fc1"):
        # transformers v5 layout
        fc1, fc2 = layer.mlp.fc1, layer.mlp.fc2
        act = getattr(layer.mlp, "act", F.gelu)
    elif hasattr(layer, "intermediate") and hasattr(layer, "output"):
        # transformers v4 layout
        fc1 = layer.intermediate.dense
        act = getattr(layer.intermediate, "intermediate_act_fn", F.gelu)
        fc2 = layer.output.dense
    else:
        raise AttributeError(f"Unsupported ViT MLP layout on {type(layer)}")

    return _LayerModules(
        ln_before=ln_before,
        q_proj=q_proj,
        k_proj=k_proj,
        v_proj=v_proj,
        o_proj=o_proj,
        ln_after=ln_after,
        fc1=fc1,
        act=act,
        fc2=fc2,
        num_heads=num_heads,
    )


def extract_vit_components(
    adapter_or_model: Any,
    proj: Optional[nn.Module] = None,
) -> _ViTComponents:
    """Resolve frozen ``ViTModel``, layer modules, final norm, and projector head."""
    model = adapter_or_model.model if hasattr(adapter_or_model, "model") else adapter_or_model
    vit = getattr(model, "encoder", model)

    if hasattr(vit, "layers"):
        raw_layers = vit.layers
    elif hasattr(vit, "encoder") and hasattr(vit.encoder, "layer"):
        raw_layers = vit.encoder.layer
    else:
        raise AttributeError(f"Could not locate ViT layers on {type(vit)}")

    cfg = getattr(vit, "config", None)
    default_heads = int(getattr(cfg, "num_attention_heads", 3))
    layers = [_extract_layer_modules(l, default_heads) for l in raw_layers]
    norm = getattr(vit, "layernorm", None)

    if proj is None:
        if hasattr(model, "projector"):
            proj = model.projector
        elif hasattr(model, "proj"):
            proj = model.proj

    interp_pos = bool(getattr(model, "interpolate_pos_encoding", True))
    return _ViTComponents(vit=vit, layers=layers, norm=norm, proj=proj, interp_pos=interp_pos)


def _embed_pixels(comps: _ViTComponents, x: torch.Tensor) -> torch.Tensor:
    emb_mod = comps.vit.embeddings
    try:
        return emb_mod(x, interpolate_pos_encoding=comps.interp_pos)
    except TypeError:
        return emb_mod(x)


def _project_cls(comps: _ViTComponents, cls_tokens: torch.Tensor) -> torch.Tensor:
    out = comps.norm(cls_tokens) if comps.norm is not None else cls_tokens
    if comps.proj is not None:
        out = comps.proj(out)
    return out


def _apply_layer_full(
    lm: _LayerModules,
    h: torch.Tensor,
    return_attn: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Standard pre-norm ViT block forward matching HF ``ViTLayer``."""
    bsz, seq_len, dim = h.shape
    nh = lm.num_heads
    dh = dim // nh

    hn = lm.ln_before(h)
    q = lm.q_proj(hn).view(bsz, seq_len, nh, dh).transpose(1, 2)  # (B, H, N, Dh)
    k = lm.k_proj(hn).view(bsz, seq_len, nh, dh).transpose(1, 2)
    v = lm.v_proj(hn).view(bsz, seq_len, nh, dh).transpose(1, 2)

    scale = 1.0 / math.sqrt(dh)
    logits = torch.matmul(q, k.transpose(-2, -1)).float() * scale
    probs = torch.softmax(logits, dim=-1).to(q.dtype)
    ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
    h = h + lm.o_proj(ctx)
    h = h + lm.fc2(lm.act(lm.fc1(lm.ln_after(h))))
    return h, (probs.detach() if return_attn else None)


@torch.inference_mode()
def trace_vit_layer_inputs(
    comps: _ViTComponents,
    x: torch.Tensor,
    return_attn: bool = False,
) -> Tuple[List[torch.Tensor], torch.Tensor, Optional[List[torch.Tensor]]]:
    """Run one image batch ``(B, 3, H, W)`` saving pre-layer token states & projected CLS."""
    h = _embed_pixels(comps, x)
    layer_inputs: List[torch.Tensor] = []
    attns: Optional[List[torch.Tensor]] = [] if return_attn else None

    for lm in comps.layers:
        layer_inputs.append(h)
        h, attn = _apply_layer_full(lm, h, return_attn=return_attn)
        if attns is not None and attn is not None:
            attns.append(attn)

    z = _project_cls(comps, h[:, 0, :])
    return layer_inputs, z, attns


def build_patch_regions(grid_h: int, grid_w: int, padding: int = 1) -> torch.Tensor:
    """Build boolean box-neighborhood region masks of shape ``(P, P)`` with ``P = grid_h * grid_w``.

    ``padding = 0`` gives single-patch masks (identity matrix); ``padding = 1`` gives
    CAAP's default ``3x3`` Radius-1 Box neighborhoods clamped to the grid boundaries.
    """
    if padding < 0:
        raise ValueError(f"padding must be >= 0, got {padding}")
    p = grid_h * grid_w
    masks = torch.zeros(p, p, dtype=torch.bool)
    for r in range(grid_h):
        r0, r1 = max(0, r - padding), min(grid_h, r + padding + 1)
        for c in range(grid_w):
            c0, c1 = max(0, c - padding), min(grid_w, c + padding + 1)
            idx = r * grid_w + c
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    masks[idx, rr * grid_w + cc] = True
    return masks


def infer_patch_grid(num_patches: int) -> Tuple[int, int]:
    """Infer square patch grid ``(H_p, W_p)`` from patch token count ``P``."""
    side = int(round(math.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Expected square patch count, got {num_patches}")
    return side, side


def partition_patches_by_pixel_diff(
    img_src_hwc: np.ndarray,
    img_tgt_hwc: np.ndarray,
    grid_h: int,
    grid_w: int,
    padding: int = 1,
    threshold: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Partition ``P = grid_h * grid_w`` patches into 3 mutually exclusive boolean masks.

    * ``moving_core``: patch itself contains at least one pixel with ``max_c |src - tgt| > threshold``.
    * ``boundary_ring``: unchanged patch whose ``padding``-box overlaps a ``moving_core`` patch.
    * ``static_background``: unchanged patch with zero pixel changes anywhere in its ``padding``-box.
    """
    src = np.asarray(img_src_hwc, dtype=np.float32)
    tgt = np.asarray(img_tgt_hwc, dtype=np.float32)
    if src.shape != tgt.shape or src.ndim != 3:
        raise ValueError(f"Expected matching (H, W, C) images, got {src.shape} vs {tgt.shape}")
    h, w, _ = src.shape
    if h % grid_h != 0 or w % grid_w != 0:
        raise ValueError(f"Image {(h, w)} not divisible by patch grid {(grid_h, grid_w)}")

    ph, pw = h // grid_h, w // grid_w
    diff = np.abs(src - tgt).max(axis=-1)
    diff_max = diff.reshape(grid_h, ph, grid_w, pw).max(axis=(1, 3))
    moving_core = (diff_max > threshold).reshape(-1)

    if padding > 0:
        box = build_patch_regions(grid_h, grid_w, padding=padding).numpy()
        touches_moving = (box @ moving_core.astype(np.int32)) > 0
        boundary_ring = (~moving_core) & touches_moving
    else:
        boundary_ring = np.zeros_like(moving_core, dtype=bool)

    static_background = (~moving_core) & (~boundary_ring)
    return {
        "moving_core": moving_core,
        "boundary_ring": boundary_ring,
        "static_background": static_background,
        "patch_max_diff": diff_max.reshape(-1),
    }


@torch.inference_mode()
def run_caap_region_patching(
    adapter_or_model: Any,
    x_src: torch.Tensor,
    x_tgt: torch.Tensor,
    region_masks: torch.Tensor,
    layer_start: int = 0,
    layer_end: Optional[int] = None,
    query_chunk_size: int = 128,
    proj: Optional[nn.Module] = None,
) -> Dict[str, torch.Tensor]:
    """Exact parallel multi-CLS CAAP patching from ``x_src`` into ``x_tgt``.

    Args:
        adapter_or_model: Frozen ``LeWMAdapter`` (or compatible ``ViT`` model).
        x_src: Single source image tensor ``(1, 3, H, W)`` (or ``(3, H, W)``).
        x_tgt: Single target image tensor ``(1, 3, H, W)`` (or ``(3, H, W)``).
        region_masks: Boolean patch masks ``(M, P)`` where ``True`` splices from ``x_src``.
        layer_start: First patched block index (inclusive, default ``0``).
        layer_end: Last patched block index (inclusive). Defaults to CAAP's
            ``min(L - 1, ceil(2 * L / 3))`` (i.e., ``8`` for a 12-block ViT).
        query_chunk_size: Max parallel ``CLS_i`` tokens processed per chunk.
        proj: Optional override for the projector head after ``enc.norm``.

    Returns:
        Dict with ``z_src (D,)``, ``z_tgt (D,)``, ``z_patched (M, D)``,
        ``layer_start``, ``layer_end``, and ``num_patches``.
    """
    if x_src.ndim == 3:
        x_src = x_src.unsqueeze(0)
    if x_tgt.ndim == 3:
        x_tgt = x_tgt.unsqueeze(0)
    if x_src.shape[0] != 1 or x_tgt.shape[0] != 1:
        raise ValueError("run_caap_region_patching expects a single (src, tgt) pair (batch size 1).")

    comps = extract_vit_components(adapter_or_model, proj=proj)
    assert not comps.vit.training, "ViT encoder must be in eval() mode for CAAP!"
    if comps.proj is not None:
        assert not comps.proj.training, "Projector must be in eval() mode for CAAP!"

    n_layers = len(comps.layers)
    l_s = int(layer_start)
    l_e = min(n_layers - 1, int(math.ceil(2.0 * n_layers / 3.0))) if layer_end is None else int(layer_end)
    if not (0 <= l_s <= l_e < n_layers):
        raise ValueError(f"Invalid layer range [{l_s}, {l_e}] for {n_layers}-layer ViT.")

    src_inputs, z_src, _ = trace_vit_layer_inputs(comps, x_src)
    tgt_inputs, z_tgt, _ = trace_vit_layer_inputs(comps, x_tgt)

    num_patches = int(src_inputs[0].shape[1] - 1)
    dim = int(src_inputs[0].shape[2])
    if region_masks.ndim != 2 or region_masks.shape[1] != num_patches:
        raise ValueError(
            f"region_masks must have shape (M, {num_patches}), got {tuple(region_masks.shape)}"
        )

    device = src_inputs[0].device
    rm_all = region_masks.to(device=device, dtype=torch.bool)
    num_regions = int(rm_all.shape[0])

    # Precompute patch K/V projections once for all layers >= l_s
    patch_kv: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for l in range(l_s, n_layers):
        lm = comps.layers[l]
        nh = lm.num_heads
        dh = dim // nh
        sp_n = lm.ln_before(src_inputs[l][0, 1:, :])  # (P, D)
        tp_n = lm.ln_before(tgt_inputs[l][0, 1:, :])  # (P, D)
        k_src = lm.k_proj(sp_n).view(num_patches, nh, dh)
        v_src = lm.v_proj(sp_n).view(num_patches, nh, dh)
        k_tgt = lm.k_proj(tp_n).view(num_patches, nh, dh)
        v_tgt = lm.v_proj(tp_n).view(num_patches, nh, dh)
        patch_kv.append((k_src, v_src, k_tgt, v_tgt))

    z_chunks: List[torch.Tensor] = []
    init_cls = tgt_inputs[l_s][0, 0, :]  # (D,)

    for start in range(0, num_regions, query_chunk_size):
        end = min(start + query_chunk_size, num_regions)
        m_c = end - start
        rm = rm_all[start:end]  # (M_c, P)
        cls_states = init_cls.unsqueeze(0).expand(m_c, dim).clone()

        for offset, l in enumerate(range(l_s, n_layers)):
            lm = comps.layers[l]
            nh = lm.num_heads
            dh = dim // nh
            scale = 1.0 / math.sqrt(dh)
            k_src, v_src, k_tgt, v_tgt = patch_kv[offset]

            cn = lm.ln_before(cls_states)  # (M_c, D)
            q_cls = lm.q_proj(cn).view(m_c, nh, dh)
            k_cls = lm.k_proj(cn).view(m_c, nh, dh)
            v_cls = lm.v_proj(cn).view(m_c, nh, dh)

            # Compute logits in fp32 for exact -inf masking
            l_self = (q_cls.float() * k_cls.float()).sum(dim=-1, keepdim=True) * scale  # (M_c, H, 1)
            l_src = torch.einsum("mhd,phd->mhp", q_cls.float(), k_src.float()) * scale  # (M_c, H, P)
            l_tgt = torch.einsum("mhd,phd->mhp", q_cls.float(), k_tgt.float()) * scale  # (M_c, H, P)

            if l <= l_e:
                rm_e = rm.unsqueeze(1)  # (M_c, 1, P)
                l_src = l_src.masked_fill(~rm_e, float("-inf"))
                l_tgt = l_tgt.masked_fill(rm_e, float("-inf"))
            else:
                # After cutoff l_e, continue CLS strictly against target patch context
                l_src = l_src.fill_(float("-inf"))

            logits = torch.cat([l_self, l_src, l_tgt], dim=-1)  # (M_c, H, 1 + 2P)
            probs = torch.softmax(logits, dim=-1).to(q_cls.dtype)
            p_self = probs[..., :1]
            p_src = probs[..., 1 : 1 + num_patches]
            p_tgt = probs[..., 1 + num_patches :]

            ctx = (
                p_self * v_cls
                + torch.einsum("mhp,phd->mhd", p_src, v_src)
                + torch.einsum("mhp,phd->mhd", p_tgt, v_tgt)
            ).reshape(m_c, dim)
            cls_states = cls_states + lm.o_proj(ctx)
            cls_states = cls_states + lm.fc2(lm.act(lm.fc1(lm.ln_after(cls_states))))

        z_chunks.append(_project_cls(comps, cls_states))

    return {
        "z_src": z_src[0].detach(),
        "z_tgt": z_tgt[0].detach(),
        "z_patched": torch.cat(z_chunks, dim=0).detach(),
        "layer_start": l_s,
        "layer_end": l_e,
        "num_patches": num_patches,
    }


def score_caap_embeddings(
    z_src: torch.Tensor | np.ndarray,
    z_tgt: torch.Tensor | np.ndarray,
    z_patched: torch.Tensor | np.ndarray,
) -> Dict[str, np.ndarray]:
    """Score patched embeddings against the counterfactual action shift ``dz = z_src - z_tgt``.

    Returns dict of length-``M`` float64 arrays:
      - ``alpha``: directional recovery ``<z_p - z_tgt, dz> / ||dz||^2``
        (``0.0`` at ``z_tgt``, ``1.0`` at ``z_src``).
      - ``cos_signed``: cosine similarity between ``z_p - z_tgt`` and ``dz``.
      - ``norm_ratio``: ``||z_p - z_tgt|| / ||dz||``.
    """
    zs = np.asarray(z_src.cpu() if isinstance(z_src, torch.Tensor) else z_src, dtype=np.float64)
    zt = np.asarray(z_tgt.cpu() if isinstance(z_tgt, torch.Tensor) else z_tgt, dtype=np.float64)
    zp = np.asarray(z_patched.cpu() if isinstance(z_patched, torch.Tensor) else z_patched, dtype=np.float64)

    dz = zs - zt
    dz_sq = float(np.dot(dz, dz))
    dz_norm = math.sqrt(dz_sq)
    dp = zp - zt[None, :]
    dp_norm = np.linalg.norm(dp, axis=1)

    if dz_norm <= 1e-18:
        n = zp.shape[0]
        return {
            "alpha": np.full(n, np.nan, dtype=np.float64),
            "cos_signed": np.full(n, np.nan, dtype=np.float64),
            "norm_ratio": np.full(n, np.nan, dtype=np.float64),
        }

    dot = dp @ dz
    alpha = dot / dz_sq
    cos_signed = np.where(dp_norm > 1e-18, dot / (dp_norm * dz_norm + 1e-30), np.nan)
    norm_ratio = dp_norm / dz_norm
    return {
        "alpha": alpha,
        "cos_signed": cos_signed,
        "norm_ratio": norm_ratio,
    }


@torch.inference_mode()
def compute_attention_decomposition(
    adapter_or_model: Any,
    x: torch.Tensor,
    fg_mask: np.ndarray | torch.Tensor,
    proj: Optional[nn.Module] = None,
) -> Dict[str, List[float]]:
    """CAAP Sec. 3.2 (Eq. 6) attention decomposition across all ViT encoder blocks.

    For each layer ``l``, averages attention weights across heads and computes:
      - ``fg_to_fg_mean``: mean attention weight from foreground patch ``i`` to foreground patch ``j``.
      - ``fg_to_bg_mean``: mean attention weight from foreground patch ``i`` to background patch ``j``.
      - ``fg_selectivity``: ``fg_to_fg_mean - fg_to_bg_mean``.
      - ``fg_to_fg_mass``: total attention mass from foreground patches landing on foreground patches.
      - ``cls_to_fg_mass``: total attention mass from CLS token landing on foreground patches.
      - ``cls_to_bg_mass``: total attention mass from CLS token landing on background patches.
    """
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.shape[0] != 1:
        raise ValueError("compute_attention_decomposition expects batch size 1.")

    comps = extract_vit_components(adapter_or_model, proj=proj)
    _, _, attns = trace_vit_layer_inputs(comps, x, return_attn=True)
    assert attns is not None

    fg = np.asarray(fg_mask.cpu() if isinstance(fg_mask, torch.Tensor) else fg_mask, dtype=bool).reshape(-1)
    bg = ~fg
    has_fg = bool(fg.any())
    has_bg = bool(bg.any())

    out: Dict[str, List[float]] = {
        "fg_to_fg_mean": [],
        "fg_to_bg_mean": [],
        "fg_selectivity": [],
        "fg_to_fg_mass": [],
        "cls_to_fg_mass": [],
        "cls_to_bg_mass": [],
    }
    for attn_l in attns:
        a = attn_l[0].mean(dim=0).double().cpu().numpy()  # (1+P, 1+P)
        cls_p = a[0, 1:]
        pp = a[1:, 1:]

        out["cls_to_fg_mass"].append(float(cls_p[fg].sum()) if has_fg else float("nan"))
        out["cls_to_bg_mass"].append(float(cls_p[bg].sum()) if has_bg else float("nan"))

        if has_fg:
            f2f_mean = float(pp[np.ix_(fg, fg)].mean())
            f2f_mass = float(pp[np.ix_(fg, fg)].sum(axis=1).mean())
        else:
            f2f_mean = f2f_mass = float("nan")

        f2b_mean = float(pp[np.ix_(fg, bg)].mean()) if (has_fg and has_bg) else float("nan")
        sel = f2f_mean - f2b_mean if (math.isfinite(f2f_mean) and math.isfinite(f2b_mean)) else float("nan")

        out["fg_to_fg_mean"].append(f2f_mean)
        out["fg_to_bg_mean"].append(f2b_mean)
        out["fg_selectivity"].append(sel)
        out["fg_to_fg_mass"].append(f2f_mass)

    return out


def summarize_caap_by_partition(
    alpha_map: np.ndarray,
    partition: Mapping[str, np.ndarray],
) -> Dict[str, float]:
    """Summarize per-patch CAAP ``alpha`` map across ``moving_core``, ``boundary_ring``, ``static_background``."""
    out: Dict[str, float] = {}
    for key in ("moving_core", "boundary_ring", "static_background"):
        m = np.asarray(partition[key], dtype=bool)
        if m.any():
            vals = alpha_map[m]
            out[f"{key}_n"] = int(m.sum())
            out[f"{key}_mean"] = float(np.nanmean(vals))
            out[f"{key}_abs_mean"] = float(np.nanmean(np.abs(vals)))
            out[f"{key}_abs_sum"] = float(np.nansum(np.abs(vals)))
        else:
            out[f"{key}_n"] = 0
            out[f"{key}_mean"] = float("nan")
            out[f"{key}_abs_mean"] = float("nan")
            out[f"{key}_abs_sum"] = 0.0
    total_abs = (
        out["moving_core_abs_sum"] + out["boundary_ring_abs_sum"] + out["static_background_abs_sum"]
    )
    for key in ("moving_core", "boundary_ring", "static_background"):
        out[f"{key}_abs_share"] = (
            float(out[f"{key}_abs_sum"] / total_abs) if total_abs > 1e-18 else float("nan")
        )
    return out


__all__ = [
    "build_patch_regions",
    "compute_attention_decomposition",
    "extract_vit_components",
    "infer_patch_grid",
    "partition_patches_by_pixel_diff",
    "run_caap_region_patching",
    "score_caap_embeddings",
    "summarize_caap_by_partition",
    "trace_vit_layer_inputs",
]
