"""Fast CPU unit tests for icwm.spatial_caap (v4 & v5 ViT layouts, exactness vs naive loop)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.interventions import count_active_hooks
from icwm.spatial_caap import (
    build_patch_regions,
    compute_attention_decomposition,
    extract_vit_components,
    infer_patch_grid,
    partition_patches_by_pixel_diff,
    run_caap_region_patching,
    score_caap_embeddings,
    summarize_caap_by_partition,
    trace_vit_layer_inputs,
)


class _MockEmbeddings(nn.Module):
    def __init__(self, img_size: int = 16, patch_size: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        n_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.1)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + n_patches, dim) * 0.1)

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = True) -> torch.Tensor:
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, p], dim=1) + self.pos_embed


class _MockAttnV5(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_attention_heads = num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)


class _MockMLPV5(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)


class _MockLayerV5(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.layernorm_before = nn.LayerNorm(dim)
        self.attention = _MockAttnV5(dim, num_heads)
        self.layernorm_after = nn.LayerNorm(dim)
        self.mlp = _MockMLPV5(dim)


class _MockAttnInnerV4(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_attention_heads = num_heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)


class _MockAttnOutputV4(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dense = nn.Linear(dim, dim)


class _MockAttnV4(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attention = _MockAttnInnerV4(dim, num_heads)
        self.output = _MockAttnOutputV4(dim)


class _MockInterV4(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dense = nn.Linear(dim, dim * 2)
        self.intermediate_act_fn = nn.GELU()


class _MockOutV4(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dense = nn.Linear(dim * 2, dim)


class _MockLayerV4(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.layernorm_before = nn.LayerNorm(dim)
        self.attention = _MockAttnV4(dim, num_heads)
        self.layernorm_after = nn.LayerNorm(dim)
        self.intermediate = _MockInterV4(dim)
        self.output = _MockOutV4(dim)


class _MockEncoderWrapV4(nn.Module):
    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layer = layers


class _MockViT(nn.Module):
    def __init__(self, v4: bool = False, n_layers: int = 4, dim: int = 16, num_heads: int = 2) -> None:
        super().__init__()
        self.embeddings = _MockEmbeddings(img_size=16, patch_size=4, dim=dim)
        if v4:
            self.encoder = _MockEncoderWrapV4(nn.ModuleList([_MockLayerV4(dim, num_heads) for _ in range(n_layers)]))
        else:
            self.layers = nn.ModuleList([_MockLayerV5(dim, num_heads) for _ in range(n_layers)])
        self.layernorm = nn.LayerNorm(dim)


class _MockLeWM(nn.Module):
    def __init__(self, v4: bool = False, n_layers: int = 4, dim: int = 16, num_heads: int = 2) -> None:
        super().__init__()
        self.encoder = _MockViT(v4=v4, n_layers=n_layers, dim=dim, num_heads=num_heads)
        self.projector = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.interpolate_pos_encoding = True


def _naive_caap_single_region(
    comps,
    src_inputs: list[torch.Tensor],
    tgt_inputs: list[torch.Tensor],
    mask_1d: torch.Tensor,
    layer_start: int,
    layer_end: int,
) -> torch.Tensor:
    """Reference sequential CAAP pass for one boolean mask ``(P,)``."""
    cls = tgt_inputs[layer_start][:, 0:1, :].clone()
    dim = cls.shape[-1]
    for l in range(layer_start, len(comps.layers)):
        lm = comps.layers[l]
        nh = lm.num_heads
        dh = dim // nh
        if l <= layer_end:
            patches = torch.where(
                mask_1d.view(1, -1, 1), src_inputs[l][:, 1:, :], tgt_inputs[l][:, 1:, :]
            )
        else:
            patches = tgt_inputs[l][:, 1:, :]
        seq = torch.cat([cls, patches], dim=1)
        sn = lm.ln_before(seq)
        q = lm.q_proj(sn[:, 0:1, :]).view(1, 1, nh, dh).transpose(1, 2)
        k = lm.k_proj(sn).view(1, -1, nh, dh).transpose(1, 2)
        v = lm.v_proj(sn).view(1, -1, nh, dh).transpose(1, 2)
        probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(1, 1, dim)
        cls = cls + lm.o_proj(ctx)
        cls = cls + lm.fc2(lm.act(lm.fc1(lm.ln_after(cls))))
    out = comps.norm(cls[:, 0, :])
    return comps.proj(out)[0]


class TestSpatialCAAP(unittest.TestCase):
    def test_build_patch_regions_and_grid_infer(self) -> None:
        self.assertEqual(infer_patch_grid(256), (16, 16))
        with self.assertRaises(ValueError):
            infer_patch_grid(10)

        m0 = build_patch_regions(4, 4, padding=0)
        self.assertTrue(torch.equal(m0, torch.eye(16, dtype=torch.bool)))

        m1 = build_patch_regions(4, 4, padding=1)
        self.assertEqual(int(m1[0].sum()), 4)   # corner
        self.assertEqual(int(m1[1].sum()), 6)   # edge
        self.assertEqual(int(m1[5].sum()), 9)   # interior

    def test_partition_patches_mutually_exclusive_and_exhaustive(self) -> None:
        img_tgt = np.zeros((16, 16, 3), dtype=np.uint8)
        img_src = img_tgt.copy()
        img_src[0:4, 0:4, :] = 10  # only top-left patch (idx 0) moved

        part = partition_patches_by_pixel_diff(img_src, img_tgt, grid_h=4, grid_w=4, padding=1)
        mc, br, sb = part["moving_core"], part["boundary_ring"], part["static_background"]
        self.assertEqual(int(mc.sum()), 1)
        self.assertEqual(int(br.sum()), 3)   # patches 1, 4, 5 touch patch 0 in 3x3 box
        self.assertEqual(int(sb.sum()), 12)
        np.testing.assert_array_equal(mc.astype(int) + br.astype(int) + sb.astype(int), np.ones(16, dtype=int))

        alpha = np.zeros(16, dtype=np.float64)
        alpha[0] = 0.8
        alpha[1] = 0.2
        s = summarize_caap_by_partition(alpha, part)
        self.assertAlmostEqual(s["moving_core_abs_share"], 0.8, places=12)
        self.assertAlmostEqual(s["boundary_ring_abs_share"], 0.2, places=12)
        self.assertAlmostEqual(s["static_background_abs_share"], 0.0, places=12)

    def test_parallel_caap_exact_vs_naive_v4_and_v5(self) -> None:
        for is_v4 in (False, True):
            with self.subTest(vit_v4=is_v4):
                torch.manual_seed(42)
                model = _MockLeWM(v4=is_v4, n_layers=4, dim=16, num_heads=2).eval()
                # Initialize BN stats with one eval-independent pass
                with torch.no_grad():
                    model.projector[1].running_mean.zero_()
                    model.projector[1].running_var.fill_(1.0)

                x_src = torch.randn(1, 3, 16, 16)
                x_tgt = torch.randn(1, 3, 16, 16)
                regions = build_patch_regions(4, 4, padding=1)

                # Full & empty identity checks at layer_end = L - 1
                id_masks = torch.stack([torch.zeros(16, dtype=torch.bool), torch.ones(16, dtype=torch.bool)], dim=0)
                res_id = run_caap_region_patching(model, x_src, x_tgt, id_masks, layer_start=0, layer_end=3)
                self.assertLess(float((res_id["z_patched"][0] - res_id["z_tgt"]).abs().max()), 1e-5)
                self.assertLess(float((res_id["z_patched"][1] - res_id["z_src"]).abs().max()), 1e-5)

                # Parallel vs naive sequential parity across intermediate cutoff l_e = 2 and full l_e = 3
                comps = extract_vit_components(model)
                src_in, _, _ = trace_vit_layer_inputs(comps, x_src)
                tgt_in, _, _ = trace_vit_layer_inputs(comps, x_tgt)
                for l_e in (2, 3):
                    res = run_caap_region_patching(
                        model, x_src, x_tgt, regions, layer_start=0, layer_end=l_e, query_chunk_size=5
                    )
                    self.assertEqual(res["z_patched"].shape, (16, 16))
                    for i in range(16):
                        ref = _naive_caap_single_region(comps, src_in, tgt_in, regions[i], 0, l_e)
                        self.assertLess(float((res["z_patched"][i] - ref).abs().max()), 1e-5)

                # Score calibration: tgt -> 0.0, src -> 1.0
                sc = score_caap_embeddings(res_id["z_src"], res_id["z_tgt"], res_id["z_patched"])
                self.assertAlmostEqual(float(sc["alpha"][0]), 0.0, places=5)
                self.assertAlmostEqual(float(sc["alpha"][1]), 1.0, places=5)
                self.assertEqual(count_active_hooks(model), 0)

    def test_attention_decomposition_and_empty_mask(self) -> None:
        torch.manual_seed(7)
        model = _MockLeWM(v4=False, n_layers=3, dim=16, num_heads=2).eval()
        x = torch.randn(1, 3, 16, 16)
        fg = np.zeros(16, dtype=bool)
        fg[:4] = True

        dec = compute_attention_decomposition(model, x, fg)
        for k in ("fg_to_fg_mean", "fg_to_bg_mean", "fg_selectivity", "fg_to_fg_mass", "cls_to_fg_mass", "cls_to_bg_mass"):
            self.assertEqual(len(dec[k]), 3)
            self.assertTrue(all(math.isfinite(v) for v in dec[k]))
        for l in range(3):
            self.assertAlmostEqual(dec["fg_selectivity"][l], dec["fg_to_fg_mean"][l] - dec["fg_to_bg_mean"][l], places=10)
            self.assertLessEqual(dec["cls_to_fg_mass"][l] + dec["cls_to_bg_mass"][l], 1.0 + 1e-6)

        dec_empty = compute_attention_decomposition(model, x, np.zeros(16, dtype=bool))
        self.assertTrue(all(math.isnan(v) for v in dec_empty["fg_selectivity"]))
        self.assertEqual(count_active_hooks(model), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
