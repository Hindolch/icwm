"""Unit tests for Stage 4 physical block pruning and vectorized DP-aware AdaLN-Zero bounding."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.interventions import count_active_hooks
from icwm.pruning import (
    bound_soft_clamp_band,
    bound_tanh,
    make_pruning_spec,
    pruned_dp_adaln_context,
    pruning_context_from_spec,
)


class _DummyAdaLNBlock(nn.Module):
    def __init__(self, d: int = 12):
        super().__init__()
        self.d = d
        self.adaLN_modulation = nn.Linear(d, 6 * d)
        self.attn_proj = nn.Linear(d, d)
        self.mlp_proj = nn.Linear(d, d)
        self.call_count = 0

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        h = x + gate_msa * self.attn_proj(x * (1.0 + scale_msa) + shift_msa)
        h = h + gate_mlp * self.mlp_proj(h * (1.0 + scale_mlp) + shift_mlp)
        return h


class _DummyPredictor(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 12):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([_DummyAdaLNBlock(d) for _ in range(n_layers)])

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = z
        for blk in self.transformer.layers:
            h = blk(h, c)
        return h


class _DummyAdapter:
    def __init__(self, n_layers: int = 6, d: int = 12):
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.predictor = _DummyPredictor(n_layers=n_layers, d=d)


class TestStage4Pruning(unittest.TestCase):
    def test_soft_clamp_band_identity_and_strict_bounds(self) -> None:
        m = torch.tensor(2.0)
        band_frac = 0.15
        core = 2.0 * (1.0 - band_frac)  # 1.70

        # Strictly inside core -> bit-exact identity
        x_in = torch.linspace(-core + 1e-4, core - 1e-4, 200)
        y_in = bound_soft_clamp_band(x_in, m, band_frac=band_frac)
        self.assertTrue(torch.allclose(y_in, x_in, atol=0.0, rtol=0.0))

        # Extreme tails -> strictly bounded by M and sign-preserving
        x_ext = torch.tensor([-1e4, -50.0, -2.5, 2.5, 50.0, 1e4])
        y_ext = bound_soft_clamp_band(x_ext, m, band_frac=band_frac)
        self.assertTrue(bool((y_ext.abs() <= m + 1e-6).all()))
        self.assertTrue(torch.equal(y_ext.sign(), x_ext.sign()))

        # Compare with tanh: tanh shrinks bulk whereas soft_clamp_band does not
        x_mid = torch.tensor([1.0])
        self.assertLess(bound_tanh(x_mid, m).item(), 0.95)
        self.assertEqual(bound_soft_clamp_band(x_mid, m, band_frac=band_frac).item(), 1.0)

    def test_physical_block_skip_and_hook_cleanup(self) -> None:
        adapter = _DummyAdapter(n_layers=6, d=12)
        z = torch.randn(4, 3, 12)
        c = torch.randn(4, 3, 12)
        c_null = torch.zeros(1, 3, 12)

        base = adapter.model.predictor(z, c)
        with pruned_dp_adaln_context(adapter, [0, 1, 2, 3, 4, 5], c_null=c_null):
            same = adapter.model.predictor(z, c)
        self.assertTrue(torch.equal(base, same))
        self.assertEqual(count_active_hooks(adapter.model), 0)

        for blk in adapter.model.predictor.transformer.layers:
            blk.call_count = 0

        dp_cal = {
            "band_frac": 0.15,
            "c_max_raw": 10.0,
            "c_max_soft": 12.0,
            "layers_raw_q": {str(l): [1.0, 1.1, 0.8, 1.2, 1.3, 0.9] for l in range(6)},
            "layers_soft_m": {str(l): [1.2, 1.3, 0.95, 1.4, 1.5, 1.05] for l in range(6)},
        }
        spec = make_pruning_spec(
            "test_3L", [2, 3, 4], gate_eta=1.75, bound_mode="soft_clamp_band"
        )
        with pruning_context_from_spec(adapter, spec, c_null=c_null, dp_calibration=dp_cal):
            out_3l = adapter.model.predictor(z, c)
        self.assertEqual(out_3l.shape, base.shape)
        counts = [blk.call_count for blk in adapter.model.predictor.transformer.layers]
        self.assertEqual(counts, [0, 0, 1, 1, 1, 0])
        self.assertEqual(count_active_hooks(adapter.model), 0)

        after = adapter.model.predictor(z, c)
        self.assertTrue(torch.equal(base, after))

        with self.assertRaises(RuntimeError):
            with pruning_context_from_spec(adapter, spec, c_null=c_null, dp_calibration=dp_cal):
                raise RuntimeError("boom")
        self.assertEqual(count_active_hooks(adapter.model), 0)
        self.assertTrue(torch.equal(base, adapter.model.predictor(z, c)))

    def test_vectorized_post_hook_matches_chunked_reference(self) -> None:
        adapter = _DummyAdapter(n_layers=2, d=8)
        z = torch.randn(3, 2, 8)
        c = torch.randn(3, 2, 8) * 3.0
        dp_cal = {
            "band_frac": 0.15,
            "c_max_raw": 100.0,
            "c_max_soft": 100.0,
            "layers_raw_q": {str(l): [0.4, 0.5, 0.3, 0.6, 0.45, 0.35] for l in range(2)},
            "layers_soft_m": {str(l): [0.5, 0.6, 0.4, 0.7, 0.55, 0.45] for l in range(2)},
        }
        eta = 1.65
        with pruned_dp_adaln_context(
            adapter,
            [0, 1],
            gate_eta=eta,
            dp_calibration=dp_cal,
            bound_mode="soft_clamp_band",
        ):
            vec_out = adapter.model.predictor(z, c)

        h = z
        for l, blk in enumerate(adapter.model.predictor.transformer.layers):
            raw = blk.adaLN_modulation(c)
            chunks = list(raw.chunk(6, dim=-1))
            ms = dp_cal["layers_soft_m"][str(l)]
            for ci in range(6):
                chunks[ci] = bound_soft_clamp_band(
                    chunks[ci], torch.tensor(ms[ci]), band_frac=0.15
                )
            chunks[2] = chunks[2] * eta
            chunks[5] = chunks[5] * eta
            h = h + chunks[2] * blk.attn_proj(h * (1.0 + chunks[1]) + chunks[0])
            h = h + chunks[5] * blk.mlp_proj(h * (1.0 + chunks[4]) + chunks[3])

        self.assertTrue(torch.allclose(vec_out, h, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
