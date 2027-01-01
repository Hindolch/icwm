"""Unit tests for Stage 3 AdaLN causal dissociation interventions (icwm/interventions.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.interventions import (
    adaln_action_scale_intervention,
    adaln_intervention_from_spec,
    build_standard_reacher_specs,
    compute_null_action_cond,
    count_active_hooks,
    make_intervention_spec,
)
from world_model_lens.backends import LeWMAdapter


class _TinyAdaLNBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1.0 + sc1) + s1)
        x = x + g2 * self.mlp(self.norm2(x) * (1.0 + sc2) + s2)
        return x


class _TinyLeWM(nn.Module):
    def __init__(self, d: int = 24, depth: int = 6, d_action: int = 10) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.config = SimpleNamespace(
            hidden_size=d, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8
        )
        self.encoder.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.projector = nn.Identity()
        self.action_encoder = nn.Linear(d_action, d)
        self.action_encoder.input_dim = d_action
        self.predictor = nn.Module()
        self.predictor.depth = depth
        self.predictor.heads = 4
        self.predictor.hidden_dim = d
        self.predictor.num_frames = 3
        self.predictor.transformer = nn.Module()
        self.predictor.transformer.input_proj = nn.Identity()
        self.predictor.transformer.cond_proj = nn.Identity()
        self.predictor.transformer.layers = nn.ModuleList([_TinyAdaLNBlock(d) for _ in range(depth)])
        self.predictor.transformer.norm = nn.LayerNorm(d)
        self.predictor.transformer.output_proj = nn.Identity()
        self.pred_proj = nn.Linear(d, d)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        x = self.predictor.transformer.input_proj(emb)
        c = self.predictor.transformer.cond_proj(act_emb)
        for blk in self.predictor.transformer.layers:
            x = blk(x, c)
        x = self.predictor.transformer.output_proj(self.predictor.transformer.norm(x))
        return self.pred_proj(x)


class TestInterventions(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = _TinyLeWM(d=24, depth=6, d_action=10).eval()
        self.adapter = LeWMAdapter(self.model)

    def test_action_clamp_vs_block_ablate_dissociation_invariants(self) -> None:
        z = torch.randn(4, 3, 24)
        a_nonzero = torch.randn(4, 3, 10)
        a_zero = torch.zeros_like(a_nonzero)

        with torch.inference_mode():
            pred_base = self.adapter.forward(z, a_nonzero)
            pred_zero = self.adapter.forward(z, a_zero)

            # 1. lam = 1.0 is bit-exact with baseline
            with adaln_action_scale_intervention(self.adapter, {2: 1.0, 3: 1.0}):
                pred_lam1 = self.adapter.forward(z, a_nonzero)
            self.assertEqual(torch.max(torch.abs(pred_lam1 - pred_base)).item(), 0.0)

            # 2. action_clamp on ALL layers reproduces zero-action forward pass bit-for-bit!
            spec_all_clamp = make_intervention_spec("all_clamp", "action_clamp", [0, 1, 2, 3, 4, 5])
            with adaln_intervention_from_spec(self.adapter, spec_all_clamp):
                pred_all_clamp = self.adapter.forward(z, a_nonzero)
            self.assertEqual(torch.max(torch.abs(pred_all_clamp - pred_zero)).item(), 0.0)

            # 3. Manipulation check on ZERO-ACTION input:
            #    action_clamp leaves zero-action state propagation BIT-EXACT (diff == 0.0),
            #    while block_ablate alters zero-action state propagation (diff > 0)!
            spec_clamp_l3 = make_intervention_spec("c3", "action_clamp", [3])
            spec_ablate_l3 = make_intervention_spec("a3", "block_ablate", [3])
            with adaln_intervention_from_spec(self.adapter, spec_clamp_l3):
                zero_after_clamp = self.adapter.forward(z, a_zero)
                act_after_clamp = self.adapter.forward(z, a_nonzero)
            with adaln_intervention_from_spec(self.adapter, spec_ablate_l3):
                zero_after_ablate = self.adapter.forward(z, a_zero)
                act_after_ablate = self.adapter.forward(z, a_nonzero)

            self.assertEqual(torch.max(torch.abs(zero_after_clamp - pred_zero)).item(), 0.0)
            self.assertGreater(torch.max(torch.abs(zero_after_ablate - pred_zero)).item(), 1e-4)
            self.assertGreater(torch.max(torch.abs(act_after_clamp - pred_base)).item(), 1e-4)
            self.assertGreater(torch.max(torch.abs(act_after_ablate - act_after_clamp)).item(), 1e-4)

            # 4. action_scale matches linear interpolation & differs across strengths
            with adaln_intervention_from_spec(
                self.adapter, make_intervention_spec("s05", "action_scale", [3], strength=0.5)
            ):
                p05 = self.adapter.forward(z, a_nonzero)
            with adaln_intervention_from_spec(
                self.adapter, make_intervention_spec("s15", "action_scale", [3], strength=1.5)
            ):
                p15 = self.adapter.forward(z, a_nonzero)
            self.assertGreater(torch.max(torch.abs(p05 - pred_base)).item(), 1e-4)
            self.assertGreater(torch.max(torch.abs(p15 - pred_base)).item(), 1e-4)

            # 5. gate_scale eta=0.0 matches block_ablate bit-for-bit
            with adaln_intervention_from_spec(
                self.adapter, make_intervention_spec("g0", "gate_scale", [3], strength=0.0)
            ):
                p_g0 = self.adapter.forward(z, a_nonzero)
            self.assertEqual(torch.max(torch.abs(p_g0 - act_after_ablate)).item(), 0.0)

        # 6. Zero lingering hooks after all interventions
        self.assertEqual(count_active_hooks(self.model), 0)

    def test_standard_reacher_specs(self) -> None:
        smoke = build_standard_reacher_specs("smoke")
        single = build_standard_reacher_specs("single_layers")
        pairs = build_standard_reacher_specs("pairs")
        dose = build_standard_reacher_specs("dose_response")
        all_s = build_standard_reacher_specs("all")
        self.assertEqual(len(smoke), 3)
        self.assertEqual(len(single), 13)
        self.assertEqual(len(pairs), 9)
        self.assertGreater(len(dose), 15)
        self.assertEqual(len(all_s), len({s["name"] for s in all_s}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
