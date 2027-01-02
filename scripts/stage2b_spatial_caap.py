"""Stage 2B: Counterfactual Spatial CAAP & Attention Decomposition on LeWM ViT-tiny.

Runs exact parallel multi-CLS CAAP (arXiv:2603.13652v3) on paired counterfactual frames
(source = o_+(+h_i e_i), target = o_-(-h_i e_i)) from an existing anchor bank across
Reacher, OGBench Cube, Push-T, or Two-Rooms.

Measures at each encoder cutoff l_e (default: 2, 4, 6, 8, 10, 11):
  1. Per-patch (P=256) CAAP directional recovery alpha maps (3x3 Radius-1 Box or padding=0),
     summarized across 3 mutually exclusive pixel-diff groups:
       moving_core / boundary_ring / static_background.
  2. Exact 3-group splicing (splicing ALL moving_core, ALL boundary_ring, or ALL
     static_background patches together from source into target).
  3. CAAP Sec. 3.2 (Eq. 6) attention decomposition across enc.blocks.0..11 using
     fg_mask = moving_core.

Outputs:
  - artifacts/[smoke_|quick_]<env>_caap.json
  - artifacts/caches/[smoke_|quick_]<env>_caap_maps.npz
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import stable_worldmodel as swm
import torch
from torchvision import tv_tensors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))

from eval_reacher_cem import build_img_transform
from icwm.action_geometry import load_counterfactual_bank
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
)
from world_model_lens.backends import LeWMAdapter

A_MIN, A_MAX = -1.0, 1.0
BLOCK_LEN = 5

ENV_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "reacher": {
        "ckpt_dir": REPO_ROOT / "lewm-reacher",
        "bank": REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz",
    },
    "cube": {
        "ckpt_dir": REPO_ROOT / "lewm-cube",
        "bank": REPO_ROOT / "artifacts" / "banks" / "cube_anchors_v1.npz",
    },
    "pusht": {
        "ckpt_dir": REPO_ROOT / "lewm-pusht",
        "bank": REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz",
    },
    "tworooms": {
        "ckpt_dir": REPO_ROOT / "lewm-tworooms",
        "bank": REPO_ROOT / "artifacts" / "banks" / "tworooms_anchors_v1.npz",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_wml_revision() -> str:
    """Resolve installed WorldModelLens Git commit (via direct_url.json or local checkout)."""
    for dist_name in ("world-model-lens", "world_model_lens"):
        try:
            dist = importlib.metadata.distribution(dist_name)
            direct_url = dist.read_text("direct_url.json")
            if direct_url:
                info = json.loads(direct_url)
                vcs = info.get("vcs_info", {})
                if vcs.get("commit_id"):
                    return str(vcs["commit_id"])
            return f"pkg:{dist.version}"
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT / "WorldModelLens"), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def preprocess_single(img_hwc: np.ndarray, img_tf: Any, device: str) -> torch.Tensor:
    t = img_tf(tv_tensors.Image(img_hwc.copy().transpose(2, 0, 1)))
    return t.unsqueeze(0).to(device=device, dtype=torch.float32)


def select_anchor_indices(
    n_total: int,
    limit: int,
    is_contact: Optional[np.ndarray],
    seed: int = 42,
) -> np.ndarray:
    """Select anchor indices evenly (stratified Free-Space/Contact when available)."""
    if limit <= 0 or limit >= n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if is_contact is None:
        return np.sort(rng.choice(n_total, size=limit, replace=False))
    c_idx = np.where(is_contact)[0]
    f_idx = np.where(~is_contact)[0]
    n_c = min(len(c_idx), limit // 2)
    n_f = min(len(f_idx), limit - n_c)
    if n_c + n_f < limit:
        n_c = min(len(c_idx), limit - n_f)
    chosen = []
    if n_c > 0:
        chosen.append(rng.choice(c_idx, size=n_c, replace=False))
    if n_f > 0:
        chosen.append(rng.choice(f_idx, size=n_f, replace=False))
    return np.sort(np.concatenate(chosen))


class _EnvRenderer:
    """Thin replay wrapper reusing existing repo replay helpers for all 4 envs."""

    def __init__(self, env_name: str, bank: Any, bank_path: Path) -> None:
        self.env_name = env_name
        self.bank = bank
        self.raw_extra: Dict[str, np.ndarray] = {}

        if env_name == "reacher":
            from reproduce_reacher_2610 import restore_data, snapshot_data

            self._restore_data = restore_data
            self._snapshot_data = snapshot_data
            self.world = swm.World(
                env_name="swm/ReacherDMControl-v0",
                num_envs=1,
                image_shape=(224, 224),
                max_episode_steps=300,
                task="qpos_match",
            )
            self.env_u = self.world.envs.envs[0].unwrapped
            self.env_u.reset(seed=0)
            self.is_contact: Optional[np.ndarray] = None

        elif env_name == "cube":
            import mujoco
            from reproduce_cube_2610 import (
                get_mujoco_handles,
                render_cube_rgb,
                restore_cube_state,
                snapshot_cube_state,
            )

            self._mujoco = mujoco
            self._get_mj = get_mujoco_handles
            self._render_cube = render_cube_rgb
            self._restore_cube = restore_cube_state
            self._snapshot_cube = snapshot_cube_state
            with np.load(bank_path) as d:
                self.raw_extra["mocap_pos10"] = d["mocap_pos10"]
                self.raw_extra["mocap_quat10"] = d["mocap_quat10"]
                self.raw_extra["ctrl10"] = d["ctrl10"]
            self.world = swm.World(
                env_name="swm/OGBCube-v0",
                num_envs=1,
                image_shape=(224, 224),
                max_episode_steps=300,
                env_type="single",
            )
            self.env = self.world.envs.envs[0]
            self.env_u = self.env.unwrapped
            self.env.reset(seed=0)
            self.is_contact = None

        elif env_name == "pusht":
            from reproduce_pusht import replay_pusht_branch

            self._replay = replay_pusht_branch
            with np.load(bank_path) as d:
                self.raw_extra["init_state"] = d["init_state"]
                self.is_contact = d["is_contact_base"].astype(bool)
            self.world = swm.World(
                env_name="swm/PushT-v1",
                num_envs=1,
                image_shape=(224, 224),
                max_episode_steps=300,
            )
            self.env = self.world.envs.envs[0]
            self.env_u = self.env.unwrapped
            self.env.reset(seed=0)
            self.env_u.with_target = True

        elif env_name == "tworooms":
            from reproduce_tworooms import replay_tworooms_branch

            self._replay = replay_tworooms_branch
            with np.load(bank_path) as d:
                self.raw_extra["init_state"] = d["init_state"]
                self.is_contact = d["is_contact_base"].astype(bool)
            self.world = swm.World(
                env_name="swm/TwoRoom-v1",
                num_envs=1,
                image_shape=(224, 224),
                max_episode_steps=300,
            )
            self.env = self.world.envs.envs[0]
            self.env_u = self.env.unwrapped
            self.env.reset(seed=0)

        else:
            raise ValueError(f"Unsupported env: {env_name}")

        self._cur_snap: Any = None
        self._cur_mj: Any = None
        self._cur_idx: int = -1

    def prepare_anchor(self, idx: int) -> int:
        """Restore step-10 anchor state and return max pixel diff vs bank.context_imgs[idx, 2]."""
        self._cur_idx = idx
        if self.env_name == "reacher":
            self.env_u.reset(seed=0)
            physics = self.env_u.env.physics
            self.env_u.set_state(self.bank.qpos10[idx], self.bank.qvel10[idx])
            im10 = self.env_u.render(224, 224).copy()
            self._cur_snap = self._snapshot_data(physics)
        elif self.env_name == "cube":
            self.env.reset(seed=0)
            mj_m, mj_d = self._get_mj(self.env_u)
            mj_d.qpos[:] = self.bank.qpos10[idx]
            mj_d.qvel[:] = self.bank.qvel10[idx]
            mp, mq, ct = self.raw_extra["mocap_pos10"], self.raw_extra["mocap_quat10"], self.raw_extra["ctrl10"]
            if mp.shape[1] > 0:
                mj_d.mocap_pos[:] = mp[idx]
                mj_d.mocap_quat[:] = mq[idx]
            if ct.shape[1] > 0:
                mj_d.ctrl[:] = ct[idx]
            self._mujoco.mj_forward(mj_m, mj_d)
            im10 = self._render_cube(self.env_u, 224)
            self._cur_snap = self._snapshot_cube(self.env, self.env_u, mj_m, mj_d)
            self._cur_mj = (mj_m, mj_d)
        else:
            r_ctx = self._replay(
                self.env,
                self.env_u,
                self.raw_extra["init_state"][idx],
                self.bank.ctx_actions[idx],
                None,
                render_ctx=True,
            )
            im10 = r_ctx["ctx_imgs"][2]

        ref_im10 = self.bank.context_imgs[idx, 2]
        return int(np.abs(im10.astype(np.int16) - ref_im10.astype(np.int16)).max())

    def render_branch(self, a_pert: np.ndarray) -> np.ndarray:
        idx = self._cur_idx
        if self.env_name == "reacher":
            self._restore_data(self.env_u.env.physics, self._cur_snap)
            for k in range(BLOCK_LEN):
                self.env_u.step(a_pert[k])
            return self.env_u.render(224, 224).copy()
        if self.env_name == "cube":
            mj_m, mj_d = self._cur_mj
            self._restore_cube(mj_m, mj_d, self._cur_snap)
            for k in range(BLOCK_LEN):
                self.env_u.step(a_pert[k])
            return self._render_cube(self.env_u, 224)
        return self._replay(
            self.env,
            self.env_u,
            self.raw_extra["init_state"][idx],
            self.bank.ctx_actions[idx],
            a_pert,
            render_end=True,
        )["im_end"]

    def close(self) -> None:
        self.world.close()


def _stats(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "iqr": [float("nan"), float("nan")]}
    return {
        "n": int(fin.size),
        "mean": float(np.mean(fin)),
        "median": float(np.median(fin)),
        "iqr": [float(np.percentile(fin, 25)), float(np.percentile(fin, 75))],
    }


def _aggregate_records(
    recs: List[Dict[str, Any]],
    eps_keys: List[str],
    cutoffs: List[int],
    n_layers: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ek in eps_keys:
        sub = [r for r in recs if r["eps_key"] == ek]
        if not sub:
            out[ek] = {"n_pairs": 0, "skipped": True}
            continue
        by_cut: Dict[str, Any] = {}
        for c in cutoffs:
            ck = str(c)
            part_keys = (
                "moving_core_abs_share",
                "boundary_ring_abs_share",
                "static_background_abs_share",
                "moving_core_mean",
                "boundary_ring_mean",
                "static_background_mean",
                "moving_core_n",
                "boundary_ring_n",
                "static_background_n",
            )
            by_cut[ck] = {
                "per_patch_partition": {pk: _stats([r["part_sum"][ck][pk] for r in sub]) for pk in part_keys},
                "group_splice_alpha": {
                    gk: _stats([r["group_alpha"][ck][gk] for r in sub])
                    for gk in ("moving_core", "boundary_ring", "static_background")
                },
                "group_splice_cos": {
                    gk: _stats([r["group_cos"][ck][gk] for r in sub])
                    for gk in ("moving_core", "boundary_ring", "static_background")
                },
            }
        attn_keys = ("fg_to_fg_mean", "fg_to_bg_mean", "fg_selectivity", "fg_to_fg_mass", "cls_to_fg_mass", "cls_to_bg_mass")
        attn_agg = {
            ak: [float(np.nanmedian([r["attn_decomp"][ak][l] for r in sub])) for l in range(n_layers)]
            for ak in attn_keys
        }
        out[ek] = {
            "n_pairs": len(sub),
            "skipped": False,
            "by_cutoff": by_cut,
            "attention_decomp_median": attn_agg,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B: Counterfactual Spatial CAAP on LeWM ViT-tiny")
    parser.add_argument("--env", choices=sorted(ENV_DEFAULTS.keys()), required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-npz", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Number of anchors (0 = mode default)")
    parser.add_argument("--eps-indices", type=str, default="0,2", help="Comma-separated indices into bank.eps_grid")
    parser.add_argument("--dims", type=str, default="all", help="'all' or comma-separated action dims")
    parser.add_argument("--cutoffs", type=str, default="2,4,6,8,10,11", help="Comma-separated CAAP layer cutoffs l_e")
    parser.add_argument("--padding", type=int, default=1, help="CAAP box padding radius (0=single patch, 1=3x3)")
    parser.add_argument("--diff-threshold", type=float, default=0.0, help="Pixel diff threshold for moving_core")
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--trust-config", action="store_true", help="Acknowledge trusting checkpoint config.json for Hydra instantiate")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if not args.trust_config:
        raise SystemExit(
            "Refusing to instantiate checkpoint config.json without --trust-config (PR #5 security guard)."
        )

    defaults = ENV_DEFAULTS[args.env]
    ckpt_dir = args.ckpt_dir or defaults["ckpt_dir"]
    bank_path = args.bank or defaults["bank"]
    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")

    if args.smoke:
        limit = args.limit or 4
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "spatial" / f"smoke_{args.env}_caap.json")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / f"smoke_{args.env}_caap_maps.npz")
    elif args.quick:
        limit = args.limit or 15
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "spatial" / f"quick_{args.env}_caap.json")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / f"quick_{args.env}_caap_maps.npz")
    else:
        limit = args.limit or 50
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "spatial" / f"{args.env}_caap.json")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / f"{args.env}_caap_maps.npz")

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    eps_indices = [int(x) for x in args.eps_indices.split(",") if x.strip() != ""]
    cutoffs = [int(x) for x in args.cutoffs.split(",") if x.strip() != ""]

    bank = load_counterfactual_bank(bank_path)
    d_a = bank.action_dim
    dims = list(range(d_a)) if args.dims == "all" else [int(x) for x in args.dims.split(",") if x.strip() != ""]
    eps_keys = [f"{float(bank.eps_grid[ei]):g}" for ei in eps_indices]

    adapter = LeWMAdapter.from_checkpoint(
        ckpt_dir, device=device, freeze=True, trust_config=args.trust_config
    )
    comps = extract_vit_components(adapter)
    n_layers = len(comps.layers)
    cutoffs = [c for c in cutoffs if 0 <= c < n_layers]
    if not cutoffs:
        raise ValueError(f"No valid cutoffs inside [0, {n_layers - 1}]")
    img_tf = build_img_transform(224)

    renderer = _EnvRenderer(args.env, bank, bank_path)
    chosen_idxs = select_anchor_indices(bank.n_anchors, limit, renderer.is_contact, seed=args.seed)

    print(
        f"[Spatial CAAP:{args.env}:{mode_name}] device={device} | N={len(chosen_idxs)} | "
        f"eps={eps_keys} | dims={dims} | cutoffs={cutoffs} | padding={args.padding}"
    )

    records: List[Dict[str, Any]] = []
    alpha_maps_list: List[np.ndarray] = []
    moving_masks_list: List[np.ndarray] = []
    boundary_masks_list: List[np.ndarray] = []
    meta_eps_list: List[float] = []
    meta_anchor_list: List[int] = []
    meta_dim_list: List[int] = []
    meta_contact_list: List[bool] = []

    # Save up to 4 representative examples for plotting overlay heatmaps
    examples: Dict[str, List[Any]] = {
        "src_imgs": [], "tgt_imgs": [], "alpha_maps": [],
        "moving_masks": [], "boundary_masks": [], "eps": [], "dim": [], "anchor_idx": [],
    }
    max_ctx_pix_diff = 0
    max_enc_parity_diff = 0.0
    n_skipped_zero_diff = 0
    grid_h = grid_w = 0
    region_masks: Optional[torch.Tensor] = None
    t0 = time.time()

    try:
        for step_i, anc_idx in enumerate(chosen_idxs):
            anc_idx = int(anc_idx)
            ctx_diff = renderer.prepare_anchor(anc_idx)
            max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_diff)
            pix_tol = 1 if args.env == "cube" else 0
            assert ctx_diff <= pix_tol, f"Anchor {anc_idx}: ctx pix diff {ctx_diff} > {pix_tol}"

            a_base = bank.base_actions[anc_idx]
            is_c = bool(renderer.is_contact[anc_idx]) if renderer.is_contact is not None else False

            for ei, ek in zip(eps_indices, eps_keys):
                eps = float(bank.eps_grid[ei])
                h_v = bank.h_vec(eps, A_MIN, A_MAX)
                for dim_i in dims:
                    delta = bank.D_std[dim_i] * h_v[dim_i]
                    a_p, a_m = a_base.copy(), a_base.copy()
                    a_p[:, dim_i] += delta
                    a_m[:, dim_i] -= delta
                    im_src = renderer.render_branch(a_p)
                    im_tgt = renderer.render_branch(a_m)

                    x_src = preprocess_single(im_src, img_tf, device)
                    x_tgt = preprocess_single(im_tgt, img_tf, device)

                    if region_masks is None:
                        # Infer actual patch count from encoder embeddings
                        from icwm.spatial_caap import _embed_pixels

                        n_patches = int(_embed_pixels(comps, x_src).shape[1] - 1)
                        grid_h, grid_w = infer_patch_grid(n_patches)
                        region_masks = build_patch_regions(grid_h, grid_w, padding=args.padding).to(device)
                        # Exact parity check against native adapter.encode on first pair
                        with torch.inference_mode():
                            z_nat, _ = adapter.encode(x_src)
                        full_mask = torch.ones(1, n_patches, dtype=torch.bool, device=device)
                        p_chk = run_caap_region_patching(
                            adapter, x_src, x_tgt, full_mask, layer_start=0, layer_end=n_layers - 1
                        )
                        max_enc_parity_diff = max(
                            max_enc_parity_diff,
                            float((p_chk["z_src"] - z_nat[0]).abs().max().item()),
                            float((p_chk["z_patched"][0] - z_nat[0]).abs().max().item()),
                        )
                        print(f"[Parity] Patch grid={grid_h}x{grid_w} | enc max_abs_diff={max_enc_parity_diff:.2e}")
                        assert max_enc_parity_diff < 1e-4, f"CAAP ViT parity mismatch: {max_enc_parity_diff:.2e}"

                    part = partition_patches_by_pixel_diff(
                        im_src, im_tgt, grid_h, grid_w, padding=args.padding, threshold=args.diff_threshold
                    )
                    if not part["moving_core"].any():
                        n_skipped_zero_diff += 1
                        continue

                    # Exact 3-group masks: [moving_core, boundary_ring, static_background]
                    grp_names = ("moving_core", "boundary_ring", "static_background")
                    grp_masks = torch.stack(
                        [torch.from_numpy(part[g]) for g in grp_names], dim=0
                    ).to(device=device, dtype=torch.bool)

                    # Skip if embedding diff is degenerate
                    with torch.inference_mode():
                        z_pair, _ = adapter.encode(torch.cat([x_src, x_tgt], dim=0))
                    if float((z_pair[0] - z_pair[1]).norm().item()) <= 1e-6:
                        n_skipped_zero_diff += 1
                        continue

                    part_sum_by_cut: Dict[str, Any] = {}
                    grp_alpha_by_cut: Dict[str, Any] = {}
                    grp_cos_by_cut: Dict[str, Any] = {}
                    pair_maps = np.empty((len(cutoffs), grid_h, grid_w), dtype=np.float32)

                    for ci, cutoff in enumerate(cutoffs):
                        ck = str(cutoff)
                        res_p = run_caap_region_patching(
                            adapter, x_src, x_tgt, region_masks,
                            layer_start=0, layer_end=cutoff, query_chunk_size=args.query_chunk_size,
                        )
                        sc_p = score_caap_embeddings(res_p["z_src"], res_p["z_tgt"], res_p["z_patched"])
                        pair_maps[ci] = sc_p["alpha"].reshape(grid_h, grid_w).astype(np.float32)
                        part_sum_by_cut[ck] = summarize_caap_by_partition(sc_p["alpha"], part)

                        res_g = run_caap_region_patching(
                            adapter, x_src, x_tgt, grp_masks,
                            layer_start=0, layer_end=cutoff, query_chunk_size=3,
                        )
                        sc_g = score_caap_embeddings(res_g["z_src"], res_g["z_tgt"], res_g["z_patched"])
                        grp_alpha_by_cut[ck] = {
                            g: (float(sc_g["alpha"][gi]) if part[g].any() else float("nan"))
                            for gi, g in enumerate(grp_names)
                        }
                        grp_cos_by_cut[ck] = {
                            g: (float(sc_g["cos_signed"][gi]) if part[g].any() else float("nan"))
                            for gi, g in enumerate(grp_names)
                        }

                    attn_dec = compute_attention_decomposition(adapter, x_src, part["moving_core"])

                    records.append(
                        {
                            "anchor_idx": anc_idx,
                            "eps_key": ek,
                            "dim_i": dim_i,
                            "is_contact": is_c,
                            "part_sum": part_sum_by_cut,
                            "group_alpha": grp_alpha_by_cut,
                            "group_cos": grp_cos_by_cut,
                            "attn_decomp": attn_dec,
                        }
                    )
                    alpha_maps_list.append(pair_maps)
                    moving_masks_list.append(part["moving_core"].reshape(grid_h, grid_w))
                    boundary_masks_list.append(part["boundary_ring"].reshape(grid_h, grid_w))
                    meta_eps_list.append(eps)
                    meta_anchor_list.append(anc_idx)
                    meta_dim_list.append(dim_i)
                    meta_contact_list.append(is_c)

                    if len(examples["src_imgs"]) < 4 and ei == eps_indices[0] and dim_i == dims[0]:
                        examples["src_imgs"].append(im_src)
                        examples["tgt_imgs"].append(im_tgt)
                        examples["alpha_maps"].append(pair_maps)
                        examples["moving_masks"].append(part["moving_core"].reshape(grid_h, grid_w))
                        examples["boundary_masks"].append(part["boundary_ring"].reshape(grid_h, grid_w))
                        examples["eps"].append(eps)
                        examples["dim"].append(dim_i)
                        examples["anchor_idx"].append(anc_idx)

            if (step_i + 1) % max(1, len(chosen_idxs) // 10) == 0 or (step_i + 1) == len(chosen_idxs):
                el = time.time() - t0
                rate = (step_i + 1) / max(el, 1e-6)
                eta = (len(chosen_idxs) - step_i - 1) / max(rate, 1e-6)
                print(
                    f"  [{step_i + 1:3d}/{len(chosen_idxs)}] {el:5.1f}s (ETA {eta:.0f}s) | "
                    f"pairs={len(records)} | skipped={n_skipped_zero_diff}"
                )
    finally:
        renderer.close()
        assert count_active_hooks(adapter.model) == 0, "Lingering hooks detected on adapter.model!"

    summary_overall = _aggregate_records(records, eps_keys, cutoffs, n_layers)
    report: Dict[str, Any] = {
        "provenance": {
            "script": "scripts/stage2b_spatial_caap.py",
            "mode": mode_name,
            "env": args.env,
            "ckpt_dir": str(ckpt_dir),
            "ckpt_weights_sha256": sha256_file(ckpt_dir / "weights.pt"),
            "worldmodellens_revision": get_wml_revision(),
            "bank_path": str(bank_path),
            "torch_version": torch.__version__,
            "n_anchors": int(len(chosen_idxs)),
            "n_pairs_evaluated": len(records),
            "n_pairs_skipped_zero_diff": n_skipped_zero_diff,
            "eps_keys": eps_keys,
            "dims": dims,
            "cutoffs": cutoffs,
            "padding": args.padding,
            "diff_threshold": args.diff_threshold,
            "patch_grid": [grid_h, grid_w],
            "max_ctx_pix_diff": max_ctx_pix_diff,
            "max_enc_parity_diff": max_enc_parity_diff,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "summary_by_eps": summary_overall,
    }
    if renderer.is_contact is not None:
        report["regimes"] = {
            "free_space": _aggregate_records([r for r in records if not r["is_contact"]], eps_keys, cutoffs, n_layers),
            "contact": _aggregate_records([r for r in records if r["is_contact"]], eps_keys, cutoffs, n_layers),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_dict: Dict[str, Any] = {
        "alpha_maps": np.stack(alpha_maps_list, axis=0) if alpha_maps_list else np.empty((0, len(cutoffs), grid_h, grid_w), dtype=np.float32),
        "moving_masks": np.stack(moving_masks_list, axis=0) if moving_masks_list else np.empty((0, grid_h, grid_w), dtype=bool),
        "boundary_masks": np.stack(boundary_masks_list, axis=0) if boundary_masks_list else np.empty((0, grid_h, grid_w), dtype=bool),
        "pair_eps": np.asarray(meta_eps_list, dtype=np.float64),
        "pair_anchor_idx": np.asarray(meta_anchor_list, dtype=np.int64),
        "pair_dim_idx": np.asarray(meta_dim_list, dtype=np.int64),
        "pair_is_contact": np.asarray(meta_contact_list, dtype=bool),
        "cutoffs": np.asarray(cutoffs, dtype=np.int64),
        "eps_values": np.asarray([float(k) for k in eps_keys], dtype=np.float64),
    }
    if examples["src_imgs"]:
        save_dict.update(
            {
                "ex_src_imgs": np.stack(examples["src_imgs"], axis=0),
                "ex_tgt_imgs": np.stack(examples["tgt_imgs"], axis=0),
                "ex_alpha_maps": np.stack(examples["alpha_maps"], axis=0),
                "ex_moving_masks": np.stack(examples["moving_masks"], axis=0),
                "ex_boundary_masks": np.stack(examples["boundary_masks"], axis=0),
                "ex_eps": np.asarray(examples["eps"], dtype=np.float64),
                "ex_dim": np.asarray(examples["dim"], dtype=np.int64),
                "ex_anchor_idx": np.asarray(examples["anchor_idx"], dtype=np.int64),
            }
        )
    np.savez_compressed(out_npz, **save_dict)

    print("\n" + "=" * 96)
    print(f"SPATIAL CAAP SUMMARY ({args.env}, N={len(chosen_idxs)}, pairs={len(records)}, pad={args.padding})")
    print("=" * 96)
    for ek in eps_keys:
        blk = summary_overall[ek]
        if blk.get("skipped"):
            print(f"[eps={ek}] skipped")
            continue
        print(f"\n[eps={ek}] (n={blk['n_pairs']} pairs) — Exact Group-Splice α & Per-Patch |α| Share:")
        print(f"  {'l_e':>4} | {'α_move':>7} | {'α_ring':>7} | {'α_bg':>7} | {'|α|_move%':>9} | {'|α|_ring%':>9} | {'|α|_bg%':>8}")
        for c in cutoffs:
            bc = blk["by_cutoff"][str(c)]
            ga = bc["group_splice_alpha"]
            ps = bc["per_patch_partition"]
            print(
                f"  {c:4d} | {ga['moving_core']['median']:7.3f} | {ga['boundary_ring']['median']:7.3f} | "
                f"{ga['static_background']['median']:7.3f} | {ps['moving_core_abs_share']['median']*100:8.1f}% | "
                f"{ps['boundary_ring_abs_share']['median']*100:8.1f}% | {ps['static_background_abs_share']['median']*100:7.1f}%"
            )
    print(f"\n[Saved] JSON: {out_json}")
    print(f"[Saved] NPZ:  {out_npz}")


if __name__ == "__main__":
    main()
