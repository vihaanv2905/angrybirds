#!/usr/bin/env python3
"""Rigorous Wind Domain Randomization Benchmark (`rliable` + Anthropic Eval Suite).

Evaluates one or multiple seed runs (`runs/<name>` or `.npz` actor checkpoints) across:
  1. Calm Regression Suite (L1-L4 + 50 fixed held-out levels at 0 m/s wind)
  2. Stratified 9-Regime Atmospheric Capability Matrix (headwinds, tailwinds,
     updrafts, downdrafts, altitude shear)
  3. Random 360-degree Gusting Wind + Stochastic `pass@k` / `pass^k` Reliability
  4. Counterfactual "Wind-Masked" Ablation (zeros out the 6 wind extrinsics on
     the exact same levels/winds to prove causal wind reading & force control)
  5. Action-Bound & Force-Adaptation Transcripts (`draw` saturation rate,
     headwind minus tailwind draw delta, angle compensation).

Usage:
    python scripts/eval_wind_dr.py runs/w1_wind_adr_s0 runs/w1_wind_adr_s1 --out runs/wind_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from angrybirds.config import UNUSED_BIRD_POINTS  # noqa: E402
from angrybirds.env import WIND_OBS_DIM, observe  # noqa: E402
from angrybirds.eval_metrics import (action_health_diagnostics, interquartile_mean,
                                     optimality_gap, pass_k_metrics,
                                     performance_profile, stratified_bootstrap_ci)  # noqa: E402
from angrybirds.generator import random_level  # noqa: E402
from angrybirds.levels import STARTER_LEVELS  # noqa: E402
from angrybirds.policy import NumpyPolicy  # noqa: E402
from angrybirds.wind import CANONICAL_WIND_REGIMES, WindDomain, WindField  # noqa: E402
from angrybirds.world import GameWorld  # noqa: E402


def play_episode(level, poses, policy: NumpyPolicy, wind: WindField,
                 wind_domain: WindDomain, birds: int = 3,
                 mask_wind_obs: bool = False,
                 stochastic_rng: np.random.Generator | None = None,
                 launch_noise: tuple[float, float] = (0.3, 0.01)) -> dict:
    """Execute one episode with optional wind-observation masking or stochastic
    gusts/launch noise (for `pass@k` and `pass^k` reliability trials)."""
    level.birds = birds
    launcher = policy.launcher
    cur_wind = wind_domain.certify_solvable(wind, level, launcher) if not wind.is_calm else wind
    micro = (wind_domain.sample_micro_gust(stochastic_rng, scale=1.0, deterministic=False)
             if stochastic_rng is not None else (0.0, 0.0))
    gw = GameWorld(level, poses=poses, wind=cur_wind, micro_gust=micro)
    total, shots, cleared = 0, [], False
    prev_shot = None

    while True:
        pig_xs = [e.body.position.x for e in gw.alive("pig")]
        phi_before = gw.damage_progress()
        obs_wind = WindField.calm() if mask_wind_obs else cur_wind
        obs = observe(gw, wind_obs=policy.wind_obs, wind=obs_wind, prev_shot=prev_shot)
        if mask_wind_obs and policy.wind_obs:
            # Explicitly zero the 6-D wind extrinsics block [473:479]
            base = 1 + 8 * 4 + 40 * 11
            obs[base: base + WIND_OBS_DIM] = 0.0
        act = policy.act(obs)
        angle, draw = launcher.action_to_shot(act)
        exec_angle, exec_draw = angle, draw
        if stochastic_rng is not None:
            exec_angle += float(stochastic_rng.normal(0.0, launch_noise[0]))
            exec_draw = float(np.clip(exec_draw + stochastic_rng.normal(0.0, launch_noise[1]), 0.0, 1.0))
        L = launcher.launch(exec_angle, exec_draw)
        res = gw.shoot(L.position, L.velocity)
        damage_delta = max(0.0, gw.damage_progress() - phi_before)
        pts = res.score
        cleared = gw.pigs_left == 0
        if cleared:
            pts += UNUSED_BIRD_POINTS * gw.birds_left
        total += pts
        imp_x = res.first_impact[0] if res.first_impact is not None else (
            res.trajectory[-1][0] if res.trajectory else 0.0)
        miss_dx = min((imp_x - px for px in pig_xs), key=abs) if pig_xs else 0.0
        shots.append({
            "angle": round(angle, 2),
            "draw": round(draw, 4),
            "points": int(pts),
            "pigs_killed": res.pigs_killed,
            "wind_speed": round(cur_wind.speed, 2),
            "wind_angle_deg": round(cur_wind.angle_deg, 1),
            "miss_dx": round(float(miss_dx), 2),
        })
        if cleared or gw.birds_left == 0:
            break
        prev_shot = {
            "action": (float(act[0]), float(act[1])),
            "impact_x": imp_x,
            "miss_dx": miss_dx,
            "damage_delta": damage_delta,
        }
        if stochastic_rng is not None and not cur_wind.is_calm:
            cur_wind = wind_domain.shift_between_shots(cur_wind, stochastic_rng, level=level, launcher=launcher)
            micro = wind_domain.sample_micro_gust(stochastic_rng, scale=1.0, deterministic=False)
            gw.set_wind(cur_wind, micro_gust=micro)

    gw.close()
    max_sc = max(level.max_score(), 1)
    return {
        "level": level.name,
        "score": int(total),
        "max_score": level.max_score(),
        "frac_max": float(total / max_sc),
        "cleared": bool(cleared),
        "shots": shots,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", help="one or more run directories or policy.npz paths (e.g. 3 seeds)")
    ap.add_argument("--levels", type=int, default=50, help="number of held-out random layouts")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=5, help="stochastic trials k for pass@k and pass^k")
    ap.add_argument("--birds", type=int, default=3)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    policies = [NumpyPolicy(p) for p in args.policies]
    domain = WindDomain()
    starters = [(STARTER_LEVELS[k](), GameWorld.settled_poses(STARTER_LEVELS[k]())) for k in STARTER_LEVELS]
    rng = np.random.default_rng(10_000 + args.eval_seed)
    heldout = []
    for _ in range(args.levels):
        lvl = random_level(rng)
        heldout.append((lvl, GameWorld.settled_poses(lvl)))

    report = {
        "policies": [str(p.path) for p in policies],
        "n_seeds": len(policies),
        "n_heldout_levels": len(heldout),
        "regimes": {},
    }

    # 1 & 2. Evaluate every canonical regime across all seeds x held-out levels
    for reg_name, wf in CANONICAL_WIND_REGIMES.items():
        seed_fracs, seed_clears, all_shots = [], [], []
        for pol in policies:
            eps = [play_episode(l, p, pol, wf, domain, birds=args.birds) for l, p in heldout]
            seed_fracs.append([e["frac_max"] for e in eps])
            seed_clears.append([e["cleared"] for e in eps])
            all_shots.extend(s for e in eps for s in e["shots"])
        mat = np.asarray(seed_fracs, dtype=np.float64)
        report["regimes"][reg_name] = {
            "wind": wf.label(),
            "iqm_frac_max": stratified_bootstrap_ci(mat, interquartile_mean, n_boot=1000),
            "mean_frac_max": round(float(np.mean(mat)), 4),
            "optimality_gap_085": round(optimality_gap(mat, 0.85), 4),
            "clear_rate": round(float(np.mean(seed_clears)), 4),
            "action_health": action_health_diagnostics(all_shots),
        }

    # 3. Counterfactual Wind-Aware vs. Wind-Masked Ablation on Strong Winds
    strong_winds = [CANONICAL_WIND_REGIMES["headwind_strong"], CANONICAL_WIND_REGIMES["tailwind_strong"]]
    aware_mat, masked_mat = [], []
    for pol in policies:
        aw, mk = [], []
        for idx, (l, p) in enumerate(heldout):
            wf = strong_winds[idx % 2]
            aw.append(play_episode(l, p, pol, wf, domain, birds=args.birds, mask_wind_obs=False)["frac_max"])
            mk.append(play_episode(l, p, pol, wf, domain, birds=args.birds, mask_wind_obs=True)["frac_max"])
        aware_mat.append(aw)
        masked_mat.append(mk)
    aw_iqm = interquartile_mean(aware_mat)
    mk_iqm = interquartile_mean(masked_mat)
    report["counterfactual_wind_ablation"] = {
        "wind_aware_iqm": round(aw_iqm, 4),
        "wind_masked_iqm": round(mk_iqm, 4),
        "causal_wind_gain_iqm": round(aw_iqm - mk_iqm, 4),
    }

    # 4. Stochastic 360-deg Gusting Reliability (`pass@k` & `pass^k`)
    w_rng = np.random.default_rng(40_000 + args.eval_seed)
    random_winds = [domain.sample(w_rng, level=l, launcher=policies[0].launcher, scale=1.0)
                    for l, _ in heldout]
    trial_clears = []
    gust_fracs = []
    for s_idx, pol in enumerate(policies):
        t_rng = np.random.default_rng(50_000 + s_idx * 100 + args.eval_seed)
        seed_f = []
        for (l, p), wf in zip(heldout, random_winds):
            lvl_trials = []
            lvl_fracs = []
            for _ in range(args.trials):
                ep = play_episode(l, p, pol, wf, domain, birds=args.birds, stochastic_rng=t_rng)
                lvl_trials.append(ep["cleared"])
                lvl_fracs.append(ep["frac_max"])
            trial_clears.append(lvl_trials)
            seed_f.append(lvl_fracs)
        gust_fracs.append(seed_f)
    gust_arr = np.asarray(gust_fracs, dtype=np.float64)  # (n_seeds, n_levels, k_trials)
    report["stochastic_360_gust_reliability"] = {
        "trials_k": args.trials,
        **pass_k_metrics(np.asarray(trial_clears, dtype=bool)),
        "iqm_frac_max": stratified_bootstrap_ci(gust_arr, interquartile_mean, n_boot=1000),
        "performance_profile": performance_profile(gust_arr),
    }

    # 5. Wind Force-Modulation Signature (Headwind Draw minus Tailwind Draw)
    hw_d = report["regimes"]["headwind_strong"]["action_health"]["draw_mean"]
    tw_d = report["regimes"]["tailwind_strong"]["action_health"]["draw_mean"]
    report["force_modulation_signature"] = {
        "headwind_mean_draw": hw_d,
        "tailwind_mean_draw": tw_d,
        "headwind_minus_tailwind_draw": round(hw_d - tw_d, 4),
        "calm_starter_scores": {
            l.name: round(float(np.mean([
                play_episode(l, p, pol, WindField.calm(), domain, birds=args.birds)["score"]
                for pol in policies
            ])), 1)
            for l, p in starters
        },
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n")


if __name__ == "__main__":
    main()
