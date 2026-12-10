#!/usr/bin/env python3
"""Stage A / Part 3: train the aiming policy π_aim with PPO (Stable-Baselines3, CPU),
with optional 360-degree Wind Domain Randomization, OpenAI ADR curriculum,
bounded-mean anti-saturation PPO, and `rliable` + Anthropic evaluation suites.

Writes a small, committable summary to runs/<run_name>/:
  config.yaml   every setting + git commit
  metrics.csv   one row per evaluation (calm regression + wind IQM + ADR + draw health)
  eval.json     final evaluation, shot by shot
  policy.npz    the actor network as plain numpy (~1 MB, no torch needed)
  policy_best.npz  best checkpoint actor selected by composite IQM
and the full SB3 checkpoint + TensorBoard logs to --ckpt-dir (scratch).

Typical runs:
  # Legacy calm-air baseline (100% backward compatible):
  python train/aim_ppo.py --run-name a3_mix --level-mix 0.8 --total-steps 5000000

  # Wind Domain Randomization + ADR + Bounded-Mean PPO:
  python train/aim_ppo.py --run-name w1_wind_adr_s0 --wind-dr --level-mix 0.8 \
      --total-steps 5000000 --lr 1.5e-4 --ent-coef 0.005 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from angrybirds.config import UNUSED_BIRD_POINTS  # noqa: E402
from angrybirds.env import AngryBirdsEnv, observe  # noqa: E402
from angrybirds.eval_metrics import (action_health_diagnostics, interquartile_mean,
                                     optimality_gap)  # noqa: E402
from angrybirds.generator import random_level  # noqa: E402
from angrybirds.launchers import make_launcher  # noqa: E402
from angrybirds.levels import STARTER_LEVELS  # noqa: E402
from angrybirds.wind import CANONICAL_WIND_REGIMES, WindADR, WindDomain, WindField  # noqa: E402
from angrybirds.world import GameWorld  # noqa: E402


# ------------------------------------------------------------------ helpers
def effective_min_draw(args) -> float | None:
    md = getattr(args, "min_draw", None)
    if md is not None:
        return float(md)
    if getattr(args, "wind_dr", False) and getattr(args, "launcher", "arm") == "arm":
        # Active ballistic draw band [0.70, 1.00] spans ~15 m to ~47 m range,
        # eliminating the dead [0.45, 0.69] sub-14 m zone that caused draw=1.0 saturation.
        return 0.70
    return None


def build_wind_domain(args) -> WindDomain | None:
    if not getattr(args, "wind_dr", False):
        return None
    return WindDomain(
        max_tailwind=args.max_tailwind,
        max_headwind=args.max_headwind,
        max_vertical=args.max_vertical,
        max_shear=args.max_shear,
        inter_shot_speed_std=args.inter_shot_speed_std,
        inter_shot_angle_std=args.inter_shot_angle_std,
        turbulence_std=args.turbulence_std,
        calm_prob=args.calm_prob,
    )


def align_batch_size(n_envs: int, n_steps: int, requested: int) -> int:
    """Pick the closest exact divisor of `n_envs * n_steps` to avoid SB3's
    truncated-minibatch gradient variance (index.html Issue #9)."""
    buf = max(n_envs * n_steps, 1)
    if buf % requested == 0:
        return requested
    divisors = [d for d in range(16, buf + 1) if buf % d == 0]
    if not divisors:
        return min(requested, buf)
    return min(divisors, key=lambda d: abs(d - requested))


def make_lr_schedule(lr: float, mode: str, min_ratio: float = 0.10):
    if mode == "constant":
        return float(lr)
    if mode == "cosine":
        def _cos(progress_remaining: float) -> float:
            # progress_remaining goes from 1.0 -> 0.0
            t = 1.0 - min(max(progress_remaining, 0.0), 1.0)
            return float(lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t))))
        return _cos

    def _lin(progress_remaining: float) -> float:
        p = min(max(progress_remaining, 0.0), 1.0)
        return float(lr * (min_ratio + (1.0 - min_ratio) * p))
    return _lin


# ------------------------------------------------------------------ levels
class LevelMix:
    """Each episode: a random generated layout with probability `p`, else one
    of the starter levels. Picklable, so it works in SubprocVecEnv workers."""

    def __init__(self, starters: list[str], p: float):
        self.starters, self.p = starters, p

    def __call__(self, rng: np.random.Generator):
        if not self.starters or rng.random() < self.p:
            return random_level(rng)
        return STARTER_LEVELS[self.starters[int(rng.integers(len(self.starters)))]]()


def make_env(rank: int, args):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        starters = [s for s in args.levels.split(",") if s]
        w_dom = build_wind_domain(args)
        reward_mode = args.reward_mode
        if reward_mode == "auto":
            reward_mode = "wind_shaped" if w_dom is not None else "score"
        shaping = 0.0 if reward_mode == "wind_shaped" else args.shaping
        init_scale = args.adr_init if (w_dom is not None and args.wind_adr) else 1.0
        b_prob = args.adr_boundary_prob if (w_dom is not None and args.wind_adr) else 0.0
        kw = dict(
            birds=args.birds,
            slingshot=make_launcher(args.launcher, min_draw_frac=effective_min_draw(args)),
            launch_noise=(args.noise_angle, args.noise_draw),
            reward_mode=reward_mode,
            shaping=shaping,
            wind_domain=w_dom,
            wind_obs=True if w_dom is not None else args.wind_obs,
            wind_scale=init_scale,
            boundary_prob=b_prob,
        )
        if args.level_mix > 0:
            env = AngryBirdsEnv(generator=LevelMix(starters, args.level_mix), **kw)
        else:
            env = AngryBirdsEnv(levels=starters, **kw)
        env = Monitor(env)
        env.reset(seed=args.seed * 1000 + rank)
        return env
    return _init


# -------------------------------------------------------------- evaluation
def play_level(level, poses, policy_fn, launcher, birds: int,
               wind: WindField | None = None, wind_obs: bool = False,
               wind_domain: WindDomain | None = None,
               shift_rng: np.random.Generator | None = None) -> dict:
    """Play one level deterministically with `policy_fn(obs) -> action`,
    preserving closed-loop previous-shot feedback and optional inter-shot wind."""
    level.birds = birds
    cur_wind = wind or WindField.calm()
    if wind_domain is not None and not cur_wind.is_calm:
        cur_wind = wind_domain.certify_solvable(cur_wind, level, launcher)
    gw = GameWorld(level, poses=poses, wind=cur_wind)
    total, shots, cleared = 0, [], False
    prev_shot = None
    while True:
        pig_xs_before = [e.body.position.x for e in gw.alive("pig")]
        phi_before = gw.damage_progress()
        obs = observe(gw, wind_obs=wind_obs, wind=cur_wind, prev_shot=prev_shot)
        a = np.asarray(policy_fn(obs), dtype=np.float64)
        angle, draw = launcher.action_to_shot(a)
        L = launcher.launch(angle, draw)
        res = gw.shoot(L.position, L.velocity)
        damage_delta = max(0.0, gw.damage_progress() - phi_before)
        pts = res.score
        cleared = gw.pigs_left == 0
        if cleared:
            pts += UNUSED_BIRD_POINTS * gw.birds_left
        total += pts
        imp_x = res.first_impact[0] if res.first_impact is not None else (
            res.trajectory[-1][0] if res.trajectory else 0.0)
        miss_dx = min((imp_x - px for px in pig_xs_before), key=abs) if pig_xs_before else 0.0
        shots.append({
            "angle": round(angle, 2),
            "draw": round(draw, 3),
            "points": int(pts),
            "pigs_killed": res.pigs_killed,
            "wind_speed": round(cur_wind.speed, 2),
            "wind_angle_deg": round(cur_wind.angle_deg, 1),
            "miss_dx": round(float(miss_dx), 2),
        })
        if cleared or gw.birds_left == 0:
            break
        prev_shot = {
            "action": (float(a[0]), float(a[1])),
            "impact_x": imp_x,
            "miss_dx": miss_dx,
            "damage_delta": damage_delta,
        }
        if wind_domain is not None and shift_rng is not None and not cur_wind.is_calm:
            cur_wind = wind_domain.shift_between_shots(cur_wind, shift_rng, level=level, launcher=launcher)
            gw.set_wind(cur_wind)
    gw.close()
    max_sc = max(level.max_score(), 1)
    return {
        "level": level.name,
        "score": int(total),
        "cleared": cleared,
        "max_score": level.max_score(),
        "frac_max": round(float(total / max_sc), 4),
        "wind": {"speed": round(cur_wind.speed, 2), "angle_deg": round(cur_wind.angle_deg, 1),
                 "shear": round(cur_wind.shear, 2)},
        "shots": shots,
    }


class EvalSuite:
    """Dual evaluation harness (Anthropic Regression vs. Capability + `rliable` IQM):
    1. Calm Regression Suite: 4 starters + 50 held-out layouts at zero wind.
    2. Stratified Wind Capability Suite (when `--wind-dr` is on): 4 starters +
       50 held-out layouts paired deterministically with strong headwinds,
       tailwinds, oblique updrafts/downdrafts, and 360-deg certified winds."""

    STRATIFIED_CYCLE = (
        "headwind_strong", "tailwind_strong", "headwind_updraft",
        "headwind_downdraft", "tailwind_updraft", "headwind_moderate",
        "tailwind_moderate", "cross_downdraft",
    )

    def __init__(self, args):
        self.args = args
        self.launcher = make_launcher(args.launcher, min_draw_frac=effective_min_draw(args))
        self.wind_domain = build_wind_domain(args)
        self.wind_obs = True if self.wind_domain is not None else bool(getattr(args, "wind_obs", False))
        self.starters = [(STARTER_LEVELS[n](), None) for n in args.levels.split(",") if n]
        self.starters = [(lvl, GameWorld.settled_poses(lvl)) for lvl, _ in self.starters]
        rng = np.random.default_rng(10_000 + args.eval_seed)       # fixed, never trained on
        self.heldout = []
        n_eval = args.eval_levels if (args.level_mix > 0 or self.wind_domain is not None) else 0
        for _ in range(n_eval):
            lvl = random_level(rng)
            self.heldout.append((lvl, GameWorld.settled_poses(lvl)))

        # Pre-build deterministic certified wind assignments for the Capability Suite
        self.wind_heldout_cases = []
        self.wind_starter_cases = []
        if self.wind_domain is not None:
            w_rng = np.random.default_rng(20_000 + args.eval_seed)
            for idx, (lvl, poses) in enumerate(self.heldout):
                if idx % 2 == 0:
                    reg = self.STRATIFIED_CYCLE[(idx // 2) % len(self.STRATIFIED_CYCLE)]
                    wf = self.wind_domain.certify_solvable(
                        CANONICAL_WIND_REGIMES[reg], lvl, self.launcher)
                else:
                    wf = self.wind_domain.sample(
                        w_rng, level=lvl, launcher=self.launcher, scale=1.0, boundary=(idx % 6 == 1))
                self.wind_heldout_cases.append((lvl, poses, wf))
            for reg_name in ("headwind_strong", "tailwind_strong"):
                for lvl, poses in self.starters:
                    wf = self.wind_domain.certify_solvable(
                        CANONICAL_WIND_REGIMES[reg_name], lvl, self.launcher)
                    self.wind_starter_cases.append((reg_name, lvl, poses, wf))

        bj = ROOT / "levels" / f"sweep_best_{args.launcher}.json"
        self.sweep_best = json.loads(bj.read_text()) if bj.exists() else {}

    def run(self, policy_fn) -> dict:
        b = self.args.birds
        # 1. Calm Regression Suite
        starter = [play_level(l, p, policy_fn, self.launcher, b, wind=WindField.calm(),
                              wind_obs=self.wind_obs) for l, p in self.starters]
        held = [play_level(l, p, policy_fn, self.launcher, b, wind=WindField.calm(),
                           wind_obs=self.wind_obs) for l, p in self.heldout]
        out = {"starter": starter, "heldout": held}
        summ = {}
        for r in starter:
            summ[f"score_{r['level']}"] = r["score"]
            if b == 1 and r["level"] in self.sweep_best:
                summ[f"frac_best_{r['level']}"] = round(
                    r["score"] / max(self.sweep_best[r["level"]]["score"], 1), 3)
        if held:
            fracs = [r["score"] / max(r["max_score"], 1) for r in held]
            summ["heldout_mean_score"] = round(float(np.mean([r["score"] for r in held])), 1)
            summ["heldout_clear_rate"] = round(float(np.mean([r["cleared"] for r in held])), 3)
            summ["heldout_mean_frac_max"] = round(float(np.mean(fracs)), 4)
            summ["heldout_iqm_frac_max"] = round(interquartile_mean(fracs), 4)

        # 2. Wind Capability Suite
        if self.wind_domain is not None and self.wind_heldout_cases:
            shift_rng = np.random.default_rng(30_000 + self.args.eval_seed)
            w_held = [
                play_level(l, p, policy_fn, self.launcher, b, wind=wf,
                           wind_obs=self.wind_obs, wind_domain=self.wind_domain,
                           shift_rng=shift_rng)
                for l, p, wf in self.wind_heldout_cases
            ]
            w_start = [
                {"regime": reg, **play_level(l, p, policy_fn, self.launcher, b, wind=wf,
                                             wind_obs=self.wind_obs)}
                for reg, l, p, wf in self.wind_starter_cases
            ]
            out["wind_heldout"] = w_held
            out["wind_starter"] = w_start
            w_fracs = [r["frac_max"] for r in w_held]
            all_shots = [s for r in w_held for s in r["shots"]]
            hw_draws = [s["draw"] for s in all_shots if abs(s["wind_angle_deg"]) > 135 and s["wind_speed"] > 2.0]
            tw_draws = [s["draw"] for s in all_shots if abs(s["wind_angle_deg"]) < 45 and s["wind_speed"] > 2.0]
            ah = action_health_diagnostics(all_shots)
            summ["wind_mean_frac_max"] = round(float(np.mean(w_fracs)), 4)
            summ["wind_iqm_frac_max"] = round(interquartile_mean(w_fracs), 4)
            summ["wind_clear_rate"] = round(float(np.mean([r["cleared"] for r in w_held])), 3)
            summ["wind_opt_gap"] = round(optimality_gap(w_fracs, target=0.85), 4)
            summ["draw_mean"] = ah["draw_mean"]
            summ["draw_sat_rate"] = ah["draw_saturation_rate"]
            summ["draw_dyn_range"] = ah["draw_dynamic_range"]
            if hw_draws and tw_draws:
                summ["draw_hw_minus_tw"] = round(float(np.mean(hw_draws) - np.mean(tw_draws)), 4)
            calm_iqm = summ.get("heldout_iqm_frac_max", summ["wind_iqm_frac_max"])
            summ["composite_iqm"] = round(0.70 * summ["wind_iqm_frac_max"] + 0.30 * calm_iqm, 4)

        out["summary"] = summ
        return out


def export_actor(model, path: Path, args) -> None:
    """Save the deterministic actor (mean action) as numpy arrays."""
    pol = model.policy
    layers = [m for m in pol.mlp_extractor.policy_net if hasattr(m, "weight")]
    arrays = {}
    for k, m in enumerate(layers):
        arrays[f"W{k}"] = m.weight.detach().cpu().numpy()
        arrays[f"b{k}"] = m.bias.detach().cpu().numpy()
    arrays["W_out"] = pol.action_net.weight.detach().cpu().numpy()
    arrays["b_out"] = pol.action_net.bias.detach().cpu().numpy()
    wind_obs = bool(getattr(args, "wind_dr", False) or getattr(args, "wind_obs", False))
    squash_mean = bool(getattr(pol, "squash_mean", False))
    launcher_obj = make_launcher(args.launcher, min_draw_frac=effective_min_draw(args))
    np.savez_compressed(
        path,
        activation=np.array("tanh"),
        launcher=np.array(args.launcher),
        min_draw_frac=np.array(float(launcher_obj.min_draw_frac)),
        n_hidden=np.array(len(layers)),
        wind_obs=np.array(wind_obs),
        squash_mean=np.array(squash_mean),
        **arrays,
    )
    if hasattr(pol, "log_std"):
        std = pol.log_std.detach().exp().cpu().numpy().tolist()
        (path.parent / "policy_std.json").write_text(json.dumps({"action_std": std}, indent=2) + "\n")


# --------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=time.strftime("aim_%m%d_%H%M%S"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--ckpt-dir", default=os.environ.get("AB_CKPT_DIR", str(ROOT / "checkpoints")))
    ap.add_argument("--launcher", default="arm", choices=["arm", "reel"])
    ap.add_argument("--min-draw", type=float, default=None,
                    help="override minimum draw fraction (auto 0.70 with --wind-dr --launcher arm)")
    ap.add_argument("--levels", default=",".join(STARTER_LEVELS), help="comma-separated starter levels")
    ap.add_argument("--level-mix", type=float, default=0.0, help="fraction of episodes on random layouts")
    ap.add_argument("--birds", type=int, default=3)
    ap.add_argument("--noise-angle", type=float, default=0.3, help="launch noise, deg (std)")
    ap.add_argument("--noise-draw", type=float, default=0.01, help="launch noise, draw fraction (std)")
    ap.add_argument("--reward-mode", default="auto", choices=["auto", "score", "normalized", "wind_shaped"])
    ap.add_argument("--shaping", type=float, default=0.1, help="legacy near-miss penalty weight")
    ap.add_argument("--shaping-frac", type=float, default=0.3, help="anneal legacy shaping over this fraction")

    # Wind Domain Randomization & OpenAI ADR options
    ap.add_argument("--wind-dr", action="store_true", help="enable 360-deg Wind Domain Randomization")
    ap.add_argument("--wind-obs", action="store_true", help="use 485-D wind+history observations even in calm air")
    ap.add_argument("--wind-adr", action=argparse.BooleanOptionalAction, default=True,
                    help="enable OpenAI Automatic Domain Randomization over wind scale (default: True)")
    ap.add_argument("--adr-init", type=float, default=0.25, help="initial ADR wind scale in [0, 1]")
    ap.add_argument("--adr-expand", type=float, default=0.68, help="frontier frac_max threshold to expand wind")
    ap.add_argument("--adr-contract", type=float, default=0.42, help="frontier frac_max threshold to contract wind")
    ap.add_argument("--adr-boundary-prob", type=float, default=0.25, help="fraction of episodes probing ADR frontier")
    ap.add_argument("--max-tailwind", type=float, default=8.5, help="max tailwind (+x, 0 deg) in m/s")
    ap.add_argument("--max-headwind", type=float, default=5.5, help="max headwind (-x, 180 deg) in m/s")
    ap.add_argument("--max-vertical", type=float, default=2.5, help="max vertical updraft/downdraft (+/-90 deg) m/s")
    ap.add_argument("--max-shear", type=float, default=0.45, help="max altitude wind shear factor per 12 m")
    ap.add_argument("--inter-shot-speed-std", type=float, default=0.50, help="inter-bird wind speed shift std (m/s)")
    ap.add_argument("--inter-shot-angle-std", type=float, default=8.0, help="inter-bird wind angle shift std (deg)")
    ap.add_argument("--turbulence-std", type=float, default=0.15, help="unobserved per-shot micro-gust std (m/s)")
    ap.add_argument("--calm-prob", type=float, default=0.10, help="fraction of calm-air anchor episodes")

    # PPO & Bounded-Action Policy Architecture options
    ap.add_argument("--bounded-policy", action=argparse.BooleanOptionalAction, default=None,
                    help="use tanh-bounded actor mean + logit margin reg (default: True with --wind-dr)")
    ap.add_argument("--bound-reg", type=float, default=0.02, help="pre-tanh logit margin regularization weight")
    ap.add_argument("--lr-schedule", default="auto", choices=["auto", "constant", "linear", "cosine"])
    ap.add_argument("--target-kl", type=float, default=None,
                    help="KL early-stopping threshold (auto 0.025 with --wind-dr)")
    ap.add_argument("--resume", default=None, help="optional SB3 checkpoint (.zip) to fine-tune from")
    ap.add_argument("--critic-warmup-steps", type=int, default=0,
                    help="freeze actor for first N steps when fine-tuning")

    ap.add_argument("--total-steps", type=int, default=1_000_000, help="environment steps (= shots)")
    ap.add_argument("--n-envs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--n-steps", type=int, default=64, help="steps per env per PPO update")
    ap.add_argument("--batch-size", type=int, default=448)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--log-std-init", type=float, default=-0.5)
    ap.add_argument("--net", default="256,256")
    ap.add_argument("--eval-every", type=int, default=50_000, help="env steps between evaluations")
    ap.add_argument("--eval-levels", type=int, default=50, help="held-out random layouts")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=2)
    return ap.parse_args()


def main():
    args = parse_args()
    import importlib.util
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from angrybirds.sb3_policy import BoundedMeanMlpPolicy, BoundedPPO

    torch.set_num_threads(args.torch_threads)
    use_bounded = args.wind_dr if args.bounded_policy is None else bool(args.bounded_policy)
    lr_mode = ("linear" if args.wind_dr else "constant") if args.lr_schedule == "auto" else args.lr_schedule
    target_kl = (0.025 if args.wind_dr else None) if args.target_kl is None else (
        None if args.target_kl <= 0 else args.target_kl)
    effective_batch = align_batch_size(args.n_envs, args.n_steps, args.batch_size)
    if effective_batch != args.batch_size:
        print(f"aligned batch_size {args.batch_size} -> {effective_batch} to divide "
              f"n_envs*n_steps ({args.n_envs * args.n_steps}) evenly", flush=True)
    args.batch_size = effective_batch

    run_dir = Path(args.runs_dir) / args.run_name
    ckpt_dir = Path(args.ckpt_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "unknown"
    host = os.uname().nodename if hasattr(os, "uname") else platform.node()
    cfg = {
        **vars(args),
        "effective_bounded_policy": use_bounded,
        "effective_lr_schedule": lr_mode,
        "effective_target_kl": target_kl,
        "git_commit": commit,
        "host": host,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    import yaml
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("run", args.run_name, "->", run_dir, flush=True)

    fns = [make_env(i, args) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)
    net = [int(x) for x in args.net.split(",")]
    lr_sched = make_lr_schedule(args.lr, lr_mode)
    tb_log = str(ckpt_dir / "tb") if importlib.util.find_spec("tensorboard") is not None else None

    if args.resume:
        cls = BoundedPPO if use_bounded else PPO
        model = cls.load(args.resume, env=venv, device="cpu",
                         learning_rate=lr_sched, target_kl=target_kl,
                         tensorboard_log=tb_log)
        if isinstance(model, BoundedPPO):
            # SB3 model.learn() defaults to reset_num_timesteps=True (num_timesteps -> 0),
            # so critic_warmup_steps must be relative to 0, not the loaded checkpoint count.
            model.critic_warmup_steps = int(args.critic_warmup_steps)
        print(f"resumed from {args.resume} (critic warmup {args.critic_warmup_steps} steps)", flush=True)
    elif use_bounded:
        model = BoundedPPO(
            BoundedMeanMlpPolicy, venv,
            n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, learning_rate=lr_sched, gamma=args.gamma,
            gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
            target_kl=target_kl, seed=args.seed,
            bound_reg_coef=args.bound_reg,
            critic_warmup_steps=args.critic_warmup_steps,
            policy_kwargs=dict(net_arch=dict(pi=net, vf=net), log_std_init=args.log_std_init),
            tensorboard_log=tb_log, device="cpu", verbose=0,
        )
    else:
        model = PPO(
            "MlpPolicy", venv,
            n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, learning_rate=lr_sched, gamma=args.gamma,
            gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
            target_kl=target_kl, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=net, vf=net), log_std_init=args.log_std_init),
            tensorboard_log=tb_log, device="cpu", verbose=0,
        )

    adr = WindADR(
        init_scale=args.adr_init,
        expand_threshold=args.adr_expand,
        contract_threshold=args.adr_contract,
        boundary_prob=args.adr_boundary_prob,
    ) if (args.wind_dr and args.wind_adr) else None

    suite = EvalSuite(args)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    base = suite.run(lambda obs: rng.uniform(-1, 1, 2))["summary"]
    print("random-policy baseline:", base, f"({time.time() - t0:.0f}s)", flush=True)
    (run_dir / "baseline_random.json").write_text(json.dumps(base, indent=2) + "\n")

    metrics_path = run_dir / "metrics.csv"
    reward_comps = {"r_task": [], "r_progress": [], "r_prox": []}
    state = {"next_eval": 0, "header": None, "t0": time.time(), "best": -1e18}

    def policy_fn(obs):
        a, _ = model.predict(obs, deterministic=True)
        return a

    def evaluate(step: int, final: bool = False):
        ev = suite.run(policy_fn)
        s = ev["summary"]
        ep = list(model.ep_info_buffer)
        row = {
            "step": step,
            "wall_s": round(time.time() - state["t0"], 1),
            "shots_per_s": round(step / max(time.time() - state["t0"], 1e-9), 1),
            "train_ep_reward": round(float(np.mean([e["r"] for e in ep])), 4) if ep else None,
            "shaping": round(float(venv.get_attr("shaping")[0]), 4),
            "wind_adr_scale": round(adr.scale, 4) if adr is not None else (1.0 if args.wind_dr else 0.0),
            "wind_frontier_frac": adr.frontier_mean if adr is not None else None,
            "mean_r_task": round(float(np.mean(reward_comps["r_task"][-500:])), 4) if reward_comps["r_task"] else None,
            "mean_r_progress": round(float(np.mean(reward_comps["r_progress"][-500:])), 4) if reward_comps["r_progress"] else None,
            "mean_r_prox": round(float(np.mean(reward_comps["r_prox"][-500:])), 4) if reward_comps["r_prox"] else None,
            **s,
        }
        if state["header"] is None:
            state["header"] = list(row)
            with open(metrics_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=state["header"]).writeheader()
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=state["header"], extrasaction="ignore").writerow(row)
        print(json.dumps(row), flush=True)

        # Checkpoint selection: Composite IQM when Wind DR is active, else held-out frac_max / starter mean
        if "composite_iqm" in s:
            key = s["composite_iqm"]
        elif "heldout_mean_frac_max" in s:
            key = s["heldout_mean_frac_max"]
        else:
            key = float(np.mean([v for k, v in s.items() if k.startswith("score_")]))

        if key > state["best"]:
            state["best"] = key
            model.save(ckpt_dir / "best_model")
            export_actor(model, run_dir / "policy_best.npz", args)
        if final:
            ev["config"] = {
                k: cfg[k] for k in ("run_name", "launcher", "birds", "level_mix",
                                    "total_steps", "wind_dr", "wind_adr")
            }
            if adr is not None:
                ev["adr_final"] = {
                    "scale": adr.scale,
                    "frontier_mean": adr.frontier_mean,
                    "n_expansions": adr.n_expansions,
                    "n_contractions": adr.n_contractions,
                }
            ev["random_baseline"] = base
            (run_dir / "eval.json").write_text(json.dumps(ev, indent=2) + "\n")

    use_legacy_shaping = (args.reward_mode == "score"
                          or (args.reward_mode == "auto" and not args.wind_dr)) and args.shaping > 0

    class Hooks(BaseCallback):
        def _on_step(self) -> bool:
            n = self.num_timesteps
            if use_legacy_shaping:
                frac = min(n / max(args.shaping_frac * args.total_steps, 1), 1.0)
                self.training_env.env_method("set_shaping", args.shaping * (1.0 - frac))

            # Collect Eureka reward telemetry & update OpenAI ADR curriculum
            infos = self.locals.get("infos", ())
            dones = self.locals.get("dones", ())
            prev_scale = adr.scale if adr is not None else None
            for info, done in zip(infos, dones):
                if "r_task" in info:
                    for k in ("r_task", "r_progress", "r_prox"):
                        reward_comps[k].append(info.get(k, 0.0))
                if adr is not None and done and "frac_max" in info:
                    adr.record(info["frac_max"], is_boundary=bool(info.get("is_boundary_wind", False)))
            if len(reward_comps["r_task"]) > 2000:
                for k in reward_comps:
                    reward_comps[k] = reward_comps[k][-1000:]
            if adr is not None and adr.scale != prev_scale:
                self.training_env.env_method("set_wind_scale", adr.scale, adr.boundary_prob)

            if n >= state["next_eval"]:
                state["next_eval"] = n + args.eval_every
                evaluate(n)
            return True

    model.learn(total_timesteps=args.total_steps, callback=Hooks(), tb_log_name="ppo")
    evaluate(model.num_timesteps, final=True)
    model.save(ckpt_dir / "final_model")
    export_actor(model, run_dir / "policy.npz", args)
    venv.close()
    print(f"done in {(time.time() - state['t0']) / 60:.1f} min -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
