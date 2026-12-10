"""Tests for Part 3 Wind Domain Randomization, Ballistic Solvability, ADR,
Bounded-Mean PPO export, and `rliable` / Anthropic evaluation metrics."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from angrybirds.config import SimConfig  # noqa: E402
from angrybirds.env import AngryBirdsEnv, obs_size, observe  # noqa: E402
from angrybirds.eval_metrics import (action_health_diagnostics, interquartile_mean,
                                     optimality_gap, pass_k_metrics,
                                     stratified_bootstrap_ci)  # noqa: E402
from angrybirds.generator import random_level  # noqa: E402
from angrybirds.launchers import ArmLauncher, make_launcher  # noqa: E402
from angrybirds.levels import STARTER_LEVELS, Level  # noqa: E402
from angrybirds.policy import NumpyPolicy  # noqa: E402
from angrybirds.wind import (CANONICAL_WIND_REGIMES, WindADR, WindDomain,
                             WindField, is_wind_solvable)  # noqa: E402
from angrybirds.world import GameWorld  # noqa: E402


# ------------------------------------------------ 1. physics & regression
def test_calm_wind_exact_regression():
    calm = WindField.calm()
    assert calm.is_calm
    assert calm.accel(18.0, 9.0, 8.0) == (0.0, 0.0)
    assert np.all(calm.obs_features() == 0.0)

    # Zero-speed wind with arbitrary angle & shear must map all 6 features to 0
    zero_135 = WindField(speed=0.0, angle_deg=135.0, shear=0.4)
    assert np.allclose(zero_135.obs_features(), 0.0, atol=1e-7)

    arm = ArmLauncher()
    L = arm.launch(24.0, 0.95)
    lvl = STARTER_LEVELS["L3_reel_tower"]()
    poses = GameWorld.settled_poses(lvl)
    r_base = GameWorld(lvl, poses=poses).shoot(L.position, L.velocity)
    r_calm = GameWorld(lvl, poses=poses, wind=calm).shoot(L.position, L.velocity)
    assert r_base.score == r_calm.score
    assert r_base.trajectory == r_calm.trajectory


def _landing_x_and_apex(angle_deg: float, speed: float, wind: WindField) -> tuple[float, float]:
    gw = GameWorld(Level("empty"), SimConfig(drag=False), wind=wind)
    th = math.radians(angle_deg)
    res = gw.shoot((0.0, 4.5), (speed * math.cos(th), speed * math.sin(th)))
    assert res.first_impact is not None
    apex = max(y for _, y in res.trajectory)
    gw.close()
    return res.first_impact[0], apex


def test_wind_direction_and_altitude_shear():
    x_calm, y_calm = _landing_x_and_apex(40.0, 20.0, WindField.calm())
    x_tail, _ = _landing_x_and_apex(40.0, 20.0, WindField(speed=7.0, angle_deg=0.0))
    x_head, _ = _landing_x_and_apex(40.0, 20.0, WindField(speed=5.0, angle_deg=180.0))
    _, y_up = _landing_x_and_apex(40.0, 20.0, WindField(speed=2.4, angle_deg=90.0))
    _, y_down = _landing_x_and_apex(40.0, 20.0, WindField(speed=2.4, angle_deg=-90.0))

    assert x_tail > x_calm + 1.5
    assert x_head < x_calm - 1.5
    assert y_up > y_calm + 0.12
    assert y_down < y_calm - 0.12

    # High lob experiences much larger sheared wind drift than a low flat drive
    sheared_hw = WindField(speed=5.0, angle_deg=180.0, shear=0.40)
    flat_calm, _ = _landing_x_and_apex(22.0, 20.0, WindField.calm())
    flat_hw, _ = _landing_x_and_apex(22.0, 20.0, sheared_hw)
    lob_calm, _ = _landing_x_and_apex(62.0, 20.0, WindField.calm())
    lob_hw, _ = _landing_x_and_apex(62.0, 20.0, sheared_hw)
    assert (lob_calm - lob_hw) > 1.8 * (flat_calm - flat_hw)


@pytest.mark.parametrize("name", list(STARTER_LEVELS))
def test_settled_structures_immune_to_wind_before_impact(name):
    gw = GameWorld(STARTER_LEVELS[name](), wind=CANONICAL_WIND_REGIMES["headwind_strong"])
    rep = gw.stability_report(3.0)
    gw.close()
    assert rep["broken"] == 0 and rep["score"] == 0
    assert rep["max_move"] < 0.02


# ------------------------------------------------ 2. solvability guarantee
def test_polar_wind_domain_certified_solvable_across_levels():
    dom = WindDomain()
    arm = ArmLauncher()
    rng = np.random.default_rng(2026)

    levels = [STARTER_LEVELS[k]() for k in STARTER_LEVELS]
    for _ in range(10):
        levels.append(random_level(rng))

    for lvl in levels:
        for reg_wf in CANONICAL_WIND_REGIMES.values():
            cert = dom.certify_solvable(reg_wf, lvl, arm)
            assert is_wind_solvable(lvl, arm, cert, draw_cap=dom.solvable_draw_cap,
                                    margin_x=dom.solvable_margin_x)
        for boundary in (False, True):
            sampled = dom.sample(rng, level=lvl, launcher=arm, scale=1.0, boundary=boundary)
            assert is_wind_solvable(lvl, arm, sampled, draw_cap=dom.solvable_draw_cap,
                                    margin_x=dom.solvable_margin_x)


def test_real_box2d_solvability_on_l1_and_l4_under_extreme_winds():
    """Verify in actual Box2D physics (not just point-mass check) that:
    1. L4_fortress (hardest level, behind a 4 m hill at x=36-39.2 m) still has
       pig-killing shots under certified strong headwind.
    2. L1_open_pig under strong tailwind can be solved with partial draw (<0.88)."""
    dom = WindDomain()
    arm = ArmLauncher()

    # 1. L4 fortress under strong headwind
    l4 = STARTER_LEVELS["L4_fortress"]()
    poses4 = GameWorld.settled_poses(l4)
    hw = dom.certify_solvable(CANONICAL_WIND_REGIMES["headwind_strong"], l4, arm)
    best_l4 = 0
    for ang in np.linspace(22.0, 62.0, 41):
        for dr in (0.92, 0.96, 1.00):
            gw = GameWorld(l4, poses=poses4, wind=hw)
            L = arm.launch(float(ang), dr)
            r = gw.shoot(L.position, L.velocity)
            gw.close()
            if r.score > best_l4:
                best_l4 = r.score
    assert best_l4 >= 5000, f"L4 should remain solvable in certified headwind, got {best_l4}"

    # 2. L1 open pig under strong tailwind solved with partial draw (< 0.88)
    l1 = STARTER_LEVELS["L1_open_pig"]()
    poses1 = GameWorld.settled_poses(l1)
    tw = dom.certify_solvable(CANONICAL_WIND_REGIMES["tailwind_strong"], l1, arm)
    partial_draw_hit = False
    for dr in np.linspace(0.55, 0.86, 16):
        gw = GameWorld(l1, poses=poses1, wind=tw)
        L = arm.launch(22.0, float(dr))
        r = gw.shoot(L.position, L.velocity)
        gw.close()
        if r.pigs_killed == 1:
            partial_draw_hit = True
            break
    assert partial_draw_hit, "Tailwind L1 should be solvable with partial draw < 0.88"


# ------------------------------------ 3. observations, env API, compat
def test_wind_env_observations_closed_loop_and_gym_check():
    from gymnasium.utils.env_checker import check_env

    dom = WindDomain(calm_prob=0.0)
    env = AngryBirdsEnv(
        levels=["L3_reel_tower"],
        slingshot=make_launcher("arm"),
        reward_mode="wind_shaped",
        wind_domain=dom,
        wind_scale=0.8,
        boundary_prob=0.5,
    )
    check_env(env, skip_render_check=True)

    obs1, info0 = env.reset(seed=42)
    assert obs1.shape == (obs_size(wind_obs=True),) == (485,)
    assert info0["wind_speed"] > 0.0
    # Before shot 1, has_prev_shot flag at index 479 is 0
    assert obs1[479] == 0.0

    # Fire a deliberate low miss so level does not terminate on bird 1
    obs2, rew, term, trunc, info1 = env.step(np.array([-0.8, -0.8], dtype=np.float32))
    assert not trunc
    assert "r_task" in info1 and "r_progress" in info1 and "r_prox" in info1
    if not term:
        # Bird 2 receives closed-loop previous-shot telemetry!
        assert obs2[479] == 1.0
        assert abs(obs2[480] - (-0.8)) < 1e-6


def test_legacy_checkpoint_loads_cleanly_in_calm_and_wind():
    ckpt = ROOT / "runs" / "f_lr1e4ent_s1" / "policy_best.npz"
    if not ckpt.exists():
        pytest.skip("committed f_lr1e4ent_s1 checkpoint not present")
    pol = NumpyPolicy(ckpt)
    assert not pol.wind_obs and pol.obs_dim == 473
    gw = GameWorld(STARTER_LEVELS["L3_reel_tower"](), wind=CANONICAL_WIND_REGIMES["tailwind_moderate"])
    ang, dr = pol.shot(gw)
    gw.close()
    assert -10.0 <= ang <= 80.0 and 0.45 <= dr <= 1.0


# ------------------------------------ 4. ADR & statistical eval metrics
def test_wind_adr_and_rliable_metrics():
    adr = WindADR(init_scale=0.30, step_up=0.10, step_down=0.05,
                  expand_threshold=0.68, contract_threshold=0.42,
                  window_size=8, min_episodes_per_update=4)
    for _ in range(4):
        adr.record(0.80, is_boundary=True)
    assert abs(adr.scale - 0.40) < 1e-6 and adr.n_expansions == 1

    for _ in range(8):
        adr.record(0.20, is_boundary=True)
    assert abs(adr.scale - 0.35) < 1e-6 and adr.n_contractions == 1

    scores = np.array([[0.10, 0.75, 0.80, 0.95], [0.20, 0.78, 0.84, 0.90]])
    iqm = interquartile_mean(scores)
    assert 0.70 < iqm < 0.85
    ci = stratified_bootstrap_ci(scores, interquartile_mean, n_boot=300, seed=7)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    scores_3d = np.stack([scores, scores * 0.95], axis=-1)  # (2 seeds, 4 levels, 2 trials)
    ci3 = stratified_bootstrap_ci(scores_3d, interquartile_mean, n_boot=200, seed=7)
    assert ci3["ci_low"] <= ci3["estimate"] <= ci3["ci_high"]
    assert optimality_gap([0.85, 0.95], target=0.85) == 0.0

    trials = np.array([[True, True, True], [True, False, True], [False, False, False]])
    pk = pass_k_metrics(trials)
    assert pk["pass_at_k"] >= pk["mean_trial_clear"] >= pk["pass_hat_k"]
    assert abs(pk["pass_at_k"] - 2 / 3) < 1e-4 and abs(pk["pass_hat_k"] - 1 / 3) < 1e-4

    ah = action_health_diagnostics([{"angle": 25.0, "draw": 0.70}, {"angle": 45.0, "draw": 0.99}])
    assert ah["draw_saturation_rate"] == 0.5 and ah["draw_dynamic_range"] > 0.2


# ------------------------------------ 5. BoundedPPO smoke & export parity
def test_bounded_ppo_wind_smoke_and_export(tmp_path):
    pytest.importorskip("stable_baselines3")
    import torch
    from angrybirds.sb3_policy import BoundedMeanMlpPolicy, BoundedPPO
    sys.path.insert(0, str(ROOT / "train"))
    from aim_ppo import export_actor

    env = AngryBirdsEnv(
        levels=["L1_open_pig", "L2_wood_shelter"],
        slingshot=make_launcher("arm", min_draw_frac=0.70),
        reward_mode="wind_shaped",
        wind_domain=WindDomain(),
    )
    model = BoundedPPO(
        BoundedMeanMlpPolicy, env,
        n_steps=16, batch_size=16, n_epochs=2, learning_rate=1e-4,
        bound_reg_coef=0.02, device="cpu", seed=3,
        policy_kwargs=dict(net_arch=dict(pi=[32, 32], vf=[32, 32])),
    )
    model.learn(total_timesteps=32)

    class Args:
        launcher = "arm"
        wind_dr = True
        wind_obs = True
        min_draw = 0.70

    out_npz = tmp_path / "policy_wind.npz"
    export_actor(model, out_npz, Args())
    pol = NumpyPolicy(out_npz)
    assert pol.wind_obs and pol.squash_mean and pol.obs_dim == 485
    assert abs(pol.launcher.min_draw_frac - 0.70) < 1e-6

    obs, _ = env.reset(seed=9)
    a_sb3, _ = model.predict(obs, deterministic=True)
    a_np = pol.act(obs)
    assert np.allclose(a_np, a_sb3, atol=1e-5)
    assert np.all(np.abs(a_np) < 1.0)

    # Regression test for Neon Manager Gate Finding #1: resumed model with
    # critic_warmup_steps freezes actor ONLY during warmup, then updates actor.
    ckpt_zip = tmp_path / "base_ckpt.zip"
    model.save(ckpt_zip)
    resumed = BoundedPPO.load(ckpt_zip, env=env, device="cpu")
    resumed.critic_warmup_steps = 16
    w_before = resumed.policy.action_net.weight.detach().clone()
    resumed.learn(total_timesteps=16)   # step 16 <= 16: warmup freezes actor
    assert torch.allclose(resumed.policy.action_net.weight, w_before)
    resumed.learn(total_timesteps=32)   # step 32 > 16: actor unfreezes and updates
    assert not torch.allclose(resumed.policy.action_net.weight, w_before)
