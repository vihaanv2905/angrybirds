"""Gymnasium environment: Stage A aiming environment with optional Wind Domain
Randomization, closed-loop inter-shot telemetry, and stationary hierarchical
progress reward shaping.

One step = one bird. Action = (aim, power) in [-1, 1]^2, mapped by the
launcher (`Slingshot` or `ArmLauncher`) to (angle_deg, draw_frac). The episode
is one level with `birds` birds; it ends when every pig is dead (unused birds
then score 10,000 each) or the birds run out.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import TRIANGLE_BLOCKS, UNUSED_BIRD_POINTS, SimConfig
from .levels import STARTER_LEVELS, Level
from .slingshot import Launch, Slingshot
from .wind import WIND_OBS_DIM, WindDomain, WindField
from .world import GameWorld

MATS = ("ice", "wood", "stone")
PIG_FEATS = 4        # x, y, radius, alive
BLOCK_FEATS = 11     # x, y, w, h, cos, sin, ice, wood, stone, hp_frac, present
PREV_SHOT_FEATS = 6  # has_prev, prev_aim, prev_power, impact_x_norm, miss_dx_norm, damage_delta
X_SCALE, Y_SCALE = 50.0, 10.0


def _dims(ent):
    if ent.shape[0] == "box":
        return ent.shape[1], ent.shape[2]
    if ent.shape[0] == "circle":
        return 2 * ent.shape[1], 2 * ent.shape[1]
    return TRIANGLE_BLOCKS.get(ent.type, (1.0, 1.0))


def obs_size(max_pigs: int = 8, max_blocks: int = 40, wind_obs: bool = False) -> int:
    base = 1 + max_pigs * PIG_FEATS + max_blocks * BLOCK_FEATS
    return base + (WIND_OBS_DIM + PREV_SHOT_FEATS if wind_obs else 0)


def observe(gw: GameWorld, max_pigs: int = 8, max_blocks: int = 40, *,
            wind_obs: bool = False, wind: WindField | None = None,
            prev_shot: dict | None = None) -> np.ndarray:
    """Policy observation of a live game. Also used outside the env (e.g. the
    MuJoCo live viewer) so a trained policy sees exactly what it trained on.
    When `wind_obs=False` (default), outputs the exact 473-D legacy vector."""
    obs = np.zeros(obs_size(max_pigs, max_blocks, wind_obs=wind_obs), dtype=np.float32)
    obs[0] = gw.birds_left / 3.0
    pigs = sorted((e for e in gw.entities if e.kind == "pig"), key=lambda e: e.eid)
    o = 1
    for i, e in enumerate(pigs[:max_pigs]):
        if e.alive:
            p = e.body.position
            obs[o + i * PIG_FEATS: o + (i + 1) * PIG_FEATS] = (
                p.x / X_SCALE, p.y / Y_SCALE, e.shape[1], 1.0)
    o += max_pigs * PIG_FEATS
    blocks = [e for e in gw.entities if e.kind == "block" and e.alive]
    blocks.sort(key=lambda e: (e.body.position.x, e.body.position.y))
    for i, e in enumerate(blocks[:max_blocks]):
        p, a = e.body.position, e.body.angle
        w, h = _dims(e)
        m = [1.0 if e.material == k else 0.0 for k in MATS]
        obs[o + i * BLOCK_FEATS: o + (i + 1) * BLOCK_FEATS] = (
            p.x / X_SCALE, p.y / Y_SCALE, w / 3.0, h / 3.0, np.cos(a), np.sin(a),
            *m, max(e.hp, 0.0) / e.max_hp, 1.0)
    if wind_obs:
        o += max_blocks * BLOCK_FEATS
        wf = wind if wind is not None else (gw.wind if gw.wind is not None else WindField.calm())
        obs[o: o + WIND_OBS_DIM] = wf.obs_features()
        o += WIND_OBS_DIM
        if prev_shot is not None:
            act = prev_shot.get("action", (0.0, 0.0))
            obs[o: o + PREV_SHOT_FEATS] = (
                1.0,
                float(np.clip(act[0], -1.0, 1.0)),
                float(np.clip(act[1], -1.0, 1.0)),
                float(np.clip(prev_shot.get("impact_x", 0.0) / X_SCALE, -0.5, 2.5)),
                float(np.clip(prev_shot.get("miss_dx", 0.0) / 15.0, -1.0, 1.0)),
                float(np.clip(prev_shot.get("damage_delta", 0.0), 0.0, 1.0)),
            )
    return obs


class AngryBirdsEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, levels=None, generator=None, birds: int | None = None,
                 sim: SimConfig | None = None, slingshot: Slingshot | None = None,
                 launch_noise: tuple[float, float] = (0.0, 0.0),
                 reward_mode: str = "score", shaping: float = 0.0,
                 progress_weight: float = 0.0, prox_weight: float = 0.0,
                 wind: WindField | None = None, wind_domain: WindDomain | None = None,
                 wind_obs: bool | None = None, wind_scale: float = 1.0,
                 boundary_prob: float = 0.0,
                 max_pigs: int = 8, max_blocks: int = 40, render_mode: str | None = None):
        """
        levels          list of Level / starter-level names (default: all 4 starters)
        generator       callable(np.random.Generator) -> Level; overrides `levels`
        birds           birds per level (default: the level's own count)
        slingshot       launcher: `Slingshot()` or `launchers.ArmLauncher()`
        launch_noise    (angle std in deg, draw-fraction std)
        reward_mode     "score": points / 10,000
                        "normalized": points / level max
                        "wind_shaped": 3.0 * (points / level max) + stationary
                                       damage-progress + bounded proximity funnel
        shaping         legacy near-miss penalty weight (kept for backward compat)
        progress_weight weight on continuous HP damage progress Delta Phi in [0, 1]
                        (default 0.15 when reward_mode == "wind_shaped")
        prox_weight     weight on zero-damage proximity bonus (default 0.03 when
                        reward_mode == "wind_shaped"; strictly dominated by HP
                        progress and pig kills so Goodhart hacking is impossible)
        wind            optional fixed WindField for every episode
        wind_domain     optional WindDomain randomizer (certified solvable per level)
        wind_obs        include 12-D wind + prev-shot telemetry in obs (auto True
                        when wind or wind_domain is provided)
        wind_scale      ADR curriculum scale in [0, 1] (updated via set_wind_scale)
        boundary_prob   probability of sampling ADR outer-boundary frontier winds
        """
        super().__init__()
        if levels is None and generator is None:
            levels = list(STARTER_LEVELS)
        self.levels = [STARTER_LEVELS[l]() if isinstance(l, str) else l for l in (levels or [])]
        self.generator = generator
        self.birds = birds
        self.sim = sim or SimConfig()
        self.sling = slingshot or Slingshot()
        self.launch_noise = launch_noise
        self.reward_mode = reward_mode
        self.shaping = shaping
        if reward_mode == "wind_shaped":
            self.progress_weight = 0.15 if progress_weight == 0.0 else float(progress_weight)
            self.prox_weight = 0.03 if prox_weight == 0.0 else float(prox_weight)
        else:
            self.progress_weight = float(progress_weight)
            self.prox_weight = float(prox_weight)
        self.fixed_wind = wind
        self.wind_domain = wind_domain
        self.wind_obs = (wind is not None or wind_domain is not None) if wind_obs is None else bool(wind_obs)
        self.wind_scale = float(wind_scale)
        self.boundary_prob = float(boundary_prob)
        self.max_pigs, self.max_blocks = max_pigs, max_blocks
        self.render_mode = render_mode
        self._pose_cache: dict[int, list] = {}

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        n = obs_size(max_pigs, max_blocks, wind_obs=self.wind_obs)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self.gw: GameWorld | None = None
        self.level: Level | None = None
        self.current_wind: WindField = wind or WindField.calm()
        self._is_boundary: bool = False
        self._prev_shot: dict | None = None
        self._last_action: tuple[float, float] = (0.0, 0.0)

    def set_shaping(self, value: float) -> None:
        """Called by trainers to anneal the legacy near-miss penalty."""
        self.shaping = float(value)

    def set_wind_scale(self, scale: float, boundary_prob: float | None = None) -> None:
        """Called by ADR callbacks across SubprocVecEnv workers."""
        self.wind_scale = float(scale)
        if boundary_prob is not None:
            self.boundary_prob = float(boundary_prob)

    def _deterministic_mode(self) -> bool:
        return self.launch_noise[0] == 0.0 and self.launch_noise[1] == 0.0

    # ---------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "level" in options:
            lvl = options["level"]
            self.level = STARTER_LEVELS[lvl]() if isinstance(lvl, str) else lvl
        elif self.generator is not None:
            self.level = self.generator(self.np_random)
        else:
            self.level = self.levels[self.np_random.integers(len(self.levels))]
        if self.birds is not None:
            self.level.birds = self.birds
        key = id(self.level)
        if key not in self._pose_cache:
            if self.generator is not None and "level" not in options:
                self._pose_cache.clear()        # generated levels are one-offs
            self._pose_cache[key] = GameWorld.settled_poses(self.level, self.sim)

        self._is_boundary = False
        micro = (0.0, 0.0)
        if "wind" in options and options["wind"] is not None:
            self.current_wind = options["wind"]
            if self.wind_domain is not None:
                self.current_wind = self.wind_domain.certify_solvable(
                    self.current_wind, self.level, self.sling,
                    still_air_drag=self.sim.drag, drag_k=self.sim.drag_k)
        elif self.wind_domain is not None:
            self._is_boundary = bool(
                self.boundary_prob > 0.0 and self.np_random.random() < self.boundary_prob)
            self.current_wind = self.wind_domain.sample(
                self.np_random, level=self.level, launcher=self.sling,
                scale=self.wind_scale, boundary=self._is_boundary,
                still_air_drag=self.sim.drag, drag_k=self.sim.drag_k)
            micro = self.wind_domain.sample_micro_gust(
                self.np_random, scale=self.wind_scale, deterministic=self._deterministic_mode())
        elif self.fixed_wind is not None:
            self.current_wind = self.fixed_wind
        else:
            self.current_wind = WindField.calm()

        if self.gw is not None:
            self.gw.close()
        self.gw = GameWorld(self.level, self.sim, poses=self._pose_cache[key],
                            wind=self.current_wind, micro_gust=micro)
        self.total_score = 0
        self._prev_shot = None
        self._last_action = (0.0, 0.0)
        return self._obs(), {
            "level": self.level.name,
            "max_score": self.level.max_score(),
            "wind_speed": self.current_wind.speed,
            "wind_angle_deg": self.current_wind.angle_deg,
            "wind_shear": self.current_wind.shear,
            "is_boundary_wind": self._is_boundary,
        }

    # ----------------------------------------------------------------- step
    def step(self, action):
        self._last_action = (float(action[0]), float(action[1]))
        angle, draw = self.sling.action_to_shot(action)
        if self.launch_noise[0] or self.launch_noise[1]:
            angle += self.np_random.normal(0.0, self.launch_noise[0])
            draw = float(np.clip(draw + self.np_random.normal(0.0, self.launch_noise[1]), 0.0, 1.0))
        return self.step_launch(self.sling.launch(angle, draw), action_cmd=self._last_action)

    def step_launch(self, launch: Launch, action_cmd: tuple[float, float] | None = None):
        """Fire a bird with an explicit release state (Part 2: from the arm)."""
        gw = self.gw
        pig_xs_before = [e.body.position.x for e in gw.alive("pig")]
        phi_before = gw.damage_progress()
        shot_wind = self.current_wind

        res = gw.shoot(launch.position, launch.velocity)
        phi_after = gw.damage_progress()
        damage_delta = max(0.0, phi_after - phi_before)

        points = res.score
        cleared = gw.pigs_left == 0
        if cleared:
            points += UNUSED_BIRD_POINTS * gw.birds_left
        self.total_score += points
        terminated = cleared or gw.birds_left == 0
        max_sc = max(self.level.max_score(), 1)

        # Decomposed reward (Eureka component reflection + strict dominance hierarchy)
        if self.reward_mode == "normalized":
            r_task = points / max_sc
        elif self.reward_mode == "wind_shaped":
            r_task = 3.0 * (points / max_sc)
        else:
            r_task = points / 10000.0

        r_progress = self.progress_weight * damage_delta
        r_prox = 0.0
        if self.prox_weight and damage_delta == 0.0 and res.pigs_killed == 0:
            r_prox = self.prox_weight * (1.0 - min(res.min_pig_distance, 12.0) / 12.0)

        r_legacy_shaping = 0.0
        if self.shaping and res.pigs_killed == 0:
            r_legacy_shaping = -self.shaping * min(res.min_pig_distance, 10.0) / 10.0

        reward = r_task + r_progress + r_prox + r_legacy_shaping

        # Prepare closed-loop previous-shot telemetry & evolve wind for next bird
        imp_x = res.first_impact[0] if res.first_impact is not None else (
            res.trajectory[-1][0] if res.trajectory else 0.0)
        miss_dx = min((imp_x - px for px in pig_xs_before), key=abs) if pig_xs_before else 0.0
        if action_cmd is None:
            action_cmd = self.sling.shot_to_action(launch.angle_deg, launch.draw)
        self._prev_shot = {
            "action": action_cmd,
            "impact_x": imp_x,
            "miss_dx": miss_dx,
            "damage_delta": damage_delta,
        }

        if not terminated and self.wind_domain is not None:
            self.current_wind = self.wind_domain.shift_between_shots(
                self.current_wind, self.np_random, level=self.level, launcher=self.sling,
                scale=self.wind_scale, still_air_drag=self.sim.drag, drag_k=self.sim.drag_k)
            micro = self.wind_domain.sample_micro_gust(
                self.np_random, scale=self.wind_scale, deterministic=self._deterministic_mode())
            gw.set_wind(self.current_wind, micro_gust=micro)

        info = {
            "shot_score": points, "total_score": self.total_score, "pigs_left": gw.pigs_left,
            "pigs_killed": res.pigs_killed, "blocks_destroyed": res.blocks_destroyed,
            "cleared": cleared, "min_pig_distance": res.min_pig_distance,
            "first_impact": res.first_impact, "angle_deg": launch.angle_deg,
            "speed": launch.speed, "draw": launch.draw, "sim_time": res.sim_time,
            "max_score": self.level.max_score(),
            "frac_max": self.total_score / max_sc,
            "wind_speed": shot_wind.speed, "wind_angle_deg": shot_wind.angle_deg,
            "wind_vx": shot_wind.vx, "wind_vy": shot_wind.vy, "wind_shear": shot_wind.shear,
            "is_boundary_wind": self._is_boundary,
            "miss_dx": miss_dx, "damage_delta": damage_delta,
            "r_task": float(r_task), "r_progress": float(r_progress),
            "r_prox": float(r_prox), "r_shaping": float(r_legacy_shaping),
        }
        return self._obs(), float(reward), terminated, False, info

    # ---------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        return observe(self.gw, self.max_pigs, self.max_blocks,
                       wind_obs=self.wind_obs, wind=self.current_wind,
                       prev_shot=self._prev_shot)

    # --------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array" or self.gw is None:
            return None
        import matplotlib.pyplot as plt

        from .render import draw
        fig, ax = plt.subplots(figsize=(10, 4))
        draw(self.gw, ax=ax, title=f"{self.level.name}  score {self.total_score}")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img
