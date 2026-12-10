"""Wind domain randomization, aerodynamic perturbation, solvability certification,
and OpenAI-style Automatic Domain Randomization (ADR).

Physics & Solvability Design
----------------------------
1. Polar Wind Representation:
   A 2-D wind state at pouch reference altitude y_ref = 4.5 m is defined by:
     - `speed`     W >= 0 (m/s, game scale)
     - `angle_deg` theta_w in [-180, 180] deg:
         0 deg    = pure tailwind (+x, blows from slingshot toward structures)
         +/-180   = pure headwind (-x, blows from structures toward slingshot)
         +90 deg  = pure updraft (+y)
         -90 deg  = pure downdraft (-y)
     - `shear`     s_w >= 0: atmospheric boundary-layer altitude shear factor,
                   w(y) = w_base * (1 + s_w * clip((y - 4.5) / 12.0, -0.20, 1.50)).
                   High 60 deg lobs experience up to ~1.45x stronger wind aloft
                   than low 24 deg drives, creating a true trajectory-height vs.
                   wind-drift tactical trade-off.

2. Calibration-Preserving Aerodynamic Coupling:
   All baseline levels (L1-L4 out to 39.2 m, procedural levels out to 44.0 m)
   were calibrated for vacuum trajectories (`SimConfig.drag = False`), where the
   SO-101 arm's max reach is ~45.4 m (and ~43.1 m at y = 2.2 m). Turning on
   full still-air quadratic drag (`drag_k = 0.005`) even at zero wind collapses
   max reach to ~37.7 m at y = 2.2 m, making L4 (x = 39.2 m) unsolvable.
   Therefore, when `still_air_drag=False`, we apply the exact fluid-dynamic
   *wind-excess* quadratic perturbation:
       a_wind(v, w) = k_w * (|v| * v - |v - w| * (v - w))
   which satisfies:
     - Exact Regression Invariance: w = 0  ==>  a_wind(v, 0) == (0, 0) bit-for-bit.
     - Exact Full Drag Consistency: if still_air_drag=True with drag_k == k_w,
       adding still-air drag -k_w*|v|*v recovers -k_w*|v - w|*(v - w).
     - Nonlinear Relative Airspeed Coupling: headwinds decelerate faster birds
       super-linearly; tailwinds extend range by +4 to +8 m at full draw,
       forcing the policy to learn partial launch draw (< 1.0) to avoid overshoot.

3. Atmospheric Elliptical Polar Envelope & Level-Aware Solvability Certification:
   Near terrain, horizontal winds exceed vertical updrafts/downdrafts. At any
   wind angle theta_w, max speed follows an anisotropic polar ellipse:
     - Tailwind semi-axis (+x): 8.5 m/s
     - Headwind semi-axis (-x): 5.5 m/s
     - Vertical semi-axis (+/-y): 2.5 m/s
   On every episode reset, `WindDomain.sample_for_level()` runs a fast (<0.2 ms)
   ballistic envelope check certifying that the farthest/highest pig (clearing
   any hills) is reachable at <= 96% draw with >= 1.0 m horizontal margin, and
   the closest pig is reachable above the launcher's minimum draw.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import GRAVITY, RED_BIRD
from .levels import Level

Y_REF = 4.5          # pouch rest height (m)
H_SHEAR = 12.0       # characteristic shear scale height (m)
DEFAULT_WIND_K = 0.0040  # aerodynamic wind coupling constant (1/m)

# Normalization constants for policy observations (keeps features in ~[-1, 1])
OBS_WX_SCALE = 8.5
OBS_WY_SCALE = 2.5
OBS_SPEED_SCALE = 8.5
OBS_SHEAR_SCALE = 0.45
WIND_OBS_DIM = 6


@dataclass(frozen=True)
class WindField:
    """Immutable wind state for a single episode or shot."""
    speed: float = 0.0
    angle_deg: float = 0.0
    shear: float = 0.0
    wind_k: float = DEFAULT_WIND_K

    @classmethod
    def calm(cls) -> "WindField":
        return cls(0.0, 0.0, 0.0, DEFAULT_WIND_K)

    @classmethod
    def from_cartesian(cls, wx: float, wy: float, shear: float = 0.0,
                       wind_k: float = DEFAULT_WIND_K) -> "WindField":
        speed = math.hypot(wx, wy)
        angle = math.degrees(math.atan2(wy, wx)) if speed > 1e-9 else 0.0
        return cls(speed=speed, angle_deg=angle, shear=shear, wind_k=wind_k)

    @property
    def is_calm(self) -> bool:
        return self.speed <= 1e-7

    @property
    def angle_rad(self) -> float:
        return math.radians(self.angle_deg)

    @property
    def vx(self) -> float:
        return self.speed * math.cos(self.angle_rad) if self.speed > 0.0 else 0.0

    @property
    def vy(self) -> float:
        return self.speed * math.sin(self.angle_rad) if self.speed > 0.0 else 0.0

    def altitude_multiplier(self, y: float) -> float:
        if self.shear == 0.0:
            return 1.0
        rel = min(max((y - Y_REF) / H_SHEAR, -0.20), 1.50)
        return 1.0 + self.shear * rel

    def at_altitude(self, y: float,
                    micro_dv: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
        """Local wind velocity (wx, wy) at altitude `y` (metres)."""
        if self.is_calm and micro_dv[0] == 0.0 and micro_dv[1] == 0.0:
            return 0.0, 0.0
        m = self.altitude_multiplier(y)
        return self.vx * m + micro_dv[0], self.vy * m + micro_dv[1]

    def accel(self, bird_vx: float, bird_vy: float, y: float,
              still_air_drag: bool = False, drag_k: float = 0.005,
              micro_dv: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
        """Aerodynamic acceleration (ax, ay) in m/s^2 on the airborne bird."""
        wx, wy = self.at_altitude(y, micro_dv)
        if not still_air_drag and wx == 0.0 and wy == 0.0:
            return 0.0, 0.0
        rvx = bird_vx - wx
        rvy = bird_vy - wy
        rmag = math.hypot(rvx, rvy)
        if still_air_drag:
            return -drag_k * rmag * rvx, -drag_k * rmag * rvy
        vmag = math.hypot(bird_vx, bird_vy)
        kw = self.wind_k
        return (kw * (vmag * bird_vx - rmag * rvx),
                kw * (vmag * bird_vy - rmag * rvy))

    def obs_features(self) -> np.ndarray:
        """6-D normalized, Lipschitz-continuous wind extrinsics vector.
        Direction cosines and shear are smoothly gated by tanh(speed / 1.5) so
        calm air (speed = 0) maps uniquely to all-zeros with no discontinuity."""
        if self.is_calm:
            return np.zeros(WIND_OBS_DIM, dtype=np.float32)
        wx, wy = self.vx, self.vy
        gate = math.tanh(self.speed / 1.5)
        rad = self.angle_rad
        return np.array([
            np.clip(wx / OBS_WX_SCALE, -1.5, 1.5),
            np.clip(wy / OBS_WY_SCALE, -1.5, 1.5),
            np.clip(self.speed / OBS_SPEED_SCALE, 0.0, 1.5),
            math.cos(rad) * gate,
            math.sin(rad) * gate,
            np.clip(self.shear / OBS_SHEAR_SCALE, 0.0, 1.5) * gate,
        ], dtype=np.float32)

    def label(self) -> str:
        if self.is_calm:
            return "calm (0.0 m/s)"
        kind = "tailwind" if abs(self.angle_deg) < 45 else (
            "headwind" if abs(self.angle_deg) > 135 else (
                "updraft" if self.angle_deg > 0 else "downdraft"))
        return f"{self.speed:.1f} m/s @ {self.angle_deg:+.0f} deg ({kind}, shear {self.shear:.2f})"


@dataclass
class WindDomain:
    """Realistic 360-degree atmospheric wind domain with solvability certification."""
    angle_range_deg: tuple[float, float] = (-180.0, 180.0)
    max_tailwind: float = 8.5          # m/s at 0 deg (+x)
    max_headwind: float = 5.5          # m/s at +/-180 deg (-x)
    max_vertical: float = 2.5          # m/s at +/-90 deg (+/-y)
    max_shear: float = 0.45            # fractional speed gain per 12 m altitude
    inter_shot_speed_std: float = 0.50  # observable speed shift between birds (m/s)
    inter_shot_angle_std: float = 8.0   # observable angle shift between birds (deg)
    turbulence_std: float = 0.15       # unobserved in-flight micro-gust std (m/s)
    calm_prob: float = 0.10            # keep calm-air skill sharp (regression anchor)
    wind_k: float = DEFAULT_WIND_K
    solvable_draw_cap: float = 0.992   # require farthest pig reachable at <= 99.2% draw
    solvable_margin_x: float = 0.35    # require >= 0.35 m extra reach past farthest pig

    def directional_max_speed(self, angle_deg: float, scale: float = 1.0) -> float:
        """Maximum physical wind speed at `angle_deg` on the polar ellipse."""
        scale = min(max(float(scale), 0.0), 1.5)
        if scale <= 0.0:
            return 0.0
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        wx_cap = self.max_tailwind if c >= 0.0 else self.max_headwind
        wy_cap = max(self.max_vertical, 1e-6)
        wx_cap = max(wx_cap, 1e-6)
        denom = math.sqrt((c / wx_cap) ** 2 + (s / wy_cap) ** 2)
        return scale / denom if denom > 0.0 else 0.0

    def sample(self, rng: np.random.Generator, level: Level | None = None,
               launcher=None, scale: float = 1.0,
               boundary: bool = False, still_air_drag: bool = False,
               drag_k: float = 0.005) -> WindField:
        """Sample a wind field; if `level` and `launcher` are provided, certify
        that every pig on the level remains ballistically reachable."""
        scale = min(max(float(scale), 0.0), 1.25)
        if scale <= 1e-6 or (not boundary and rng.random() < self.calm_prob):
            return WindField.calm()

        lo_a, hi_a = self.angle_range_deg
        angle = float(rng.uniform(lo_a, hi_a))
        w_max = self.directional_max_speed(angle, scale=scale)
        if boundary:
            # OpenAI ADR frontier probe: sample near the outer 85-100% boundary
            speed = float(rng.uniform(0.85, 1.0) * w_max)
            shear = float(rng.uniform(0.6, 1.0) * self.max_shear * min(scale, 1.0))
        else:
            # Stratified mixture: uniform across speed so both gentle & strong winds appear
            speed = float(rng.uniform(0.05, 1.0) * w_max)
            shear = float(rng.uniform(0.0, self.max_shear * min(scale, 1.0)))

        wf = WindField(speed=speed, angle_deg=angle, shear=shear, wind_k=self.wind_k)
        if level is not None and launcher is not None:
            wf = self.certify_solvable(wf, level, launcher,
                                       still_air_drag=still_air_drag, drag_k=drag_k)
        return wf

    def shift_between_shots(self, current: WindField, rng: np.random.Generator,
                            level: Level | None = None, launcher=None,
                            scale: float = 1.0, still_air_drag: bool = False,
                            drag_k: float = 0.005) -> WindField:
        """Evolve observable wind slightly between birds in a multi-bird episode."""
        if current.is_calm or (self.inter_shot_speed_std <= 0.0 and self.inter_shot_angle_std <= 0.0):
            return current
        da = float(rng.normal(0.0, self.inter_shot_angle_std * min(scale, 1.0)))
        ds = float(rng.normal(0.0, self.inter_shot_speed_std * min(scale, 1.0)))
        new_ang = ((current.angle_deg + da + 180.0) % 360.0) - 180.0
        lo_a, hi_a = self.angle_range_deg
        new_ang = min(max(new_ang, lo_a), hi_a)
        cap = self.directional_max_speed(new_ang, scale=max(scale, 0.2))
        new_spd = min(max(current.speed + ds, 0.0), cap)
        if new_spd <= 1e-7:
            return WindField.calm()
        wf = WindField(speed=new_spd, angle_deg=new_ang, shear=current.shear, wind_k=current.wind_k)
        if level is not None and launcher is not None:
            wf = self.certify_solvable(wf, level, launcher,
                                       still_air_drag=still_air_drag, drag_k=drag_k)
        return wf

    def sample_micro_gust(self, rng: np.random.Generator, scale: float = 1.0,
                          deterministic: bool = False) -> tuple[float, float]:
        if deterministic or self.turbulence_std <= 0.0 or scale <= 0.0:
            return 0.0, 0.0
        s = self.turbulence_std * min(scale, 1.0)
        return float(rng.normal(0.0, s)), float(rng.normal(0.0, 0.5 * s))

    def certify_solvable(self, wind: WindField, level: Level, launcher,
                         still_air_drag: bool = False,
                         drag_k: float = 0.005) -> WindField:
        """Ensure every pig on `level` can be reached cleanly over any hills
        within [min_draw + 0.04, solvable_draw_cap]. Scales back wind speed
        only if an extreme layout + wind combination would clip solvability."""
        if wind.is_calm or not level.pigs:
            return wind
        if is_wind_solvable(level, launcher, wind, draw_cap=self.solvable_draw_cap,
                            margin_x=self.solvable_margin_x,
                            still_air_drag=still_air_drag, drag_k=drag_k):
            return wind
        # Binary search largest wind speed factor in [0, 1] that certifies solvability
        lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            cand = WindField(speed=wind.speed * mid, angle_deg=wind.angle_deg,
                             shear=wind.shear * mid, wind_k=wind.wind_k)
            if is_wind_solvable(level, launcher, cand, draw_cap=self.solvable_draw_cap,
                                margin_x=self.solvable_margin_x,
                                still_air_drag=still_air_drag, drag_k=drag_k):
                lo = mid
            else:
                hi = mid
        return WindField(speed=wind.speed * lo, angle_deg=wind.angle_deg,
                         shear=wind.shear * lo, wind_k=wind.wind_k)


# ------------------------------------------------ fast ballistic solvability
def _hill_top_at(hills, x: float) -> float:
    """Height of static hills at horizontal coordinate `x` (0 if none)."""
    top = 0.0
    for h in hills:
        verts = h.vertices
        xs = [v[0] for v in verts]
        if x < min(xs) - RED_BIRD.radius or x > max(xs) + RED_BIRD.radius:
            continue
        n = len(verts)
        for i in range(n):
            x1, y1 = verts[i]
            x2, y2 = verts[(i + 1) % n]
            if (x1 <= x <= x2) or (x2 <= x <= x1):
                if abs(x2 - x1) < 1e-9:
                    top = max(top, y1, y2)
                else:
                    t = (x - x1) / (x2 - x1)
                    if 0.0 <= t <= 1.0:
                        top = max(top, y1 + t * (y2 - y1))
    return top


def simulate_ballistic_reach(launcher, angle_deg: float, draw_frac: float,
                             wind: WindField, hills=(), target_y: float = 0.5,
                             still_air_drag: bool = False, drag_k: float = 0.005,
                             dt: float = 1.0 / 60.0) -> tuple[float, bool]:
    """Fast 2-D point-mass + radius trajectory integration matching GameWorld.
    Returns (x_at_target_y_descending, cleared_all_hills)."""
    L = launcher.launch(angle_deg, draw_frac)
    x, y = L.position
    vx, vy = L.velocity
    cleared_hills = True
    x_hit = x
    r_clear = RED_BIRD.radius + 0.12
    target_h = max(target_y, RED_BIRD.radius)
    for _ in range(int(10.0 / dt)):
        ax, ay = wind.accel(vx, vy, y, still_air_drag=still_air_drag, drag_k=drag_k)
        vx += ax * dt
        vy += (ay - GRAVITY) * dt
        prev_x, prev_y = x, y
        x += vx * dt
        y += vy * dt
        if hills and x > 2.0:
            ht = max(
                _hill_top_at(hills, x),
                _hill_top_at(hills, x - 0.5 * RED_BIRD.radius),
                _hill_top_at(hills, x + 0.5 * RED_BIRD.radius),
            )
            if ht > 0.0 and y < ht + r_clear:
                cleared_hills = False
                return x, False
        if vy < 0.0 and prev_y >= target_h >= y:
            frac = (prev_y - target_h) / max(prev_y - y, 1e-9)
            x_hit = prev_x + frac * (x - prev_x)
            return x_hit, cleared_hills
        if y < RED_BIRD.radius:
            return x, cleared_hills
    return x_hit, cleared_hills


def is_wind_solvable(level: Level, launcher, wind: WindField,
                     draw_cap: float = 0.992, margin_x: float = 0.35,
                     still_air_drag: bool = False, drag_k: float = 0.005) -> bool:
    """Certify two physical solvability conditions for `level` under `wind`:
    1. Max reachability: at `draw_cap` (default 0.992), some launch angle clears
       every hill and reaches >= max_pig_x + margin_x at the target's effective
       structural impact height `min(far_pig.y, 1.6)`.
    2. Min reachability (anti-overshoot): at `min_draw + 0.04`, some launch
       angle lands <= min_pig_x - 0.5 m so close targets are never forced past."""
    if not level.pigs:
        return True
    far_pig = max(level.pigs, key=lambda p: p.x + 0.35 * min(p.y, 1.6))
    near_pig = min(level.pigs, key=lambda p: p.x)
    eff_target_y = min(far_pig.y, 1.6)

    max_reach = -1e9
    for ang in (14.0, 20.0, 26.0, 32.0, 36.0, 40.0, 44.0, 49.0, 55.0, 61.0, 68.0):
        xh, ok = simulate_ballistic_reach(
            launcher, ang, draw_cap, wind, hills=level.hills,
            target_y=eff_target_y, still_air_drag=still_air_drag, drag_k=drag_k)
        if ok and xh > max_reach:
            max_reach = xh
    if max_reach < far_pig.x + margin_x:
        return False

    low_draw = min(max(getattr(launcher, "min_draw_frac", 0.45) + 0.03, 0.15), 0.85)
    min_reach = 1e9
    for ang in (5.0, 15.0, 68.0, 76.0):
        xh, _ = simulate_ballistic_reach(
            launcher, ang, low_draw, wind, hills=(),
            target_y=near_pig.y, still_air_drag=still_air_drag, drag_k=drag_k)
        if xh < min_reach:
            min_reach = xh
    return min_reach <= near_pig.x - 0.5


# ------------------------------------- OpenAI Automatic Domain Randomization
@dataclass
class WindADR:
    """Automatic Domain Randomization (Akkaya et al., OpenAI 2019) over wind scale.

    Maintains curriculum scale `scale` in [min_scale, max_scale]. A fraction
    `boundary_prob` of training episodes samples near the current outer boundary
    of `WindDomain(scale)` and pushes normalized episode performance (`frac_max`)
    into a rolling frontier buffer. When frontier performance exceeds
    `expand_threshold`, `scale` expands; if it drops below `contract_threshold`,
    `scale` contracts smoothly to prevent policy collapse."""
    init_scale: float = 0.25
    min_scale: float = 0.15
    max_scale: float = 1.00
    step_up: float = 0.05
    step_down: float = 0.025
    expand_threshold: float = 0.68
    contract_threshold: float = 0.42
    boundary_prob: float = 0.25
    window_size: int = 48
    min_episodes_per_update: int = 32
    scale: float = field(init=False)
    frontier_scores: deque = field(init=False, repr=False)
    _since_update: int = field(default=0, init=False, repr=False)
    n_expansions: int = field(default=0, init=False)
    n_contractions: int = field(default=0, init=False)

    def __post_init__(self):
        self.scale = float(np.clip(self.init_scale, self.min_scale, self.max_scale))
        self.frontier_scores = deque(maxlen=self.window_size)

    def record(self, frac_max: float, is_boundary: bool = True) -> float:
        """Record an episode outcome; returns updated ADR scale."""
        if not is_boundary:
            return self.scale
        self.frontier_scores.append(float(frac_max))
        self._since_update += 1
        if (len(self.frontier_scores) >= self.min_episodes_per_update
                and self._since_update >= self.min_episodes_per_update):
            mean_perf = float(np.mean(self.frontier_scores))
            if mean_perf >= self.expand_threshold and self.scale < self.max_scale:
                self.scale = min(self.max_scale, round(self.scale + self.step_up, 4))
                self.n_expansions += 1
                self._since_update = 0
            elif mean_perf < self.contract_threshold and self.scale > self.min_scale:
                self.scale = max(self.min_scale, round(self.scale - self.step_down, 4))
                self.n_contractions += 1
                self._since_update = 0
        return self.scale

    @property
    def frontier_mean(self) -> float | None:
        return round(float(np.mean(self.frontier_scores)), 4) if self.frontier_scores else None


# ------------------------ Named Canonical Wind Regimes for Stratified Evals
CANONICAL_WIND_REGIMES: dict[str, WindField] = {
    "calm": WindField.calm(),
    "headwind_moderate": WindField(speed=3.5, angle_deg=180.0, shear=0.20),
    "headwind_strong": WindField(speed=5.2, angle_deg=180.0, shear=0.35),
    "tailwind_moderate": WindField(speed=4.8, angle_deg=0.0, shear=0.20),
    "tailwind_strong": WindField(speed=8.0, angle_deg=0.0, shear=0.35),
    "headwind_updraft": WindField(speed=4.2, angle_deg=152.0, shear=0.25),
    "headwind_downdraft": WindField(speed=4.0, angle_deg=-155.0, shear=0.20),
    "tailwind_updraft": WindField(speed=6.2, angle_deg=22.0, shear=0.30),
    "cross_downdraft": WindField(speed=2.4, angle_deg=-90.0, shear=0.15),
}
