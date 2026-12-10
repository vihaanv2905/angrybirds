"""Runs a whole level in the co-simulation: plan a shot, let the SO-101 fire
it, wait for the game to settle, plan the next one from the new state.

Planning (a grid search with the analytic launch + Box2D) runs in a
background thread so a live viewer keeps rendering meanwhile. A fixed
`ShotPlan` can be given instead (e.g. from a trained policy).
"""
from __future__ import annotations

import threading

from .cosim import CoSim, ShotPlan, plan_shot
from .levels import Level
from .wind import WindField


class Show:
    def __init__(self, level: Level, plans: list[ShotPlan] | None = None,
                 workers: int | None = None, pause: float = 0.8, policy=None,
                 wind: WindField | None = None):
        """policy: optional angrybirds.policy.NumpyPolicy (a trained π_aim,
        launcher 'arm'). It aims every bird; otherwise the grid planner does."""
        self.sim = CoSim(level, wind=wind)
        self.fixed = list(plans or [])
        self.policy = policy
        if policy is not None and policy.launcher_name != "arm":
            raise ValueError("this policy was trained with the reel launcher; the robot needs "
                             "one trained with --launcher arm")
        self.workers = workers
        self.pause = pause                   # sim seconds between shots
        self._plan: ShotPlan | None = None
        self._planned_score: int | None = None
        self._thread: threading.Thread | None = None
        self._idle_since: float | None = 0.0
        self.finished = False

    def _plan_async(self) -> None:
        def work():
            plan, sc = plan_shot(self.sim.gw, workers=self.workers)
            self._plan, self._planned_score = plan, sc
        self._plan, self._planned_score = None, None
        self.sim.status = "planning..."
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def tick(self) -> None:
        """Advance the show by one 1 ms physics step."""
        sim = self.sim
        sim.step()
        if self.finished or sim.busy:
            if sim.busy:
                self._idle_since = None
            return
        gw = sim.gw
        if gw.pigs_left == 0 or gw.birds_left == 0:
            self.finished = True
            sim.status = (f"LEVEL CLEARED: {gw.score}" if gw.pigs_left == 0
                          else f"out of birds: {gw.score}")
            return
        if self._idle_since is None:
            self._idle_since = sim.d.time
        if sim.d.time - self._idle_since < self.pause:
            return
        if self.fixed:
            sim.fire(self.fixed.pop(0))
            self._idle_since = None
            return
        if self.policy is not None:
            prev_shot = None
            if sim.logs:
                lg = sim.logs[-1]
                imp_x = lg.first_impact[0] if lg.first_impact else (lg.last_traj_x or 0.0)
                pig_xs = getattr(sim, "_pre_shot_pig_xs", None) or [e.body.position.x for e in gw.alive("pig")]
                miss_dx = min((imp_x - px for px in pig_xs), key=abs) if pig_xs else 0.0
                prev_shot = {
                    "action": self.policy.launcher.shot_to_action(lg.plan.angle_deg, lg.plan.draw_frac),
                    "impact_x": imp_x,
                    "miss_dx": miss_dx,
                    "damage_delta": lg.damage_delta,
                }
            angle, draw = self.policy.shot(gw, prev_shot=prev_shot)
            sim.fire(ShotPlan(angle, draw))
            self._planned_score = None
            self._idle_since = None
            return
        if self._thread is None:
            self._plan_async()
        elif not self._thread.is_alive():
            self._thread = None
            sim.fire(self._plan)
            self._idle_since = None

    def hud(self) -> tuple[str, str]:
        left, right = self.sim.hud()
        if self._planned_score is not None and self.sim.logs:
            left += "\nPlanner expected"
            right += f"\n{self._planned_score} pts"
        return left, right
