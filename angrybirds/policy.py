"""Run a trained aiming policy (runs/<name>/policy.npz) with plain numpy.

The file holds the PPO actor (tanh MLP -> mean action), exported by
train/aim_ppo.py, so no torch or Stable-Baselines3 is needed to play.
Automatically detects whether the checkpoint expects 473-D legacy observations
or 485-D wind + closed-loop previous-shot observations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .env import obs_size, observe
from .launchers import make_launcher
from .wind import WindField


class NumpyPolicy:
    def __init__(self, path):
        path = Path(path)
        if path.is_dir():                       # a run directory
            best = path / "policy_best.npz"
            path = best if best.exists() else path / "policy.npz"
        z = np.load(path)
        self.path = path
        self.launcher_name = str(z["launcher"])
        n = int(z["n_hidden"])
        self.layers = [(z[f"W{k}"], z[f"b{k}"]) for k in range(n)]
        self.out = (z["W_out"], z["b_out"])
        self.obs_dim = int(self.layers[0][0].shape[1]) if self.layers else int(self.out[0].shape[1])
        self.wind_obs = bool(z["wind_obs"]) if "wind_obs" in z else (
            self.obs_dim == obs_size(wind_obs=True))
        self.squash_mean = bool(z["squash_mean"]) if "squash_mean" in z else False
        min_draw = float(z["min_draw_frac"]) if "min_draw_frac" in z else None
        self.launcher = make_launcher(self.launcher_name, min_draw_frac=min_draw)

    def act(self, obs: np.ndarray) -> np.ndarray:
        h = np.asarray(obs, dtype=np.float64)
        if h.shape[0] != self.obs_dim:
            # Graceful adapter: slice if legacy policy fed 485-D obs, or zero-pad if wind policy fed 473-D obs
            if h.shape[0] > self.obs_dim:
                h = h[:self.obs_dim]
            else:
                padded = np.zeros(self.obs_dim, dtype=np.float64)
                padded[:h.shape[0]] = h
                h = padded
        for W, b in self.layers:
            h = np.tanh(W @ h + b)
        W, b = self.out
        raw = W @ h + b
        if self.squash_mean:
            return np.tanh(raw)
        return np.clip(raw, -1.0, 1.0)

    def shot(self, gw, *, wind: WindField | None = None,
             prev_shot: dict | None = None) -> tuple[float, float]:
        """(angle_deg, draw_frac) for the current game state (and active wind)."""
        obs = observe(gw, wind_obs=self.wind_obs, wind=wind, prev_shot=prev_shot)
        return self.launcher.action_to_shot(self.act(obs))
