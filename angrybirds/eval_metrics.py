"""Statistical RL evaluation metrics (`rliable` + Anthropic agent eval suite).

Implements dependency-free NumPy versions of:
- Interquartile Mean (IQM) & Optimality Gap (Agarwal et al., NeurIPS 2021)
- Stratified Bootstrap 95% Confidence Intervals across seeds x tasks
- `pass@k` (capability ceiling) and `pass^k` (consistency reliability)
  from Anthropic's "Demystifying Evals for AI Agents"
- Action-bound health & wind-compensation diagnostics (draw saturation rate,
  dynamic range, headwind-vs-tailwind force modulation).
"""
from __future__ import annotations

import numpy as np


def interquartile_mean(scores) -> float:
    """Mean of the middle 50% of observations (trims bottom 25% and top 25%).
    Robust to outlier levels/seeds while retaining ~2x higher statistical
    efficiency than the sample median (Agarwal et al., 2021)."""
    arr = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = arr.size
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    lo = 0.25 * n
    hi = 0.75 * n
    i_lo = int(np.floor(lo))
    i_hi = int(np.ceil(hi))
    weights = np.ones(i_hi - i_lo, dtype=np.float64)
    weights[0] -= (lo - i_lo)
    weights[-1] -= (i_hi - hi)
    return float(np.sum(arr[i_lo:i_hi] * weights) / np.sum(weights))


def optimality_gap(scores, target: float = 0.85) -> float:
    """Expected shortfall below target threshold `target` (lower is better)."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        return float(target)
    return float(np.mean(np.maximum(0.0, target - arr)))


def performance_profile(scores, thresholds=None) -> dict[str, list[float]]:
    """Tail distribution P(score > tau) across thresholds tau in [0, 1]."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    taus = np.linspace(0.0, 1.0, 21) if thresholds is None else np.asarray(thresholds, dtype=np.float64)
    if arr.size == 0:
        probs = np.zeros_like(taus)
    else:
        probs = np.mean(arr[:, None] >= taus[None, :], axis=0)
    return {
        "thresholds": [round(float(t), 3) for t in taus],
        "fraction_above": [round(float(p), 4) for p in probs],
    }


def stratified_bootstrap_ci(score_matrix, stat_fn=interquartile_mean,
                            n_boot: int = 2000, ci: float = 0.95,
                            seed: int = 0) -> dict[str, float]:
    """Bootstrap confidence interval for:
    - 1-D `(n_tasks,)`: resamples tasks
    - 2-D `(n_seeds, n_tasks)`: resamples seeds and tasks (Agarwal et al., 2021)
    - 3-D `(n_seeds, n_tasks, n_trials)`: cluster-stratified bootstrap resampling
      seeds and whole task blocks `(s_idx, t_idx, :)` to preserve intra-level
      trial correlation."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.size == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    point = float(stat_fn(mat))
    rng = np.random.default_rng(seed)
    alpha = (1.0 - ci) / 2.0
    if mat.ndim == 1:
        n = mat.shape[0]
        idx = rng.integers(0, n, size=(n_boot, n))
        samples = np.array([stat_fn(mat[i]) for i in idx], dtype=np.float64)
    elif mat.ndim == 2:
        n_seeds, n_tasks = mat.shape
        samples = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            s_idx = rng.integers(0, n_seeds, size=n_seeds)
            t_idx = rng.integers(0, n_tasks, size=n_tasks)
            samples[b] = stat_fn(mat[s_idx][:, t_idx])
    else:
        n_seeds, n_tasks = mat.shape[0], mat.shape[1]
        samples = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            s_idx = rng.integers(0, n_seeds, size=n_seeds)
            t_idx = rng.integers(0, n_tasks, size=n_tasks)
            samples[b] = stat_fn(mat[s_idx][:, t_idx, ...])
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return {
        "estimate": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def pass_k_metrics(cleared_matrix) -> dict[str, float]:
    """Given boolean matrix `(n_levels, k_trials)` of stochastic trials:
    - `pass_at_k`: fraction of levels cleared at least once across k trials
    - `pass_hat_k` (`pass^k`): fraction of levels cleared in ALL k trials
    - `mean_trial_clear`: average single-trial clear rate."""
    m = np.asarray(cleared_matrix, dtype=bool)
    if m.size == 0:
        return {"pass_at_k": 0.0, "pass_hat_k": 0.0, "mean_trial_clear": 0.0}
    if m.ndim == 1:
        m = m[:, None]
    return {
        "pass_at_k": round(float(np.mean(np.any(m, axis=1))), 4),
        "pass_hat_k": round(float(np.mean(np.all(m, axis=1))), 4),
        "mean_trial_clear": round(float(np.mean(m)), 4),
    }


def action_health_diagnostics(shots: list[dict]) -> dict[str, float]:
    """Audit shot transcripts for draw saturation (`draw = 1.0` bug) and diversity."""
    if not shots:
        return {
            "n_shots": 0, "draw_mean": 0.0, "draw_std": 0.0,
            "draw_p10": 0.0, "draw_p90": 0.0, "draw_dynamic_range": 0.0,
            "draw_saturation_rate": 0.0, "angle_mean": 0.0, "angle_std": 0.0,
        }
    draws = np.array([float(s["draw"]) for s in shots], dtype=np.float64)
    angles = np.array([float(s["angle"]) for s in shots], dtype=np.float64)
    p10, p90 = np.quantile(draws, [0.10, 0.90])
    return {
        "n_shots": int(draws.size),
        "draw_mean": round(float(np.mean(draws)), 4),
        "draw_std": round(float(np.std(draws)), 4),
        "draw_p10": round(float(p10), 4),
        "draw_p90": round(float(p90), 4),
        "draw_dynamic_range": round(float(p90 - p10), 4),
        "draw_saturation_rate": round(float(np.mean(draws >= 0.985)), 4),
        "angle_mean": round(float(np.mean(angles)), 2),
        "angle_std": round(float(np.std(angles)), 2),
    }
