"""Bounded-action PPO policy & trainer extensions for Stable-Baselines3.

Addresses the two continuous-control PPO pathologies identified in `index.html`
and analyzed by Andrychowicz et al. (2021) / Chou et al. (2017):
1. Action-bound saturation (`draw = 1.00`):
   Standard SB3 `ActorCriticPolicy` leaves `mean_actions = action_net(latent_pi)`
   unbounded while the environment clips `action` to `[-1, 1]`. Positive
   advantages near full draw push `mean_actions` past `+2.0`, parking the policy
   in a zero-sensitivity dead zone.
   `BoundedMeanMlpPolicy` applies `mean_actions = tanh(raw_logits)` with `0.01`
   orthogonal output-layer gain, keeping the deterministic mean strictly inside
   `(-1, 1)`, while `BoundedPPO` adds a gentle differentiable pre-squash logit
   margin penalty `bound_reg * mean(relu(|raw_logits| - logit_margin)^2)` (at
   `logit_margin = 2.6`, `tanh(2.6) = 0.989`, so >99.4% draw remains freely
   accessible without vanishing tanh derivatives).
2. Post-peak drift (`0.822 -> 0.760`) & value shock during fine-tuning:
   Supports linear/cosine LR schedules, `target_kl` early stopping, and optional
   actor-freeze critic warm-up steps for Physical Intelligence-style fine-tuning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance


class BoundedMeanMlpPolicy(ActorCriticPolicy):
    """MLP Actor-Critic whose actor mean is smoothly bounded in (-1, 1) via tanh,
    with small-gain (0.01) orthogonal initialization on `action_net`."""

    squash_mean: bool = True

    def __init__(self, *args, action_init_gain: float = 0.01,
                 init_bias: tuple[float, float] = (0.0, 0.25), **kwargs):
        self._action_init_gain = float(action_init_gain)
        self._init_bias = init_bias
        super().__init__(*args, **kwargs)
        if isinstance(self.action_net, nn.Linear):
            nn.init.orthogonal_(self.action_net.weight, gain=self._action_init_gain)
            if self.action_net.bias is not None:
                with torch.no_grad():
                    self.action_net.bias.zero_()
                    for idx, val in enumerate(self._init_bias[:self.action_net.bias.numel()]):
                        self.action_net.bias[idx] = float(val)

    def raw_action_logits(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(obs)
        latent_pi, _ = self.mlp_extractor(features)
        return self.action_net(latent_pi)

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        raw_logits = self.action_net(latent_pi)
        mean_actions = torch.tanh(raw_logits)
        return self.action_dist.proba_distribution(mean_actions, self.log_std)


class BoundedPPO(PPO):
    """PPO extension adding differentiable pre-tanh logit margin regularization
    and optional critic-only warm-up steps during policy fine-tuning."""

    def __init__(self, *args, bound_reg_coef: float = 0.02,
                 logit_margin: float = 2.6,
                 critic_warmup_steps: int = 0, **kwargs):
        self.bound_reg_coef = float(bound_reg_coef)
        self.logit_margin = float(logit_margin)
        self.critic_warmup_steps = int(critic_warmup_steps)
        super().__init__(*args, **kwargs)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = (
            self.clip_range_vf(self._current_progress_remaining)
            if self.clip_range_vf is not None else None
        )

        in_critic_warmup = self.num_timesteps <= self.critic_warmup_steps
        entropy_losses, pg_losses, value_losses, bound_losses = [], [], [], []
        clip_fractions = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = nn.functional.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                bound_loss = torch.tensor(0.0, device=self.device)
                if self.bound_reg_coef > 0.0 and hasattr(self.policy, "raw_action_logits"):
                    raw_logits = self.policy.raw_action_logits(rollout_data.observations)
                    excess = torch.relu(torch.abs(raw_logits) - self.logit_margin)
                    bound_loss = self.bound_reg_coef * torch.mean(excess * excess)
                bound_losses.append(bound_loss.item())

                if in_critic_warmup:
                    loss = self.vf_coef * value_loss
                else:
                    loss = (policy_loss
                            + self.ent_coef * entropy_loss
                            + self.vf_coef * value_loss
                            + bound_loss)

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if (not in_critic_warmup and self.target_kl is not None
                        and approx_kl_div > 1.5 * self.target_kl):
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at epoch {epoch} due to reaching max kl: {approx_kl_div:.4f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", float(sum(entropy_losses) / max(len(entropy_losses), 1)))
        self.logger.record("train/policy_gradient_loss", float(sum(pg_losses) / max(len(pg_losses), 1)))
        self.logger.record("train/value_loss", float(sum(value_losses) / max(len(value_losses), 1)))
        self.logger.record("train/bound_reg_loss", float(sum(bound_losses) / max(len(bound_losses), 1)))
        self.logger.record("train/approx_kl", float(sum(approx_kl_divs) / max(len(approx_kl_divs), 1)))
        self.logger.record("train/clip_fraction", float(sum(clip_fractions) / max(len(clip_fractions), 1)))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("train/critic_warmup", float(in_critic_warmup))
