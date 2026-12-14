"""Action-masked Proximal Policy Optimisation agent."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.dqn import flatten_observation


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.policy = nn.Linear(hidden_dim, action_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, states: torch.Tensor):
        features = self.shared(states)
        return self.policy(features), self.value(features).squeeze(-1)


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    epochs: int = 8
    minibatch_size: int = 256
    hidden_dim: int = 256
    max_grad_norm: float = 0.5


class MaskedPPOAgent:
    def __init__(self, observation_dim: int, action_dim: int,
                 config: PPOConfig | None = None, seed: int = 0,
                 device: str | None = None):
        self.config = config or PPOConfig()
        self.action_dim = int(action_dim)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.network = ActorCritic(observation_dim, action_dim, self.config.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)

    def act(self, observation: dict[str, np.ndarray], explore: bool = False):
        state = torch.as_tensor(flatten_observation(observation), dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        mask = torch.as_tensor(observation["action_mask"], dtype=torch.bool,
                               device=self.device).unsqueeze(0)
        if not bool(mask.any()):
            raise ValueError("No valid action is available")
        with torch.no_grad():
            logits, value = self.network(state)
            logits = logits.masked_fill(~mask, -1e9)
            distribution = Categorical(logits=logits)
            action = distribution.sample() if explore else torch.argmax(logits, dim=-1)
            log_prob = distribution.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def update(self, states, masks, actions, old_log_probs, returns, advantages):
        c = self.config
        states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        masks_t = torch.as_tensor(np.asarray(masks), dtype=torch.bool, device=self.device)
        actions_t = torch.as_tensor(np.asarray(actions), dtype=torch.int64, device=self.device)
        old_log_t = torch.as_tensor(np.asarray(old_log_probs), dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(np.asarray(returns), dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(np.asarray(advantages), dtype=torch.float32, device=self.device)
        if len(states_t) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
        totals = []
        indices = np.arange(len(states_t))
        for _ in range(c.epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), c.minibatch_size):
                batch = indices[start:start + c.minibatch_size]
                logits, values = self.network(states_t[batch])
                logits = logits.masked_fill(~masks_t[batch], -1e9)
                distribution = Categorical(logits=logits)
                new_log = distribution.log_prob(actions_t[batch])
                entropy = distribution.entropy().mean()
                ratio = torch.exp(new_log - old_log_t[batch])
                unclipped = ratio * adv_t[batch]
                clipped = torch.clamp(ratio, 1.0-c.clip_range, 1.0+c.clip_range) * adv_t[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(values, returns_t[batch])
                loss = policy_loss + c.value_coefficient * value_loss - c.entropy_coefficient * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), c.max_grad_norm)
                self.optimizer.step()
                totals.append((float(policy_loss.detach()), float(value_loss.detach()),
                               float(entropy.detach())))
        means = np.asarray(totals, dtype=np.float64).mean(axis=0)
        return {"policy_loss": float(means[0]), "value_loss": float(means[1]),
                "entropy": float(means[2])}

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"network": self.network.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "config": self.config.__dict__, "metadata": metadata or {}}, path)

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["network"])
        return checkpoint.get("metadata", {})
