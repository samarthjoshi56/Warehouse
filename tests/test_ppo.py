import numpy as np
import torch

from agents.ppo import MaskedPPOAgent, PPOConfig
from agents.dqn import flatten_observation
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv
from training.train_ppo import _episode_gae


def test_masked_ppo_never_selects_invalid_action():
    env = WarehouseEnv(WarehouseConfig(num_stacks=4, stack_height=2, num_items=4, seed=31))
    obs, _ = env.reset(seed=31)
    agent = MaskedPPOAgent(
        flatten_observation(obs).size, env.action_space.n,
        PPOConfig(epochs=1, minibatch_size=4), seed=31,
    )
    for _ in range(20):
        if not obs["action_mask"].any():
            break
        action, log_prob, value = agent.act(obs, explore=True)
        assert obs["action_mask"][action] == 1
        assert np.isfinite(log_prob)
        assert np.isfinite(value)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break


def test_ppo_update_produces_finite_losses():
    env = WarehouseEnv(WarehouseConfig(num_stacks=3, stack_height=2, num_items=4, seed=32))
    obs, _ = env.reset(seed=32)
    agent = MaskedPPOAgent(
        flatten_observation(obs).size, env.action_space.n,
        PPOConfig(epochs=2, minibatch_size=2), seed=32,
    )
    states = np.stack([flatten_observation(obs)] * 4)
    masks = np.stack([obs["action_mask"]] * 4)
    actions = np.asarray([int(np.flatnonzero(obs["action_mask"])[0])] * 4)
    logs = np.zeros(4, dtype=np.float32)
    returns = np.asarray([1.0, 0.5, 0.25, 0.0], dtype=np.float32)
    advantages = returns.copy()
    losses = agent.update(states, masks, actions, logs, returns, advantages)
    assert all(np.isfinite(value) for value in losses.values())


def test_episode_gae_respects_terminal_boundary():
    returns, advantages = _episode_gae(
        rewards=[1.0, 2.0], values=[0.5, 0.5], dones=[0.0, 1.0],
        gamma=0.9, lam=0.95,
    )
    assert returns.shape == (2,)
    assert advantages.shape == (2,)
    assert np.all(np.isfinite(returns))
    assert returns[1] == 2.0
