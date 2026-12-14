"""Train action-masked PPO on independent warehouse episodes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from agents.dqn import flatten_observation
from agents.ppo import MaskedPPOAgent, PPOConfig
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv


def _episode_gae(rewards, values, dones, gamma, lam):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    last = 0.0
    for index in reversed(range(len(rewards))):
        next_value = 0.0 if dones[index] else (
            values[index + 1] if index + 1 < len(values) else 0.0
        )
        delta = rewards[index] + gamma * next_value * (1.0 - dones[index]) - values[index]
        last = delta + gamma * lam * (1.0 - dones[index]) * last
        advantages[index] = last
    returns = advantages + np.asarray(values, dtype=np.float32)
    return returns, advantages


def train(episodes=100, seed_start=10000, scenario="B", num_items=40,
          output="artifacts/ppo_warehouse.pt", observation_version=1,
          update_every=5):
    if episodes < 1 or update_every < 1:
        raise ValueError("episodes and update_every must be positive")
    config = WarehouseConfig(num_items=num_items, scenario=scenario,
                             observation_version=observation_version)
    probe = WarehouseEnv(config)
    observation, _ = probe.reset(seed=seed_start)
    agent = MaskedPPOAgent(flatten_observation(observation).size,
                           probe.action_space.n, PPOConfig(), seed=seed_start)
    history = []
    pending = []

    for episode in range(episodes):
        env = WarehouseEnv(config)
        obs, reset_info = env.reset(seed=seed_start + episode)
        states, masks, actions, log_probs, values, rewards, dones = ([] for _ in range(7))
        total_reward = 0.0
        terminated = bool(reset_info.get("terminated", False))
        truncated = False
        while not (terminated or truncated):
            mask = np.asarray(obs["action_mask"], dtype=bool)
            if not mask.any():
                if env.current_item is not None:
                    raise RuntimeError(f"Empty action mask with active item {env.current_item.id}")
                obs, reward, terminated, truncated, _ = env.step(0)
                total_reward += float(reward)
                if rewards:
                    rewards[-1] += float(reward)
                    dones[-1] = float(terminated or truncated)
                continue
            state = flatten_observation(obs)
            action, log_prob, value = agent.act(obs, explore=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            states.append(state)
            masks.append(mask.astype(np.int8))
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(float(reward))
            dones.append(float(terminated or truncated))
            total_reward += float(reward)
            obs = next_obs

        if states:
            returns, advantages = _episode_gae(
                rewards, values, dones, agent.config.gamma, agent.config.gae_lambda
            )
            pending.append((states, masks, actions, log_probs, returns, advantages))
        metrics = env.get_metrics()
        history.append({
            "episode": episode + 1, "seed": seed_start + episode,
            "return": total_reward, **metrics,
        })
        print(json.dumps(history[-1]), flush=True)

        if len(pending) >= update_every or episode == episodes - 1:
            if pending:
                fields = [np.concatenate([part[i] for part in pending], axis=0)
                          for i in range(6)]
                agent.update(*fields)
                pending.clear()
            agent.save(output, {
                "algorithm": "masked_ppo", "scenario": scenario,
                "episodes_completed": episode + 1,
                "seed_start": seed_start,
                "observation_version": observation_version,
                "config": agent.config.__dict__,
            })

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--scenario", choices=["A", "B", "C"], default="B")
    parser.add_argument("--num-items", type=int, default=40)
    parser.add_argument("--output", default="artifacts/ppo_warehouse.pt")
    parser.add_argument("--observation-version", type=int, choices=[1, 2], default=1)
    parser.add_argument("--update-every", type=int, default=5)
    args = parser.parse_args()
    train(args.episodes, args.seed_start, args.scenario, args.num_items,
          args.output, args.observation_version, args.update_every)


if __name__ == "__main__":
    main()
