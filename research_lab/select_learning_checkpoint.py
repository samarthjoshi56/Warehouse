"""Select the best independently trained checkpoint using validation seeds only."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from agents.dqn import DQNAgent, DQNConfig, flatten_observation
from agents.ppo import MaskedPPOAgent, PPOConfig
from baselines.strategies import ImprovedGreedy
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv


def evaluate_one(kind, checkpoint, seed, scenario, items):
    env = WarehouseEnv(WarehouseConfig(num_items=items, scenario=scenario))
    obs, info = env.reset(seed=seed)
    if kind == "dqn":
        agent = DQNAgent(flatten_observation(obs).size, env.action_space.n, DQNConfig())
        metadata = agent.load(checkpoint)
    elif kind == "ppo":
        agent = MaskedPPOAgent(flatten_observation(obs).size, env.action_space.n, PPOConfig())
        metadata = agent.load(checkpoint)
    else:
        raise ValueError(kind)
    if int(metadata.get("observation_version", 1)) != env.config.observation_version:
        raise ValueError("Checkpoint observation version does not match validation environment")
    terminated = bool(info.get("terminated", False))
    truncated = False
    total_reward = 0.0
    while not (terminated or truncated):
        mask = np.asarray(obs["action_mask"], dtype=bool)
        if not mask.any():
            if env.current_item is not None:
                raise RuntimeError("Empty action mask with active incoming item")
            obs, reward, terminated, truncated, _ = env.step(0)
            total_reward += float(reward)
            continue
        if kind == "dqn":
            action = agent.select_action(obs, explore=False)
        else:
            action = agent.act(obs, explore=False)[0]
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
    if not terminated or truncated:
        raise RuntimeError(f"Incomplete validation episode: {scenario=} {seed=}")
    return {"seed": seed, "reshuffles": int(env.get_metrics()["reshuffles"]),
            "return": total_reward, **env.get_metrics()}


def evaluate_reference(seed, scenario, items):
    env = WarehouseEnv(WarehouseConfig(num_items=items, scenario=scenario))
    obs, info = env.reset(seed=seed)
    policy = ImprovedGreedy()
    terminated = bool(info.get("terminated", False))
    truncated = False
    while not (terminated or truncated):
        mask = np.asarray(obs["action_mask"], dtype=bool)
        if not mask.any():
            if env.current_item is not None:
                raise RuntimeError("Empty action mask with active incoming item")
            obs, _, terminated, truncated, _ = env.step(0)
            continue
        action = policy.select_action(obs, mask)
        obs, _, terminated, truncated, _ = env.step(action)
    if not terminated or truncated:
        raise RuntimeError(f"Incomplete baseline validation episode: {scenario=} {seed=}")
    return int(env.get_metrics()["reshuffles"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["dqn", "ppo"], required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--scenario", choices=["A", "B", "C"], default="B")
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--items", type=int, default=40)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    validation_seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    baseline_rows = [evaluate_reference(seed, args.scenario, args.items)
                     for seed in validation_seeds]
    baseline_mean = float(np.mean(baseline_rows))
    results = []
    for checkpoint in args.checkpoints:
        rows = [evaluate_one(args.kind, checkpoint, seed, args.scenario, args.items)
                for seed in validation_seeds]
        mean_reshuffles = float(np.mean([row["reshuffles"] for row in rows]))
        results.append({"checkpoint": checkpoint, "mean_reshuffles": mean_reshuffles,
                        "mean_return": float(np.mean([row["return"] for row in rows])),
                        "episodes": len(rows), "episode_results": rows})
    results.sort(key=lambda row: (row["mean_reshuffles"], -row["mean_return"], row["checkpoint"]))
    selected = results[0]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected["checkpoint"], output)
    report = output.with_suffix(".validation.json")
    report.write_text(json.dumps({
        "kind": args.kind, "selection_metric": "mean_reshuffles",
        "validation_scenario": args.scenario,
        "validation_seeds": validation_seeds,
        "improved_greedy_mean_reshuffles": baseline_mean,
        "selected_model_minus_baseline_reshuffles": selected["mean_reshuffles"] - baseline_mean,
        "selected_checkpoint": str(output),
        "candidates": results,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"selected": str(output), "validation_report": str(report),
                      "mean_reshuffles": selected["mean_reshuffles"]}, indent=2))


if __name__ == "__main__":
    main()
