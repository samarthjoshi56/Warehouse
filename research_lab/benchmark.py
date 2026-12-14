"""Run reproducible paired-seed benchmarks for warehouse placement policies."""
from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
import uuid

import numpy as np

from agents.counterfactual import CounterfactualGreedy
from baselines.strategies import (
    EarliestRetrievalFirst,
    FirstFit,
    GreedyMinHeight,
    ImprovedGreedy,
    RandomPlacement,
)
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv
from research_lab.manifest import build_manifest, write_manifest


BASELINE_POLICIES = (
    "Random",
    "First Fit",
    "Greedy Min Height",
    "Earliest Retrieval First",
    "Improved Greedy",
)
METRICS = (
    "reshuffles",
    "reshuffles_per_retrieved_item",
    "retrieved",
    "failed",
    "unplaced",
    "total_retrieval_delay",
    "episode_return",
    "episode_wall_seconds",
    "decision_latency_mean_ms",
    "decision_latency_p95_ms",
    "rollout_evaluations",
    "hybrid_fallback_decisions",
)


def make_policy(name: str, seed: int, rollout_depth: int, *, hybrid_models=None, top_k: int = 3):
    if name == "Random":
        return RandomPlacement(seed)
    if name == "First Fit":
        return FirstFit()
    if name == "Greedy Min Height":
        return GreedyMinHeight()
    if name == "Earliest Retrieval First":
        return EarliestRetrievalFirst()
    if name == "Improved Greedy":
        return ImprovedGreedy()
    if name == "Counterfactual":
        return CounterfactualGreedy(rollout_placements=rollout_depth)
    if name == "Hybrid Score Top-K":
        if hybrid_models is None:
            raise ValueError("Hybrid Score Top-K requires --score-model")
        from agents.hybrid_counterfactual import HybridScoreRollout
        return HybridScoreRollout(hybrid_models, top_k=top_k, rollout_placements=rollout_depth)
    raise ValueError(f"Unknown policy: {name}")


def run_episode(
    policy_name: str,
    config: WarehouseConfig,
    seed: int,
    *,
    rollout_depth: int = 12,
    hybrid_models=None,
    top_k: int = 3,
    dqn_checkpoint: str | None = None,
    ppo_checkpoint: str | None = None,
) -> dict:
    """Run one complete episode and record decision and episode latency."""
    env = WarehouseEnv(config)
    observation, reset_info = env.reset(seed=int(seed))
    if policy_name == "Trained DQN":
        if not dqn_checkpoint:
            raise ValueError("Trained DQN requires --dqn-checkpoint")
        from agents.dqn import DQNAgent, DQNConfig, flatten_observation
        policy = DQNAgent(flatten_observation(observation).size, env.action_space.n, DQNConfig())
        checkpoint_metadata = policy.load(dqn_checkpoint)
        checkpoint_version = int(checkpoint_metadata.get("observation_version", 1))
        if checkpoint_version != config.observation_version:
            raise ValueError(
                "DQN checkpoint observation version mismatch: "
                f"expected {config.observation_version}, found {checkpoint_version}"
            )
    elif policy_name == "Masked PPO":
        if not ppo_checkpoint:
            raise ValueError("Masked PPO requires --ppo-checkpoint")
        from agents.dqn import flatten_observation
        from agents.ppo import MaskedPPOAgent, PPOConfig
        policy = MaskedPPOAgent(flatten_observation(observation).size, env.action_space.n, PPOConfig())
        checkpoint_metadata = policy.load(ppo_checkpoint)
        checkpoint_version = int(checkpoint_metadata.get("observation_version", 1))
        if checkpoint_version != config.observation_version:
            raise ValueError(
                "PPO checkpoint observation version mismatch: "
                f"expected {config.observation_version}, found {checkpoint_version}"
            )
    else:
        policy = make_policy(
            policy_name, int(seed), rollout_depth,
            hybrid_models=hybrid_models, top_k=top_k
        )
    terminated = bool(reset_info.get("terminated", False))
    truncated = False
    total_reward = 0.0
    decisions = 0
    decision_latencies_ms: list[float] = []
    rollout_evaluations = 0
    hybrid_fallback_decisions = 0
    episode_started = time.perf_counter()

    while not (terminated or truncated):
        mask = np.asarray(observation["action_mask"], dtype=bool)
        if not mask.any():
            # The simulator should only expose an empty mask when it has no
            # placement decision. A live incoming item with no legal action
            # is an integrity failure, not a reason to silently stop.
            if env.current_item is not None:
                raise RuntimeError(
                    f"Empty action mask with active item {env.current_item.id}"
                )
            observation, reward, terminated, truncated, _ = env.step(0)
            total_reward += float(reward)
            continue

        decision_started = time.perf_counter()
        if policy_name == "Counterfactual":
            rollout_evaluations += int(mask.sum())
            action = policy.select_action(observation, mask, env=env)
        elif policy_name == "Hybrid Score Top-K":
            previous_evaluations = policy.evaluations
            action = policy.select_action(observation, mask, env=env)
            rollout_evaluations += policy.evaluations - previous_evaluations
            if policy.last_fallback_reason is not None:
                hybrid_fallback_decisions += 1
        elif policy_name == "Trained DQN":
            action = policy.select_action(observation, explore=False)
        elif policy_name == "Masked PPO":
            action = policy.act(observation, explore=False)[0]
        else:
            action = policy.select_action(observation, mask)
        decision_latencies_ms.append((time.perf_counter() - decision_started) * 1000.0)

        observation, reward, terminated, truncated, _ = env.step(int(action))
        total_reward += float(reward)
        decisions += 1

    wall_seconds = time.perf_counter() - episode_started
    metrics = env.get_metrics()
    latency_array = np.asarray(decision_latencies_ms, dtype=np.float64)
    return {
        "policy": policy_name,
        "scenario": config.scenario,
        "seed": int(seed),
        "num_items": config.num_items,
        "num_stacks": config.num_stacks,
        "stack_height": config.stack_height,
        "temp_capacity": config.temp_capacity,
        "completed": bool(terminated and not truncated),
        "truncated": bool(truncated),
        "decisions": decisions,
        "episode_return": float(total_reward),
        "episode_wall_seconds": float(wall_seconds),
        "decision_latency_mean_ms": float(latency_array.mean()) if latency_array.size else 0.0,
        "decision_latency_p95_ms": float(np.percentile(latency_array, 95)) if latency_array.size else 0.0,
        "rollout_evaluations": int(rollout_evaluations),
        "hybrid_fallback_decisions": int(hybrid_fallback_decisions),
        **metrics,
    }


def bootstrap_mean_ci(values, *, seed: int, samples: int = 10000) -> tuple[float, float]:
    """Percentile bootstrap interval for a sample mean."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot bootstrap an empty sample")
    if array.size == 1:
        value = float(array[0])
        return value, value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(samples, array.size))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Build descriptive summaries and paired deltas against Improved Greedy."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["policy"]), []).append(row)

    summary: list[dict] = []
    for (scenario, policy), group in sorted(grouped.items()):
        for metric_index, metric in enumerate(METRICS):
            values = [float(row.get(metric, 0.0) or 0.0) for row in group]
            low, high = bootstrap_mean_ci(
                values,
                seed=20261215 + metric_index + sum(ord(ch) for ch in scenario + policy),
            )
            summary.append({
                "scenario": scenario,
                "policy": policy,
                "metric": metric,
                "episodes": len(values),
                "mean": float(statistics.fmean(values)),
                "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
                "median": float(statistics.median(values)),
                "ci95_mean_low": low,
                "ci95_mean_high": high,
            })

    by_key = {(row["scenario"], row["policy"], int(row["seed"])): row for row in rows}
    paired: list[dict] = []
    scenarios = sorted({row["scenario"] for row in rows})
    policies = sorted({row["policy"] for row in rows if row["policy"] != "Improved Greedy"})
    for scenario in scenarios:
        for policy in policies:
            common_seeds = sorted(
                seed for (sc, name, seed) in by_key
                if sc == scenario
                and name == policy
                and (scenario, "Improved Greedy", seed) in by_key
            )
            for metric_index, metric in enumerate(METRICS):
                differences = [
                    float(by_key[(scenario, policy, seed)].get(metric, 0.0) or 0.0)
                    - float(by_key[(scenario, "Improved Greedy", seed)].get(metric, 0.0) or 0.0)
                    for seed in common_seeds
                ]
                if not differences:
                    continue
                low, high = bootstrap_mean_ci(
                    differences,
                    seed=20261215 + metric_index + sum(ord(ch) for ch in scenario + policy),
                )
                paired.append({
                    "scenario": scenario,
                    "policy": policy,
                    "reference": "Improved Greedy",
                    "metric": metric,
                    "paired_episodes": len(differences),
                    "mean_difference": float(statistics.fmean(differences)),
                    "ci95_difference_low": low,
                    "ci95_difference_high": high,
                })
    return summary, paired


def paired_primary_tests(rows: list[dict]) -> list[dict]:
    """Run predeclared two-sided Wilcoxon tests for reshuffles vs Improved Greedy.

    Bonferroni correction is applied across policy comparisons within each
    scenario. Exact ties across every paired episode produce p=1.0.
    """
    from scipy.stats import wilcoxon

    by_key = {
        (row["scenario"], row["policy"], int(row["seed"])): row
        for row in rows
    }
    scenarios = sorted({row["scenario"] for row in rows})
    policies = sorted({
        row["policy"] for row in rows
        if row["policy"] != "Improved Greedy"
    })
    output: list[dict] = []

    for scenario in scenarios:
        comparisons: list[dict] = []
        for policy in policies:
            common_seeds = sorted(
                seed for (sc, name, seed) in by_key
                if sc == scenario
                and name == policy
                and (scenario, "Improved Greedy", seed) in by_key
            )
            differences = [
                float(by_key[(scenario, policy, seed)]["reshuffles"])
                - float(by_key[(scenario, "Improved Greedy", seed)]["reshuffles"])
                for seed in common_seeds
            ]
            if len(differences) < 2:
                p_value = None
            elif all(value == 0.0 for value in differences):
                p_value = 1.0
            else:
                p_value = float(wilcoxon(
                    differences,
                    zero_method="wilcox",
                    alternative="two-sided",
                ).pvalue)
            comparisons.append({
                "scenario": scenario,
                "policy": policy,
                "reference": "Improved Greedy",
                "metric": "reshuffles",
                "test": "two-sided Wilcoxon signed-rank",
                "paired_episodes": len(differences),
                "mean_difference": float(statistics.fmean(differences)) if differences else None,
                "median_difference": float(statistics.median(differences)) if differences else None,
                "p_value": p_value,
            })

        correction_count = sum(row["p_value"] is not None for row in comparisons)
        for row in comparisons:
            p_value = row["p_value"]
            row["bonferroni_p_value"] = (
                min(1.0, p_value * correction_count)
                if p_value is not None and correction_count
                else None
            )
            row["significant_0_05"] = (
                row["bonferroni_p_value"] < 0.05
                if row["bonferroni_p_value"] is not None
                else None
            )
            output.append(row)
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args: argparse.Namespace) -> Path:
    benchmark_started = time.perf_counter()
    if args.seeds < 1 or args.items < 1 or args.rollout_depth < 1:
        raise ValueError("seeds, items, and rollout depth must be positive")
    scenarios = list(dict.fromkeys(args.scenarios.upper()))
    stack_groups = tuple(int(value.strip()) for value in args.stack_groups.split(",") if value.strip()) if args.stack_groups else ()
    if stack_groups and len(stack_groups) != args.stacks:
        raise ValueError("--stack-groups must contain one group ID per stack")
    if not scenarios or any(scenario not in {"A", "B", "C"} for scenario in scenarios):
        raise ValueError("scenarios must contain one or more of A, B, or C")

    policies = list(BASELINE_POLICIES)
    if args.include_counterfactual:
        policies.append("Counterfactual")
    hybrid_models = None
    score_model_sha256 = None
    dqn_checkpoint_sha256 = None
    ppo_checkpoint_sha256 = None
    if args.dqn_checkpoint:
        dqn_path = Path(args.dqn_checkpoint)
        if not dqn_path.is_file():
            raise FileNotFoundError(f"DQN checkpoint not found: {dqn_path}")
        dqn_checkpoint_sha256 = hashlib.sha256(dqn_path.read_bytes()).hexdigest()
        policies.append("Trained DQN")
    if args.ppo_checkpoint:
        ppo_path = Path(args.ppo_checkpoint)
        if not ppo_path.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {ppo_path}")
        ppo_checkpoint_sha256 = hashlib.sha256(ppo_path.read_bytes()).hexdigest()
        policies.append("Masked PPO")
    if args.score_model:
        score_model_path = Path(args.score_model)
        if not score_model_path.is_file():
            raise FileNotFoundError(f"Score-model checkpoint not found: {score_model_path}")
        score_model_sha256 = hashlib.sha256(score_model_path.read_bytes()).hexdigest()
        from agents.hybrid_counterfactual import HybridScoreRollout
        hybrid_template = HybridScoreRollout.from_checkpoint(
            args.score_model,
            top_k=args.top_k,
            rollout_placements=args.rollout_depth,
        )
        hybrid_models = hybrid_template.models
        policies.append("Hybrid Score Top-K")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    config_data = {
        "scenarios": scenarios,
        "seeds": seeds,
        "items": args.items,
        "num_stacks": args.stacks,
        "stack_height": args.stack_height,
        "temp_capacity": args.temp_capacity,
        "observation_version": args.observation_version,
        "num_groups": args.num_groups,
        "stack_groups": list(stack_groups),
        "policies": policies,
        "include_counterfactual": args.include_counterfactual,
        "rollout_depth": args.rollout_depth,
        "top_k": args.top_k,
        "score_model_path": args.score_model,
        "score_model_sha256": score_model_sha256,
        "dqn_checkpoint_path": args.dqn_checkpoint,
        "dqn_checkpoint_sha256": dqn_checkpoint_sha256,
        "ppo_checkpoint_path": args.ppo_checkpoint,
        "ppo_checkpoint_sha256": ppo_checkpoint_sha256,
        "paired_reference": "Improved Greedy",
        "bootstrap_samples": 10000,
    }
    manifest = build_manifest(run_id, config_data)
    manifest_path = run_dir / "manifest.json"
    write_manifest(manifest_path, manifest)

    rows: list[dict] = []
    try:
        for scenario in scenarios:
            config = WarehouseConfig(
                num_items=args.items,
                num_stacks=args.stacks,
                stack_height=args.stack_height,
                temp_capacity=args.temp_capacity,
                scenario=scenario,
                observation_version=args.observation_version,
                num_groups=args.num_groups,
                stack_groups=stack_groups,
            )
            for seed in seeds:
                for policy_name in policies:
                    result = run_episode(
                        policy_name,
                        config,
                        seed,
                        rollout_depth=args.rollout_depth,
                        hybrid_models=hybrid_models,
                        top_k=args.top_k,
                        dqn_checkpoint=args.dqn_checkpoint,
                        ppo_checkpoint=args.ppo_checkpoint,
                    )
                    if not result["completed"]:
                        raise RuntimeError(
                            f"Incomplete episode: scenario={scenario}, seed={seed}, "
                            f"policy={policy_name}, truncated={result['truncated']}"
                        )
                    rows.append(result)

        summary, paired = summarize(rows)
        raw_path = run_dir / "episode_results.csv"
        summary_path = run_dir / "summary.csv"
        paired_path = run_dir / "paired_differences.csv"
        tests_path = run_dir / "paired_tests.csv"
        paired_tests = paired_primary_tests(rows)
        write_csv(raw_path, rows)
        write_csv(summary_path, summary)
        write_csv(paired_path, paired)
        write_csv(tests_path, paired_tests)

        manifest["status"] = "completed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_wall_seconds"] = float(time.perf_counter() - benchmark_started)
        manifest["artifacts"] = {
            "episode_results": str(raw_path),
            "summary": str(summary_path),
            "paired_differences": str(paired_path),
            "paired_primary_tests": str(tests_path),
        }
        write_manifest(manifest_path, manifest)
        print(json.dumps({
            "run_id": run_id,
            "run_directory": str(run_dir),
            "episode_rows": len(rows),
            "summary_rows": len(summary),
            "paired_rows": len(paired),
            "paired_test_rows": len(paired_tests),
            "manifest": str(manifest_path),
        }, indent=2))
        return run_dir
    except Exception as error:
        manifest["status"] = "failed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_wall_seconds"] = float(time.perf_counter() - benchmark_started)
        manifest["error"] = f"{type(error).__name__}: {error}"
        if rows:
            write_csv(run_dir / "partial_episode_results.csv", rows)
        write_manifest(manifest_path, manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="ABC", help="Scenario letters, for example ABC or B")
    parser.add_argument("--seeds", type=int, default=30, help="Number of paired environment seeds")
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--items", type=int, default=40)
    parser.add_argument("--stacks", type=int, default=10)
    parser.add_argument("--stack-height", type=int, default=5)
    parser.add_argument("--temp-capacity", type=int, default=10)
    parser.add_argument("--observation-version", type=int, choices=[1, 2], default=1)
    parser.add_argument("--num-groups", type=int, default=1)
    parser.add_argument("--stack-groups", default=None, help="Optional comma-separated group ID per stack")
    parser.add_argument("--include-counterfactual", action="store_true")
    parser.add_argument("--score-model", default=None, help="Counterfactual score-regression checkpoint for the hybrid top-k policy")
    parser.add_argument("--dqn-checkpoint", default=None, help="Optional trained DQN checkpoint to include in the benchmark")
    parser.add_argument("--ppo-checkpoint", default=None, help="Optional masked PPO checkpoint to include in the benchmark")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rollout-depth", type=int, default=12)
    parser.add_argument("--output-dir", default="artifacts/research_runs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
