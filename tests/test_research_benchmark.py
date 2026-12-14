from research_lab.benchmark import bootstrap_mean_ci, run_episode
from research_lab.manifest import config_sha256
from environment.config import WarehouseConfig


def test_config_hash_is_independent_of_mapping_order():
    assert config_sha256({"a": 1, "b": 2}) == config_sha256({"b": 2, "a": 1})


def test_bootstrap_interval_contains_constant_sample():
    low, high = bootstrap_mean_ci([4.0, 4.0, 4.0], seed=7, samples=100)
    assert low == 4.0
    assert high == 4.0


def test_improved_greedy_benchmark_episode_completes():
    result = run_episode(
        "Improved Greedy",
        WarehouseConfig(num_items=10, scenario="B"),
        seed=123,
    )
    assert result["completed"] is True
    assert result["truncated"] is False
    assert result["retrieved"] == 10
    assert result["failed"] == 0
    assert result["unplaced"] == 0
    assert result["reshuffles"] >= 0
    assert result["episode_wall_seconds"] >= 0


class ConstantScoreModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, features):
        import numpy as np
        return np.full(features.shape[0], self.value, dtype=np.float32)


def test_hybrid_policy_rolls_out_only_top_k_ranked_actions():
    import numpy as np
    from agents.hybrid_counterfactual import HybridScoreRollout
    from environment.warehouse import WarehouseEnv

    env = WarehouseEnv(WarehouseConfig(num_items=10, scenario="B"))
    observation, _ = env.reset(seed=321)
    valid = np.flatnonzero(observation["action_mask"])
    models = {action: ConstantScoreModel(action) for action in range(env.action_space.n)}
    policy = HybridScoreRollout(
        models,
        top_k=1,
        rollout_placements=3,
        training_metadata={"rollout_depth": 3},
    )

    action = policy.select_action(observation, observation["action_mask"], env=env)

    assert action == int(valid.min())
    assert policy.evaluations == 1
    assert policy.last_fallback_reason is None


def test_hybrid_policy_falls_back_when_a_legal_action_has_no_model():
    import numpy as np
    from agents.hybrid_counterfactual import HybridScoreRollout
    from environment.warehouse import WarehouseEnv

    env = WarehouseEnv(WarehouseConfig(num_items=10, scenario="B"))
    observation, _ = env.reset(seed=654)
    valid = np.flatnonzero(observation["action_mask"])
    models = {
        int(action): ConstantScoreModel(action)
        for action in valid[:-1]
    }
    policy = HybridScoreRollout(
        models,
        top_k=1,
        rollout_placements=2,
        training_metadata={"rollout_depth": 2},
    )

    action = policy.select_action(observation, observation["action_mask"], env=env)

    assert action in valid
    assert policy.evaluations == len(valid)
    assert policy.last_fallback_reason == "missing_or_invalid_action_model"


def test_hybrid_policy_rejects_rollout_horizon_mismatch():
    import pytest
    from agents.hybrid_counterfactual import HybridScoreRollout

    with pytest.raises(ValueError, match="Rollout horizon mismatch"):
        HybridScoreRollout(
            {},
            top_k=1,
            rollout_placements=12,
            training_metadata={"rollout_depth": 1000},
        )


def test_comparison_html_embeds_two_valid_recordings():
    from visualization.comparison import render_comparison_html

    recording = {
        "snapshots": [{"sim_time": 0, "stacks": [], "temp_storage": []}],
        "events": [],
    }
    document = render_comparison_html(
        recording,
        recording,
        label_a="Improved Greedy",
        label_b="DQN",
    )

    assert "Warehouse Algorithm Arena" in document
    assert 'id="policy-a"' in document
    assert 'id="policy-b"' in document
    assert "Improved Greedy" in document
    assert "DQN" in document
    assert "warehouse-recording" in document


def test_algorithm_arena_runs_both_policies_on_identical_configuration(monkeypatch):
    import json
    from pathlib import Path
    import app as warehouse_app

    calls = []

    def fake_run_demo_live(policy_name, scenario, num_items, seed, num_stacks=10, stack_height=5, temp_capacity=10):
        calls.append((policy_name, scenario, num_items, seed, num_stacks, stack_height, temp_capacity))
        recording = {
            "snapshots": [{"sim_time": 0, "stacks": [], "temp_storage": []}],
            "events": [],
        }
        metrics = {
            "reshuffles": 1 if policy_name == "Policy A" else 2,
            "retrieved": 10,
            "failed": 0,
            "unplaced": 0,
            "total_retrieval_delay": 0,
            "episode_return": -1,
            "agent_decisions": 10,
        }
        yield None, metrics, json.dumps(recording), None

    monkeypatch.setattr(warehouse_app, "run_demo_live", fake_run_demo_live)
    report, report_path = warehouse_app.run_algorithm_comparison(
        "Policy A", "Policy B", "B", 10, 42, 4, 3, 2
    )

    assert calls == [
        ("Policy A", "B", 10, 42, 4, 3, 2),
        ("Policy B", "B", 10, 42, 4, 3, 2),
    ]
    assert "B − A" in report
    assert "| Reshuffles | 1 | 2 | 1.000 |" in report
    html_report = Path(report_path).read_text(encoding="utf-8")
    assert html_report.count("<iframe") == 2
    assert "warehouse-recording" in html_report


def test_summary_computes_paired_differences_against_improved_greedy():
    from research_lab.benchmark import summarize

    common = {
        "scenario": "B",
        "seed": 5000,
        "retrieved": 10,
        "failed": 0,
        "unplaced": 0,
        "total_retrieval_delay": 0,
        "episode_return": 0,
        "episode_wall_seconds": 1,
        "decision_latency_mean_ms": 1,
        "decision_latency_p95_ms": 1,
    }
    rows = [
        {**common, "policy": "Improved Greedy", "reshuffles": 5, "reshuffles_per_retrieved_item": 0.5},
        {**common, "policy": "Random", "reshuffles": 7, "reshuffles_per_retrieved_item": 0.7},
    ]

    summary, paired = summarize(rows)
    reshuffle_delta = next(
        row for row in paired
        if row["policy"] == "Random" and row["metric"] == "reshuffles"
    )

    assert len(summary) == 2 * 12
    assert reshuffle_delta["paired_episodes"] == 1
    assert reshuffle_delta["mean_difference"] == 2.0
    assert reshuffle_delta["ci95_difference_low"] == 2.0
    assert reshuffle_delta["ci95_difference_high"] == 2.0


def test_benchmark_writes_manifest_raw_results_and_paired_summary(tmp_path):
    import csv
    import json
    from research_lab.benchmark import build_parser, run_benchmark

    args = build_parser().parse_args([
        "--scenarios", "B",
        "--seeds", "1",
        "--seed-start", "9001",
        "--items", "10",
        "--output-dir", str(tmp_path),
    ])
    run_dir = run_benchmark(args)

    with (run_dir / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (run_dir / "episode_results.csv").open(newline="", encoding="utf-8") as handle:
        episode_rows = list(csv.DictReader(handle))
    with (run_dir / "paired_differences.csv").open(newline="", encoding="utf-8") as handle:
        paired_rows = list(csv.DictReader(handle))

    assert manifest["status"] == "completed"
    assert manifest["config"]["seeds"] == [9001]
    assert manifest["total_wall_seconds"] >= 0
    assert len(episode_rows) == 5
    assert len(paired_rows) == 4 * 12
    assert all(row["completed"] == "True" for row in episode_rows)
