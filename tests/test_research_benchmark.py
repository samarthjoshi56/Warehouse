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
