from pathlib import Path

from app import POLICY_NAMES, run_demo, run_demo_live


def test_gradio_demo_runs_baseline_episode():
    state, metrics, playback_path = run_demo("Improved Greedy", "C", 10, 123)
    playback_file = Path(playback_path)
    assert playback_file.exists()
    playback_html = playback_file.read_text(encoding="utf-8")
    assert "three.module.js" in playback_html
    assert "ITEM_001" in playback_html
    playback_file.unlink()
    assert state.startswith("Warehouse time=")
    assert metrics["retrieved"] == 10
    assert metrics["failed"] == 0
    assert dashboard["system"]["warehouse_simulator"] == "Completed"
    assert dashboard["system"]["agent_mode"] == "Heuristic policy"
    assert dashboard["latest_decision"]["decision_count"] > 0
    assert metrics["unplaced"] == 0


def test_dqn_is_listed_only_when_checkpoint_exists():
    from app import CHECKPOINT
    assert ("Trained DQN" in POLICY_NAMES) == CHECKPOINT.exists()



def test_gradio_demo_handles_100_item_episode_and_exports_replay():
    playback_path = None
    try:
        state, metrics, playback_path = run_demo("Improved Greedy", "C", 100, 2026)
        playback_file = Path(playback_path)
        assert playback_file.exists()
        html = playback_file.read_text(encoding="utf-8")
        assert "ITEM_100" in html
        assert len(html) < 20 * 1024 * 1024
        assert metrics["retrieved"] == 100
        assert metrics["failed"] == 0
        assert metrics["unplaced"] == 0
        assert state.startswith("Warehouse time=")
    finally:
        if playback_path:
            Path(playback_path).unlink(missing_ok=True)



def test_live_demo_supports_custom_warehouse_dimensions():
    latest = None
    for latest in run_demo_live(
        "Improved Greedy", "C", 10, 123,
        num_stacks=6, stack_height=4, temp_capacity=8,
    ):
        pass
    assert latest is not None
    state, metrics, recording_json, dashboard = latest
    import json
    recording = json.loads(recording_json)
    initial = recording["snapshots"][0]
    final = recording["snapshots"][-1]
    assert len(initial["stacks"]) == 6
    assert initial["stack_capacity"] == 4
    assert initial["temp_capacity"] == 8
    assert len(final["stacks"]) == 6
    assert metrics["retrieved"] == 10
    assert metrics["failed"] == 0
