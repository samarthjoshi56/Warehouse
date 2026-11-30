from pathlib import Path

from app import POLICY_NAMES, run_demo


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
