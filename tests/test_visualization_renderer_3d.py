import pytest

from visualization.renderer_3d import render_recording_html


def test_three_js_renderer_includes_playback_controls_and_snapshot_data():
    recording = {
        "snapshots": [
            {
                "sim_time": 0,
                "stacks": [[{"id": "ITEM_001", "priority": 4}]],
                "temp_storage": [],
                "incoming_item": None,
            },
            {
                "sim_time": 1,
                "stacks": [[]],
                "temp_storage": [],
                "incoming_item": {"id": "ITEM_002"},
            },
        ],
        "events": [
            {
                "sequence": 1,
                "event_type": "item_placed",
                "item_id": "ITEM_002",
                "source": "incoming",
                "destination": 0,
            }
        ],
    }

    html = render_recording_html(recording)

    assert "three.module.js" in html
    assert "OrbitControls" in html
    assert 'id="play"' in html
    assert 'id="frame"' in html
    assert 'id="speed"' in html
    assert "ITEM_001" in html
    assert "ITEM_002" in html
    assert "item_placed" in html
    assert "Simulation time:" in html
    assert 'id="viewMode"' in html
    assert 'id="selected"' in html
    assert 'id="capacity"' in html
    assert 'id="queue"' in html
    assert "function render2D" in html
    assert "Raycaster" in html


def test_three_js_renderer_escapes_script_termination_in_recorded_data():
    recording = {
        "snapshots": [
            {
                "sim_time": 0,
                "stacks": [[{"id": "</script><script>alert(1)</script>", "priority": 1}]],
                "temp_storage": [],
                "incoming_item": None,
            }
        ],
        "events": [],
    }

    html = render_recording_html(recording)

    assert "</script><script>alert(1)</script>" not in html
    assert "<\\/script>" in html


def test_three_js_renderer_requires_initial_snapshot():
    with pytest.raises(ValueError, match="at least one snapshot"):
        render_recording_html({"snapshots": [], "events": []})



def test_three_js_renderer_rejects_misaligned_event_and_snapshot_counts():
    recording = {
        "snapshots": [{"sim_time": 0, "stacks": [], "temp_storage": []}],
        "events": [{"sequence": 1, "event_type": "item_placed", "item_id": "A"}],
    }
    with pytest.raises(ValueError, match="one snapshot per event"):
        render_recording_html(recording)


def test_three_js_renderer_includes_interpolated_item_movement():
    recording = {
        "snapshots": [
            {"sim_time": 0, "stacks": [[{"id": "A", "priority": 2}]], "temp_storage": [], "incoming_item": None},
            {"sim_time": 1, "stacks": [[]], "temp_storage": [{"id": "A", "priority": 2}], "incoming_item": None},
        ],
        "events": [
            {"sequence": 1, "event_type": "blocker_moved_to_temp", "item_id": "A",
             "source": 0, "destination": "temp", "item": {"id": "A", "priority": 2}}
        ],
    }
    html = render_recording_html(recording)
    assert "function itemPosition" in html
    assert "function animateTransition" in html
    assert "lerpVectors" in html
    assert "blocker_moved_to_temp" in html
