import pytest

from visualization.renderer_2d import render_recording_frame, render_snapshot_svg


def test_2d_renderer_draws_stacks_temp_and_incoming_item():
    snapshot = {
        "sim_time": 12,
        "stacks": [
            [{"id": "ITEM_001", "priority": 3, "expected_retrieval_time": 20}],
            [],
        ],
        "temp_storage": [{"id": "ITEM_002", "priority": 1, "expected_retrieval_time": None}],
        "incoming_item": {"id": "ITEM_003"},
    }

    svg = render_snapshot_svg(snapshot)

    assert svg.startswith('<svg ')
    assert "Warehouse" in svg
    assert "Stack 0" in svg
    assert "ITEM_001" in svg
    assert "ITEM_002" in svg
    assert "ITEM_003" in svg
    assert "Temporary" in svg
    assert svg.endswith("</svg>")


def test_2d_renderer_escapes_item_ids():
    snapshot = {
        "stacks": [[{"id": "<ITEM&1>", "priority": 2}]],
        "temp_storage": [],
        "incoming_item": None,
    }

    svg = render_snapshot_svg(snapshot)

    assert "&lt;ITEM&amp;1&gt;" in svg
    assert "<ITEM&1>" not in svg


def test_recording_frame_selects_snapshot_and_checks_bounds():
    recording = {
        "snapshots": [
            {"stacks": [], "temp_storage": [], "sim_time": 0},
            {"stacks": [[{"id": "ITEM_001"}]], "temp_storage": [], "sim_time": 1},
        ]
    }

    svg = render_recording_frame(recording, 1)
    assert "ITEM_001" in svg

    with pytest.raises(IndexError):
        render_recording_frame(recording, 2)
