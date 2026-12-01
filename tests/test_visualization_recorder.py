import pytest

from visualization.recorder import EpisodeRecorder


def test_recorder_starts_with_initial_snapshot_and_records_event():
    recorder = EpisodeRecorder()
    initial = {"stacks": [["A"]], "temp_storage": []}
    recorder.start(initial)

    after = {"stacks": [["A", "B"]], "temp_storage": []}
    event = recorder.record(
        "item_placed", 3, "B", "incoming", 0,
        {"id": "B", "priority": 2}, after,
    )

    assert event.sequence == 1
    assert event.event_type == "item_placed"
    assert len(recorder.events) == 1
    assert len(recorder.snapshots) == 2
    assert recorder.snapshots[0] == initial
    assert recorder.snapshots[1] == after


def test_recorder_copies_snapshots_and_item_metadata():
    recorder = EpisodeRecorder()
    initial = {"stacks": []}
    recorder.start(initial)
    after = {"stacks": [["A"]]}
    item = {"id": "A", "metadata": {"priority": 1}}

    recorder.record("item_placed", 0, "A", None, 0, item, after)
    after["stacks"][0].append("MUTATION")
    item["metadata"]["priority"] = 5

    assert recorder.snapshots[1] == {"stacks": [["A"]]}
    assert recorder.events[0].item["metadata"]["priority"] == 1


def test_recorder_requires_start_before_recording():
    recorder = EpisodeRecorder()
    with pytest.raises(RuntimeError, match="start"):
        recorder.record("item_placed", 0, "A", None, 0, {}, {})


@pytest.mark.parametrize("event_type", ["unknown", "", "arrival"])
def test_recorder_rejects_unsupported_event_types(event_type):
    recorder = EpisodeRecorder()
    recorder.start({})
    with pytest.raises(ValueError, match="Unsupported"):
        recorder.record(event_type, 0, "A", None, 0, {}, {})


def test_recording_document_is_json_serialisable():
    import json

    recorder = EpisodeRecorder()
    recorder.start({"stacks": []})
    recorder.record("item_failed", 2, "A", "incoming", "failed", {"id": "A"}, {"stacks": []})

    document = recorder.to_dict()
    assert document["schema_version"] == 1
    assert document["events"][0]["sequence"] == 1
    json.dumps(document)
