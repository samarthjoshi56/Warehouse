import numpy as np

from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv


def _place_current(env, stack_index=0):
    observation, reward, terminated, truncated, info = env.step(stack_index)
    return terminated, truncated


def test_environment_records_placement_and_retrieval_transitions():
    config = WarehouseConfig(
        num_stacks=2,
        stack_height=2,
        temp_capacity=2,
        num_items=1,
        min_dwell_time=1,
        max_dwell_time=1,
        seed=7,
    )
    env = WarehouseEnv(config)
    env.reset(seed=7)

    assert len(env.recorder.snapshots) == 1
    _place_current(env, 0)

    events = env.recorder.events
    assert [event.event_type for event in events] == [
        "item_placed",
        "item_retrieved",
    ]
    assert events[0].source == "incoming"
    assert events[0].destination == 0
    assert events[1].source == 0
    assert events[1].destination == "retrieved"
    assert len(env.recorder.snapshots) == len(events) + 1
    assert env.recorder.snapshots[-1]["items"]["ITEM_001"]["status"] == "retrieved"


def test_environment_records_blocker_movement_and_restoration():
    config = WarehouseConfig(
        num_stacks=1,
        stack_height=3,
        temp_capacity=2,
        num_items=2,
        arrival_interval=1,
        min_dwell_time=2,
        max_dwell_time=2,
        seed=11,
    )
    env = WarehouseEnv(config)
    env.reset(seed=11)

    _place_current(env, 0)
    _place_current(env, 0)

    event_types = [event.event_type for event in env.recorder.events]
    assert event_types == [
        "item_placed",
        "item_placed",
        "blocker_moved_to_temp",
        "item_retrieved",
        "item_restored_to_stack",
        "item_retrieved",
    ]

    blocker_event = env.recorder.events[2]
    assert blocker_event.item_id == "ITEM_002"
    assert blocker_event.source == 0
    assert blocker_event.destination == "temp"

    restore_event = env.recorder.events[4]
    assert restore_event.item_id == "ITEM_002"
    assert restore_event.source == "temp"
    assert restore_event.destination == 0

    assert len(env.recorder.snapshots) == len(env.recorder.events) + 1
    assert env.recorder.snapshots[-1]["items"]["ITEM_002"]["status"] == "retrieved"



def test_initial_and_placement_snapshots_do_not_duplicate_incoming_item():
    config = WarehouseConfig(
        num_stacks=2,
        stack_height=2,
        temp_capacity=2,
        num_items=2,
        min_dwell_time=10,
        max_dwell_time=10,
        seed=17,
    )
    env = WarehouseEnv(config)
    env.reset(seed=17)

    initial = env.recorder.snapshots[0]
    assert initial["incoming_item"]["id"] == env.current_item.id
    assert initial["stack_capacity"] == config.stack_height
    assert initial["temp_capacity"] == config.temp_capacity
    assert isinstance(initial["retrieval_queue"], list)
    assert initial["retrieval_queue"][0]["item_id"] == "ITEM_001"

    _place_current(env, 0)
    after_placement = env.recorder.snapshots[1]
    assert after_placement["incoming_item"] is None
    assert any(
        item["id"] == initial["incoming_item"]["id"]
        for stack in after_placement["stacks"]
        for item in stack
    )



def test_environment_records_failed_incompatible_arrival():
    config = WarehouseConfig(
        num_stacks=1,
        stack_height=2,
        temp_capacity=1,
        num_items=1,
        num_groups=2,
        stack_groups=(0,),
        min_dwell_time=1,
        max_dwell_time=1,
        seed=0,
    )
    env = WarehouseEnv(config)
    # Force the no-compatible-stack path. Do not depend on the generated item group.
    env._mask_for = lambda item: np.zeros(config.num_stacks, dtype=np.int8)
    observation, reset_info = env.reset(seed=0)

    assert reset_info["terminated"] is True
    assert env.current_item is None
    assert [event.event_type for event in env.recorder.events] == ["item_failed"]
    event = env.recorder.events[0]
    assert event.item_id == "ITEM_001"
    assert event.source == "incoming"
    assert event.destination == "failed"
    assert len(env.recorder.snapshots) == 2
    assert env.recorder.snapshots[-1]["items"]["ITEM_001"]["status"] == "failed"
