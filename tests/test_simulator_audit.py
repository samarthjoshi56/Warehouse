"""Focused simulator audit tests for the remaining formal edge cases."""

import numpy as np
import pytest

from environment import WarehouseConfig, WarehouseEnv
from environment.events import RetrievalEvent
from environment.exceptions import DuplicateItemError, InvalidActionError, ItemNotFoundError
from environment.item import Item
from environment.metrics import MetricsTracker
from environment.retrieval import RetrievalEngine
from environment.stack import Stack
from environment.temp_storage import TempStorage


@pytest.mark.parametrize(
    "override",
    [
        {"safe_temp_threshold": -1},
        {"max_feasible_dispatch_failures": 0},
        {"lookahead_window": -1},
        {"retrieval_noise_std": -0.1},
        {"retrieval_noise_std": float("nan")},
    ],
)
def test_ut21_configuration_rejects_invalid_edge_parameters(override):
    with pytest.raises(ValueError):
        WarehouseConfig(**override)


def test_ut22_duplicate_stack_push_is_atomic():
    stack = Stack(0, 0, 2)
    item = Item("DUP", 0, 5, 5)
    stack.push(item)

    with pytest.raises(DuplicateItemError):
        stack.push(item)

    assert [stored.id for stored in stack.items] == ["DUP"]
    assert stack.height == 1
    assert stack.free_slots == 1
    stack.assert_invariant()


def test_ut23_remove_above_returns_items_in_lifo_order():
    stack = Stack(0, 0, 4)
    items = [Item(f"I{i}", 0, 10 + i, 10 + i) for i in range(4)]
    for item in items:
        stack.push(item)

    removed = stack.remove_above(1)

    assert [item.id for item in removed] == ["I3", "I2"]
    assert [item.id for item in stack.items] == ["I0", "I1"]
    assert stack.top.id == "I1"


def test_ut24_retrieval_of_unknown_item_does_not_change_storage():
    stacks = [Stack(0, 0, 2)]
    temp = TempStorage(2)
    metrics = MetricsTracker()
    engine = RetrievalEngine(stacks, temp, metrics)
    stored = Item("STORED", 0, 5, 5)
    stacks[0].push(stored)
    missing = Item("MISSING", 0, 5, 5)

    with pytest.raises(ItemNotFoundError):
        engine.retrieve(missing, now=5)

    assert [item.id for item in stacks[0].items] == ["STORED"]
    assert temp.count == 0
    assert metrics.data.retrieved == 0
    assert metrics.data.reshuffles == 0


@pytest.mark.parametrize("scenario", ["A", "B", "C"])
@pytest.mark.parametrize("observation_version", [1, 2])
def test_ut25_observation_schema_contains_valid_values(scenario, observation_version):
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=3,
            stack_height=2,
            temp_capacity=2,
            num_items=5,
            num_groups=2,
            scenario=scenario,
            observation_version=observation_version,
        )
    )
    observation, _ = env.reset(seed=812)

    assert env.observation_space.contains(observation)
    for value in observation.values():
        assert np.isfinite(value).all()


def test_it08_same_time_retrievals_use_priority_then_item_id_order():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=3,
            stack_height=1,
            temp_capacity=0,
            num_items=3,
            min_dwell_time=50,
            max_dwell_time=50,
        )
    )
    env.reset(seed=91)
    items = list(env.items.values())
    priorities = [2, 1, 1]

    for index, (item, priority) in enumerate(zip(items, priorities)):
        item.priority = priority
        env.stacks[index].push(item)

    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    env._retrieval_events = [
        RetrievalEvent(10, item.id, item.priority) for item in items
    ]
    env._deferred = {}
    env.sim_time = 10

    env._process_due_retrievals()

    retrieved_order = [
        event.item_id
        for event in env.recorder.events
        if event.event_type == "item_retrieved"
    ]
    assert retrieved_order == ["ITEM_002", "ITEM_003", "ITEM_001"]
    assert all(item.status == "retrieved" for item in items)
    assert env.temp_storage.count == 0
    env._assert_conservation()


def test_ec01_pending_retrieval_is_deferred_then_retried_after_placement():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1,
            stack_height=1,
            temp_capacity=0,
            num_items=1,
            min_dwell_time=20,
            max_dwell_time=20,
        )
    )
    env.reset(seed=12)
    item = env.current_item
    env.sim_time = 20
    env._retrieval_events = [RetrievalEvent(10, item.id, item.priority)]

    env._process_due_retrievals()
    assert item.id in env._deferred
    assert item.status == "pending"

    env.stacks[0].push(item)
    env.current_item = None
    env._process_due_retrievals()

    assert item.status == "retrieved"
    assert item.id not in env._deferred
    assert not env._retrieval_events
    env._assert_conservation()


def test_ec02_zero_temp_capacity_advances_to_future_top_item_retrieval():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1,
            stack_height=2,
            temp_capacity=0,
            num_items=2,
            arrival_interval=1,
            min_dwell_time=3,
            max_dwell_time=3,
            max_episode_steps=100,
        )
    )
    observation, _ = env.reset(seed=5)

    observation, _, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated
    assert observation["action_mask"].tolist() == [1]

    _, _, terminated, truncated, _ = env.step(0)

    assert terminated and not truncated
    assert env.get_metrics()["retrieved"] == 2
    assert env.get_metrics()["failed"] == 0
    assert env.temp_storage.count == 0
    assert all(item.status == "retrieved" for item in env.items.values())
    env._assert_conservation()


def test_ec03_true_retrieval_deadlock_terminates_without_losing_items():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1,
            stack_height=2,
            temp_capacity=0,
            num_items=2,
            min_dwell_time=20,
            max_dwell_time=20,
        )
    )
    env.reset(seed=18)
    items = list(env.items.values())
    for item in items:
        env.stacks[0].push(item)

    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    # The only scheduled target is buried. No later retrieval can release its blocker.
    env._retrieval_events = [RetrievalEvent(1, items[0].id, items[0].priority)]
    env._deferred = {}
    env.sim_time = 1

    env._prepare_next_arrival()

    assert env._terminated
    assert not env._retrieval_events
    assert all(item.status == "stored" for item in items)
    assert env.get_metrics()["retrieved"] == 0
    env._assert_conservation()


def test_ec04_temp_pressure_uses_tier_three_compatible_restore():
    stack = Stack(0, 0, 3)
    temp = TempStorage(2)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics, safe_temp_threshold=0)
    earlier = Item("EARLIER", 0, 10, 10, priority=1)
    later = Item("LATER", 0, 20, 20, priority=1)
    stack.push(earlier)
    temp.add(later)

    restored = engine.restore(now=20)

    assert restored == 1
    assert temp.count == 0
    assert [item.id for item in stack.items] == ["EARLIER", "LATER"]
    assert later.location == 0
    assert later.status == "stored"


def test_ec05_item_without_compatible_restore_stack_stays_in_temp():
    stack = Stack(0, 0, 2)
    temp = TempStorage(2)
    engine = RetrievalEngine([stack], temp, MetricsTracker(), safe_temp_threshold=0)
    incompatible = Item("GROUP_1", 0, 20, 20, compatible_groups=frozenset({1}))
    temp.add(incompatible)

    restored = engine.restore(now=20)

    assert restored == 0
    assert temp.get("GROUP_1") is incompatible
    assert incompatible.location == "temp"
    assert incompatible.status == "in_temp"


def test_ec06_invalid_action_changes_no_physical_state():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=2,
            stack_height=2,
            temp_capacity=1,
            num_items=2,
            min_dwell_time=20,
            max_dwell_time=20,
        )
    )
    env.reset(seed=21)
    current_item = env.current_item
    before_stacks = [[item.id for item in stack.items] for stack in env.stacks]
    before_time = env.sim_time

    with pytest.raises(InvalidActionError):
        env.step(99)

    assert env.current_item is current_item
    assert [[item.id for item in stack.items] for stack in env.stacks] == before_stacks
    assert env.sim_time == before_time
    assert env.get_metrics()["invalid_actions"] == 1
    env._assert_conservation()


def test_ec07_step_after_terminal_episode_is_rejected():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1,
            stack_height=1,
            temp_capacity=0,
            num_items=1,
            min_dwell_time=1,
            max_dwell_time=1,
        )
    )
    observation, _ = env.reset(seed=3)
    observation, _, terminated, truncated, _ = env.step(0)

    assert terminated and not truncated
    with pytest.raises(RuntimeError, match="Episode is terminated"):
        env.step(0)


def test_ec08_reset_with_same_seed_reproduces_schedule_and_initial_observation():
    env = WarehouseEnv(WarehouseConfig(num_items=12, scenario="B"))
    first_observation, _ = env.reset(seed=456)
    first_items = [
        (item.id, item.arrival_time, item.expected_retrieval_time,
         item.actual_retrieval_time, item.priority)
        for item in env.items.values()
    ]

    second_observation, _ = env.reset(seed=456)
    second_items = [
        (item.id, item.arrival_time, item.expected_retrieval_time,
         item.actual_retrieval_time, item.priority)
        for item in env.items.values()
    ]

    assert first_items == second_items
    assert first_observation.keys() == second_observation.keys()
    for key in first_observation:
        np.testing.assert_array_equal(first_observation[key], second_observation[key])
