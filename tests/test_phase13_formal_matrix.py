"""Executable coverage for the Phase 1.3 38-case simulator test matrix.

UT-16..UT-20 and IT-07 remain in tests/test_spec_regressions.py.
This module implements the remaining formal cases against the current API.
"""

import numpy as np
import pytest

from baselines import EarliestRetrievalFirst, ImprovedGreedy
from environment import WarehouseConfig, WarehouseEnv
from environment.events import ArrivalEvent, RetrievalEvent
from environment.exceptions import (
    CapacityError,
    DuplicateItemError,
    InsufficientTemporaryStorageError,
    InvalidActionError,
    ItemNotFoundError,
)
from environment.item import Item
from environment.metrics import MetricsTracker
from environment.retrieval import RetrievalEngine
from environment.stack import Stack
from environment.temp_storage import TempStorage


def test_ut01_empty_warehouse_has_empty_stacks_and_temp_storage():
    env = WarehouseEnv(WarehouseConfig(num_stacks=3, stack_height=2, temp_capacity=2, num_items=1))
    env.reset(seed=1)
    assert [stack.height for stack in env.stacks] == [0, 0, 0]
    assert env.temp_storage.count == 0
    assert all(not stack.items for stack in env.stacks)


def test_ut02_full_warehouse_has_no_valid_action():
    env = WarehouseEnv(WarehouseConfig(num_stacks=1, stack_height=5, temp_capacity=0, num_items=5))
    env.reset(seed=2)
    for item in env.items.values():
        env.stacks[0].push(item)
    env.current_item = None
    assert env.stacks[0].height == 5
    assert env.action_masks().sum() == 0
    env._assert_conservation()


def test_ut03_valid_placement_updates_stack_and_item_status():
    env = WarehouseEnv(WarehouseConfig(num_stacks=2, stack_height=2, temp_capacity=1, num_items=2))
    env.reset(seed=3)
    item = env.current_item
    env.step(1)
    assert env.stacks[1].items[-1] is item
    assert env.stacks[1].height == 1
    assert item.status == "stored"
    assert item.location == 1


def test_ut04_placement_into_full_stack_is_rejected_without_mutation():
    env = WarehouseEnv(WarehouseConfig(num_stacks=1, stack_height=1, temp_capacity=0, num_items=2))
    env.reset(seed=4)
    incoming = env.current_item
    other = next(item for item in env.items.values() if item is not incoming)
    env.stacks[0].push(other)
    before = tuple(env.stacks[0].items)
    with pytest.raises(InvalidActionError):
        env.step(0)
    assert tuple(env.stacks[0].items) == before
    assert env.current_item is incoming
    assert incoming.status == "pending"


def test_ut05_incompatible_stack_is_rejected_without_mutation():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=2, stack_height=2, temp_capacity=1, num_items=2,
            num_groups=2, stack_groups=(0, 1),
        )
    )
    env.reset(seed=5)
    incoming = env.current_item
    incoming.compatible_groups = frozenset({0})
    other = next(item for item in env.items.values() if item is not incoming)
    other.compatible_groups = frozenset({0})
    env.stacks[0].push(other)
    assert env.action_masks().tolist() == [1, 0]
    with pytest.raises(InvalidActionError):
        env.step(1)
    assert env.stacks[1].height == 0
    assert env.current_item is incoming


def test_ut06_stack_height_never_exceeds_capacity():
    stack = Stack(0, 0, 5)
    for index in range(5):
        stack.push(Item(f"UT06_{index}", 0, 20 + index, 20 + index))
    with pytest.raises(CapacityError):
        stack.push(Item("UT06_OVERFLOW", 0, 30, 30))
    assert stack.height == 5
    assert stack.free_slots == 0


def test_ut07_top_item_retrieval_has_zero_reshuffles():
    stack = Stack(0, 0, 3)
    items = [Item(name, 0, tau, tau) for name, tau in [("A", 10), ("B", 20), ("C", 30)]]
    for item in items:
        stack.push(item)
    temp = TempStorage(2)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)

    reshuffles, duration = engine.retrieve(items[2], now=30)

    assert reshuffles == 0
    assert duration == 1
    assert [item.id for item in stack.items] == ["A", "B"]
    assert items[2].status == "retrieved"
    assert temp.count == 0


def test_ut08_bottom_item_retrieval_counts_and_restores_blockers():
    stack = Stack(0, 0, 3)
    items = [Item(name, 0, tau, tau) for name, tau in [("A", 10), ("B", 20), ("C", 30)]]
    for item in items:
        stack.push(item)
    temp = TempStorage(2)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)

    reshuffles, _ = engine.retrieve(items[0], now=10)

    # This simulator restores blockers immediately after extraction.
    assert reshuffles == 2
    assert items[0].status == "retrieved"
    assert {item.id for item in stack.items} == {"B", "C"}
    assert temp.count == 0
    assert metrics.data.reshuffles == 2


def test_ut09_four_blockers_are_counted_and_conserved():
    stack = Stack(0, 0, 5)
    items = [Item(f"I{i}", 0, 10 + i, 10 + i) for i in range(5)]
    for item in items:
        stack.push(item)
    temp = TempStorage(4)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)

    reshuffles, _ = engine.retrieve(items[0], now=10)

    assert reshuffles == 4
    assert metrics.data.reshuffles == 4
    assert items[0].status == "retrieved"
    assert {item.id for item in stack.items} == {"I1", "I2", "I3", "I4"}
    assert temp.count == 0


def test_ut10_full_temp_storage_rejects_blocked_retrieval_atomically():
    stack = Stack(0, 0, 2)
    target = Item("TARGET", 0, 10, 10)
    blocker = Item("BLOCKER", 0, 20, 20)
    stack.push(target)
    stack.push(blocker)
    temp = TempStorage(1)
    staged = Item("STAGED", 0, 30, 30)
    temp.add(staged)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)

    with pytest.raises(InsufficientTemporaryStorageError):
        engine.retrieve(target, now=10)

    assert [item.id for item in stack.items] == ["TARGET", "BLOCKER"]
    assert temp.items == (staged,)
    assert metrics.data.reshuffles == 0
    assert metrics.data.retrieved == 0


def test_ut11_duplicate_item_id_is_rejected_across_warehouse_locations():
    env = WarehouseEnv(WarehouseConfig(num_stacks=2, stack_height=2, temp_capacity=1, num_items=1))
    env.reset(seed=11)
    item = env.current_item
    env.stacks[0].push(item)
    with pytest.raises(DuplicateItemError):
        env.step(1)
    assert env.stacks[0].items == (item,)
    assert env.stacks[1].height == 0
    assert env.current_item is item
    env._assert_conservation()


def test_ut12_item_conservation_holds_after_each_episode_step():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=4, stack_height=3, temp_capacity=4, num_items=10,
            min_dwell_time=5, max_dwell_time=12, scenario="C",
        )
    )
    observation, _ = env.reset(seed=12)
    done = False
    while not done:
        mask = observation["action_mask"]
        action = int(np.flatnonzero(mask)[0]) if mask.any() else 0
        observation, _, terminated, truncated, _ = env.step(action)
        env._assert_conservation()
        done = terminated or truncated
    assert env.get_metrics()["placements"] + env.get_metrics()["unplaced"] == 10


def test_ut13_restoration_uses_reverse_urgency_order_and_priority_tie_break():
    stack = Stack(0, 0, 5)
    temp = TempStorage(3)
    engine = RetrievalEngine([stack], temp, MetricsTracker())
    b1 = Item("B1", 0, 10, 10, priority=2)
    b2 = Item("B2", 0, 30, 30, priority=3)
    b3 = Item("B3", 0, 30, 30, priority=1)
    for item in (b1, b2, b3):
        temp.add(item)

    assert engine.restore() == 3
    assert [item.id for item in stack.items] == ["B2", "B3", "B1"]
    assert temp.count == 0


def test_ut14_reward_penalises_reshuffles_once_not_again_at_terminal():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=3, temp_capacity=2, num_items=3,
            arrival_interval=1, min_dwell_time=10, max_dwell_time=10, scenario="C",
            lambda_place=0.0, lambda_delay=0.0, lambda_reshuffle=1.0,
            lambda_unretrieved=0.0, lambda_temp=0.0, success_reward=2.0,
        )
    )
    env.reset(seed=14)
    rewards = []
    for _ in range(3):
        _, reward, terminated, truncated, _ = env.step(0)
        rewards.append(reward)
    assert terminated and not truncated
    assert env.get_metrics()["reshuffles"] == 2
    # Three successful retrievals contribute +6; two reshuffles cost -2.
    assert sum(rewards) == pytest.approx(4.0)


def test_ut15_improved_greedy_prefers_lifo_compatible_top():
    agent = ImprovedGreedy()
    grid = np.zeros((2, 1, 6), dtype=np.float32)
    grid[0, 0] = [1.0, 0.20, 0.4, 0.0, 1.0, 0.0]  # top tau=20
    grid[1, 0] = [1.0, 0.30, 0.4, 0.0, 1.0, 0.0]  # top tau=30
    observation = {
        "grid": grid,
        "stack_summaries": np.asarray([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32),
        "incoming_item": np.asarray([0.15, 0.2, 0.0, 1.0], dtype=np.float32),
    }
    assert agent.select_action(observation, np.asarray([1, 1], dtype=np.int8)) == 0

    observation["incoming_item"] = np.asarray([0.25, 0.2, 0.0, 1.0], dtype=np.float32)
    assert agent.select_action(observation, np.asarray([1, 1], dtype=np.int8)) == 1


def test_ut21_dormant_bypasses_do_not_increment_feasible_dispatch_counter():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=2, temp_capacity=0, num_items=2,
            min_dwell_time=30, max_dwell_time=30,
        )
    )
    env.reset(seed=21)
    target, blocker = list(env.items.values())
    env.stacks[0].push(target)
    env.stacks[0].push(blocker)
    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    env._retrieval_events = [RetrievalEvent(10, target.id, target.priority)]
    env._deferred = {}
    env.sim_time = 10

    for _ in range(10):
        env._process_due_retrievals()
        assert env._feasible_failures == {}

    # Remove the blocker through a separate completed retrieval transition.
    env.stacks[0].pop()
    blocker.status, blocker.location = "retrieved", "out"
    env.metrics.data.retrieved += 1
    real_retrieve = env.retrieval_engine.retrieve
    attempts_seen = []

    def observe_dispatch(item, now):
        attempts_seen.append(env._feasible_failures[item.id])
        return real_retrieve(item, now)

    env.retrieval_engine.retrieve = observe_dispatch
    env._process_due_retrievals()

    assert attempts_seen == [1]
    assert target.status == "retrieved"
    assert target.id not in env._feasible_failures
    assert env.get_metrics()["deferred_retrievals"] == 1
    env._assert_conservation()


def test_it01_five_sequential_arrivals_are_placed():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=5, stack_height=2, temp_capacity=2, num_items=6,
            arrival_interval=1, min_dwell_time=100, max_dwell_time=100,
        )
    )
    observation, _ = env.reset(seed=31)
    for _ in range(5):
        assert observation["action_mask"].any()
        observation, _, terminated, truncated, _ = env.step(int(np.flatnonzero(observation["action_mask"])[0]))
        assert not truncated
        env._assert_conservation()
    assert env.get_metrics()["placements"] == 5
    assert sum(stack.height for stack in env.stacks) == 5


def test_it02_placement_then_middle_retrieval_preserves_other_items():
    stack = Stack(0, 0, 3)
    a, b, c = [Item(name, 0, tau, tau) for name, tau in [("A", 10), ("B", 20), ("C", 30)]]
    for item in (a, b, c):
        stack.push(item)
    temp = TempStorage(1)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)
    reshuffles, _ = engine.retrieve(b, now=20)
    assert reshuffles == 1
    assert b.status == "retrieved"
    assert a in stack.items
    assert c in temp.items
    assert temp.count == 1


def test_it03_four_item_retrieval_moves_exactly_two_blockers():
    stack = Stack(0, 0, 4)
    items = [Item(f"IT03_{i}", 0, 10 + i, 10 + i) for i in range(4)]
    for item in items:
        stack.push(item)
    engine = RetrievalEngine([stack], TempStorage(2), MetricsTracker())
    reshuffles, _ = engine.retrieve(items[1], now=11)
    assert reshuffles == 2
    assert items[1].status == "retrieved"
    assert {item.id for item in stack.items} == {"IT03_0"}
    assert {item.id for item in engine.temp_storage.items} == {"IT03_2", "IT03_3"}


def test_it04_interleaved_arrival_and_retrieval_episode_conserves_items():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=3, stack_height=3, temp_capacity=3, num_items=8,
            arrival_interval=1, min_dwell_time=2, max_dwell_time=6,
        )
    )
    observation, _ = env.reset(seed=41)
    done = False
    while not done:
        mask = observation["action_mask"]
        action = int(np.flatnonzero(mask)[0]) if mask.any() else 0
        observation, _, terminated, truncated, _ = env.step(action)
        env._assert_conservation()
        done = terminated or truncated
    assert env.get_metrics()["placements"] + env.get_metrics()["unplaced"] == 8
    assert env.get_metrics()["retrieved"] + env.get_metrics()["failed"] <= 8


def test_it05_complete_episode_finishes_and_reports_finite_metrics():
    env = WarehouseEnv(WarehouseConfig(num_items=100, scenario="B", max_episode_steps=4000))
    observation, _ = env.reset(seed=42)
    agent = ImprovedGreedy()
    terminated = truncated = False
    while not (terminated or truncated):
        mask = observation["action_mask"]
        action = agent.select_action(observation, mask) if mask.any() else 0
        observation, _, terminated, truncated, _ = env.step(action)
        env._assert_conservation()
    assert terminated and not truncated
    assert np.isfinite(list(env.get_metrics().values())).all()


def _simultaneous_arrival_retrieval_trace(seed):
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=2, temp_capacity=0, num_items=2,
            min_dwell_time=50, max_dwell_time=50,
        )
    )
    env.reset(seed=seed)
    retrieval_item, arriving_item = list(env.items.values())
    env.stacks[0].push(retrieval_item)
    env.current_item = None
    env._arrival_index = 0
    env.episode.arrivals = [ArrivalEvent(10, arriving_item.id)]
    env._retrieval_events = [RetrievalEvent(10, retrieval_item.id, retrieval_item.priority)]
    env._deferred = {}
    env.sim_time = 9

    env._prepare_next_arrival()

    assert retrieval_item.status == "retrieved"
    assert env.current_item is arriving_item
    assert env.sim_time == 11
    trace = [(event.event_type, event.item_id, event.sim_time) for event in env.recorder.events]
    return trace


def test_it06_simultaneous_retrieval_precedes_arrival_deterministically():
    first = _simultaneous_arrival_retrieval_trace(42)
    second = _simultaneous_arrival_retrieval_trace(42)
    assert first == second
    assert first[0][0:2] == ("item_retrieved", "ITEM_001")


def test_it08_non_preemptive_retrieval_pools_intermediate_events():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=2, stack_height=4, temp_capacity=3, num_items=6,
            num_groups=2, stack_groups=(0, 1),
            min_dwell_time=50, max_dwell_time=50,
        )
    )
    env.reset(seed=81)
    items = list(env.items.values())
    for item in items[:4]:
        item.compatible_groups = frozenset({0})
    items[4].compatible_groups = frozenset({1})
    items[5].compatible_groups = frozenset({0})
    for item in items[:4]:
        env.stacks[0].push(item)
    env.stacks[1].push(items[4])
    env.current_item = None
    env._arrival_index = 0
    env.episode.arrivals = [ArrivalEvent(102, items[5].id)]
    env._retrieval_events = [
        RetrievalEvent(100, items[0].id, items[0].priority),
        RetrievalEvent(105, items[4].id, items[4].priority),
    ]
    env._deferred = {}
    env.sim_time = 100

    env._process_due_retrievals()
    assert env.sim_time == 108
    assert items[0].status == "retrieved"
    assert items[4].status == "retrieved"

    env._prepare_next_arrival()
    assert env.sim_time == 108
    assert env.current_item is items[5]
    retrieved = [event.item_id for event in env.recorder.events if event.event_type == "item_retrieved"]
    assert retrieved == [items[0].id, items[4].id]


def test_ec01_full_stack_rejects_arrival_and_records_failure():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=1, temp_capacity=0, num_items=2,
            arrival_interval=1, min_dwell_time=100, max_dwell_time=100,
        )
    )
    env.reset(seed=91)
    env.step(0)
    assert env.get_metrics()["failed"] == 1
    assert env.get_metrics()["unplaced"] == 1
    assert any(event.event_type == "item_failed" for event in env.recorder.events)
    assert env.stacks[0].height <= 1
    env._assert_conservation()


def test_ec02_incompatible_stack_is_not_used_when_other_group_is_free():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=2, stack_height=2, temp_capacity=1, num_items=2,
            num_groups=2, stack_groups=(0, 1),
        )
    )
    env.reset(seed=92)
    incoming = env.current_item
    incoming.compatible_groups = frozenset({0})
    blocker = next(item for item in env.items.values() if item is not incoming)
    blocker.compatible_groups = frozenset({0})
    env.stacks[0].push(blocker)
    assert env.stacks[1].free_slots == 2
    assert env.action_masks().tolist() == [1, 0]
    with pytest.raises(InvalidActionError):
        env.step(1)
    assert env.stacks[1].height == 0
    env._assert_conservation()


def test_ec03_empty_temp_storage_handles_zero_and_positive_capacity():
    for capacity in (0, 1):
        stack = Stack(0, 0, 2)
        target = Item(f"T{capacity}", 0, 10, 10)
        blocker = Item(f"B{capacity}", 0, 20, 20)
        stack.push(target)
        stack.push(blocker)
        temp = TempStorage(capacity)
        engine = RetrievalEngine([stack], temp, MetricsTracker())
        if capacity == 0:
            with pytest.raises(InsufficientTemporaryStorageError):
                engine.retrieve(target, now=10)
            assert stack.height == 2
        else:
            reshuffles, _ = engine.retrieve(target, now=10)
            assert reshuffles == 1
            assert target.status == "retrieved"
        assert temp.count <= capacity


def test_ec04_full_temp_storage_defers_without_overflow():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=2, temp_capacity=1, num_items=3,
            min_dwell_time=30, max_dwell_time=30,
        )
    )
    env.reset(seed=94)
    target, blocker, staged = list(env.items.values())
    env.stacks[0].push(target)
    env.stacks[0].push(blocker)
    env.temp_storage.add(staged)
    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    event = RetrievalEvent(10, target.id, target.priority)
    env._retrieval_events = [event]
    env._deferred = {}
    env.sim_time = 10

    env._process_due_retrievals()

    assert env.temp_storage.count == 1
    assert env.stacks[0].height == 2
    assert event in env._retrieval_events
    assert target.id in env._deferred
    assert env.get_metrics()["reshuffles"] == 0
    env._assert_conservation()


def test_ec05_identical_retrieval_times_complete_deterministically():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=3, stack_height=1, temp_capacity=0, num_items=3,
            min_dwell_time=10, max_dwell_time=10,
        )
    )
    env.reset(seed=95)
    items = list(env.items.values())
    for index, item in enumerate(items):
        item.actual_retrieval_time = 10
        item.expected_retrieval_time = 10
        env.stacks[index].push(item)
    env.current_item = None
    env._retrieval_events = [RetrievalEvent(10, item.id, item.priority) for item in items]
    env._deferred = {}
    env.sim_time = 10
    env._process_due_retrievals()
    assert all(item.status == "retrieved" for item in items)
    assert env.get_metrics()["retrieved"] == 3


def test_ec06_earliest_retrieval_first_falls_back_when_estimate_is_missing():
    observation = {
        "incoming_item": np.asarray([-1.0, 0.4, 0.0, 1.0], dtype=np.float32),
        "grid": np.zeros((3, 2, 6), dtype=np.float32),
        "stack_summaries": np.zeros((3, 3), dtype=np.float32),
    }
    assert EarliestRetrievalFirst().select_action(
        observation, np.asarray([0, 1, 1], dtype=np.int8)
    ) == 1


def test_ec07_duplicate_retrieval_of_completed_item_raises_without_side_effects():
    stack = Stack(0, 0, 2)
    temp = TempStorage(1)
    metrics = MetricsTracker()
    engine = RetrievalEngine([stack], temp, metrics)
    item = Item("ALREADY_OUT", 0, 10, 10)
    item.status, item.location = "retrieved", "out"
    metrics.data.retrieved = 1
    with pytest.raises(ItemNotFoundError):
        engine.retrieve(item, now=20)
    assert stack.height == 0
    assert temp.count == 0
    assert metrics.data.retrieved == 1


def test_ec08_repeated_feasible_dispatch_failures_terminate_at_k_defer():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=1, stack_height=1, temp_capacity=0, num_items=1,
            max_feasible_dispatch_failures=3,
        )
    )
    env.reset(seed=98)
    item = env.current_item
    env.stacks[0].push(item)
    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    env._retrieval_events = [RetrievalEvent(1, item.id, item.priority)]
    env._deferred = {}
    env.sim_time = 1

    attempts = []

    def failing_retrieve(target, now):
        attempts.append(target.id)
        raise InsufficientTemporaryStorageError("Injected transient dispatch failure")

    env.retrieval_engine.retrieve = failing_retrieve
    env._process_due_retrievals()

    assert attempts == [item.id, item.id, item.id]
    assert item.status == "unretrievable"
    assert env.get_metrics()["failed"] == 1
    assert not env._retrieval_events
    assert any(
        event.event_type == "item_failed" and event.destination == "unretrievable"
        for event in env.recorder.events
    )
    env._assert_conservation()


def test_ec09_deferred_blocked_retrieval_does_not_starve_feasible_direct_retrieval():
    env = WarehouseEnv(
        WarehouseConfig(
            num_stacks=2, stack_height=5, temp_capacity=10, num_items=14,
            num_groups=2, stack_groups=(0, 0),
        )
    )
    env.reset(seed=99)
    items = list(env.items.values())
    for item in items[:5]:
        item.compatible_groups = frozenset({0})
        env.stacks[0].push(item)
    direct = items[5]
    direct.compatible_groups = frozenset({0})
    env.stacks[1].push(direct)
    for item in items[6:]:
        item.compatible_groups = frozenset({1})
        env.temp_storage.add(item)

    blocked = items[0]
    blocked_event = RetrievalEvent(10, blocked.id, 1)
    direct_event = RetrievalEvent(10, direct.id, 5)
    env.current_item = None
    env._arrival_index = len(env.episode.arrivals)
    env._retrieval_events = [blocked_event, direct_event]
    env._deferred = {}
    env.sim_time = 10

    env._process_due_retrievals()

    assert direct.status == "retrieved"
    assert blocked.status == "stored"
    assert blocked.id in env._deferred
    assert blocked_event in env._retrieval_events
    assert env.temp_storage.count == 8
    assert env.get_metrics()["deferred_retrievals"] == 1
    env._assert_conservation()
