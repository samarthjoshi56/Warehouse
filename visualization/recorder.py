"""Deterministic episode event recording for visual playback.

The recorder stores simulator facts. It does not execute or modify warehouse
operations. Callers must emit events only after the corresponding transition
has completed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping


SUPPORTED_EVENT_TYPES = frozenset({
    "item_placed",
    "blocker_moved_to_temp",
    "item_retrieved",
    "item_restored_to_stack",
    "item_failed",
})


@dataclass(frozen=True)
class RecordedEvent:
    """One completed physical transition in the warehouse."""

    sequence: int
    event_type: str
    sim_time: int
    item_id: str
    source: str | int | None
    destination: str | int | None
    item: dict[str, Any]


class EpisodeRecorder:
    """Store ordered events and full-state snapshots for deterministic replay.

    Snapshots are captured at sequence zero and after each event. The recorder
    copies all supplied data so later simulator mutations cannot alter history.
    """

    def __init__(self) -> None:
        self._events: list[RecordedEvent] = []
        self._snapshots: list[dict[str, Any]] = []

    @property
    def events(self) -> tuple[RecordedEvent, ...]:
        return tuple(self._events)

    @property
    def snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(deepcopy(self._snapshots))

    def start(self, state: Mapping[str, Any]) -> None:
        """Start a new recording with the initial warehouse state."""
        self._events.clear()
        self._snapshots.clear()
        self._snapshots.append(deepcopy(dict(state)))

    def refresh_initial_state(self, state: Mapping[str, Any]) -> None:
        """Replace the initial snapshot before the first recorded transition."""
        if not self._snapshots:
            raise RuntimeError("Call start() before refreshing the initial state")
        if self._events:
            raise RuntimeError("Cannot refresh the initial state after recording events")
        self._snapshots[0] = deepcopy(dict(state))

    def record(
        self,
        event_type: str,
        sim_time: int,
        item_id: str,
        source: str | int | None,
        destination: str | int | None,
        item: Mapping[str, Any],
        state: Mapping[str, Any],
    ) -> RecordedEvent:
        """Append one event and its resulting state snapshot."""
        if event_type not in SUPPORTED_EVENT_TYPES:
            raise ValueError(f"Unsupported warehouse event type: {event_type}")
        if not isinstance(sim_time, int) or sim_time < 0:
            raise ValueError("sim_time must be a non-negative integer")
        if not item_id:
            raise ValueError("item_id cannot be empty")
        if not self._snapshots:
            raise RuntimeError("Call start() before recording events")

        event = RecordedEvent(
            sequence=len(self._events) + 1,
            event_type=event_type,
            sim_time=sim_time,
            item_id=item_id,
            source=source,
            destination=destination,
            item=deepcopy(dict(item)),
        )
        self._events.append(event)
        self._snapshots.append(deepcopy(dict(state)))
        return event

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable recording document."""
        return {
            "schema_version": 1,
            "events": [asdict(event) for event in self._events],
            "snapshots": deepcopy(self._snapshots),
        }
