"""Dependency-free SVG renderer for warehouse episode snapshots."""
from __future__ import annotations

from html import escape
from typing import Any, Mapping


def _item_label(item: Mapping[str, Any]) -> str:
    return str(item.get("id", "unknown"))


def render_snapshot_svg(
    snapshot: Mapping[str, Any],
    cell_width: int = 116,
    cell_height: int = 52,
    margin: int = 24,
) -> str:
    """Render one recorded warehouse state as a standalone SVG document.

    Stack item arrays are interpreted bottom-to-top, matching Stack.items.
    The renderer is read-only and does not depend on the simulator runtime.
    """
    stacks = snapshot.get("stacks", [])
    temp_items = snapshot.get("temp_storage", [])
    incoming = snapshot.get("incoming_item")
    stack_count = len(stacks)
    max_height = max([len(stack) for stack in stacks] + [len(temp_items), 1])
    gap = 14
    label_height = 30
    temp_width = cell_width + 22
    width = margin * 2 + stack_count * cell_width + max(0, stack_count - 1) * gap + 36 + temp_width
    height = margin * 2 + label_height + max_height * cell_height + 86

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f5f7fa"/>',
        f'<text x="{margin}" y="{margin + 2}" font-family="Arial,sans-serif" font-size="20" font-weight="bold" fill="#172033">Warehouse · time {int(snapshot.get("sim_time", 0))}</text>',
    ]

    top = margin + 34
    for stack_index, stack in enumerate(stacks):
        x = margin + stack_index * (cell_width + gap)
        parts.append(
            f'<text x="{x + cell_width / 2}" y="{top + 18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" fill="#334155">Stack {stack_index}</text>'
        )
        for level, item in enumerate(stack):
            y = top + label_height + (max_height - level - 1) * cell_height
            item_id = escape(_item_label(item))
            priority = item.get("priority", "-")
            expected = item.get("expected_retrieval_time")
            detail = f"P{priority} · τ {expected if expected is not None else 'hidden'}"
            parts.extend([
                f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height - 4}" rx="6" fill="#dbeafe" stroke="#64748b"/>',
                f'<text x="{x + 8}" y="{y + 20}" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#172033">{item_id}</text>',
                f'<text x="{x + 8}" y="{y + 38}" font-family="Arial,sans-serif" font-size="10" fill="#475569">{escape(detail)}</text>',
            ])
        if not stack:
            y = top + label_height + max_height * cell_height - cell_height
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height - 4}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-dasharray="4 3"/>'
            )

    temp_x = margin + stack_count * (cell_width + gap) + 18
    parts.append(
        f'<text x="{temp_x + temp_width / 2}" y="{top + 18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" fill="#334155">Temporary</text>'
    )
    for level, item in enumerate(temp_items):
        y = top + label_height + (max_height - level - 1) * cell_height
        item_id = escape(_item_label(item))
        parts.extend([
            f'<rect x="{temp_x}" y="{y}" width="{temp_width}" height="{cell_height - 4}" rx="6" fill="#fef3c7" stroke="#b45309"/>',
            f'<text x="{temp_x + 8}" y="{y + 29}" font-family="Arial,sans-serif" font-size="11" font-weight="bold" fill="#78350f">{item_id}</text>',
        ])
    if not temp_items:
        y = top + label_height + max_height * cell_height - cell_height
        parts.append(
            f'<rect x="{temp_x}" y="{y}" width="{temp_width}" height="{cell_height - 4}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-dasharray="4 3"/>'
        )

    incoming_y = top + label_height + max_height * cell_height + 24
    incoming_label = "None" if incoming is None else _item_label(incoming)
    parts.append(
        f'<text x="{margin}" y="{incoming_y}" font-family="Arial,sans-serif" font-size="13" fill="#334155">Incoming item: {escape(incoming_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_recording_frame(
    recording: Mapping[str, Any],
    frame_index: int,
    cell_width: int = 116,
    cell_height: int = 52,
) -> str:
    """Render the snapshot at frame_index (0 is the initial state)."""
    snapshots = recording.get("snapshots", [])
    if not isinstance(frame_index, int) or not 0 <= frame_index < len(snapshots):
        raise IndexError("frame_index is outside the recording")
    return render_snapshot_svg(
        snapshots[frame_index],
        cell_width=cell_width,
        cell_height=cell_height,
    )
