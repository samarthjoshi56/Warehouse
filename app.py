"""Gradio control center for the Smart Warehouse RL simulator."""
from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import spaces

from agents.dqn import DQNAgent, DQNConfig, flatten_observation
from baselines.strategies import (
    EarliestRetrievalFirst,
    FirstFit,
    GreedyMinHeight,
    ImprovedGreedy,
    RandomPlacement,
)
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv
from visualization.renderer_3d import render_recording_html, render_viewer_shell
from visualization.comparison import render_comparison_html

CHECKPOINT = Path("artifacts/dqn_warehouse.pt")
BASELINE_NAMES = [
    "Random",
    "First Fit",
    "Greedy (Min Height)",
    "Earliest Retrieval First",
    "Improved Greedy",
]


def checkpoint_status() -> dict:
    """Report checkpoint availability without implying that training is active."""
    available = CHECKPOINT.is_file() and CHECKPOINT.stat().st_size > 0
    return {
        "status": "Available" if available else "Missing",
        "path": str(CHECKPOINT),
        "size_bytes": CHECKPOINT.stat().st_size if available else 0,
    }


def build_dashboard(
    policy_name: str = "Not started",
    run_state: str = "Idle",
    scenario: str = "B",
    seed: int | None = None,
    sim_time: int = 0,
    decisions: int = 0,
    latest_action: str = "No action yet",
    latest_reward: float | None = None,
    episode_return: float = 0.0,
    metrics: dict | None = None,
) -> dict:
    """Build the live status and operations dashboard shown beside the 3D viewer."""
    checkpoint = checkpoint_status()
    is_dqn = policy_name == "Trained DQN"
    return {
        "system": {
            "warehouse_simulator": "Active" if run_state == "Running" else run_state,
            "3d_viewer": (
                "Streaming simulator snapshots" if run_state == "Running" else
                "Last episode recorded" if run_state == "Completed" else
                "Ready; waiting for episode"
            ),
            "selected_policy": policy_name,
            "agent_mode": (
                "DQN greedy inference active" if is_dqn else
                "Heuristic policy active" if policy_name in BASELINE_NAMES and run_state == "Running" else
                "Heuristic policy selected" if policy_name in BASELINE_NAMES else "Not started"
            ),
            "dqn_network": "Implemented",
            "replay_buffer": "Implemented",
            "target_network": "Implemented",
            "training_loop": "Implemented; idle",
            "dqn_checkpoint": checkpoint,
            "dqn_inference": (
                "Active during episode" if is_dqn and run_state == "Running" else
                "Used for completed episode" if is_dqn and run_state == "Completed" else
                "Selected but not running" if is_dqn else "Not selected"
            ),
            "dqn_training": "Idle; training is a separate operation",
            "evaluation_pipeline": "Implemented; offline evaluation",
            "event_recorder": "Active" if run_state == "Running" else "Completed" if run_state == "Completed" else "Ready",
            "scenario": scenario,
            "seed": seed,
        },
        "latest_decision": {
            "decision_count": decisions,
            "selected_action": latest_action,
            "last_reward": latest_reward,
            "simulation_time": sim_time,
        },
        "episode": {
            "status": run_state,
            "cumulative_return": round(float(episode_return), 4),
            **(metrics or {}),
        },
    }



def render_dashboard_html(data: dict) -> str:
    """Render a compact status dashboard with explicit component states."""
    system = data.get("system", {})
    decision = data.get("latest_decision", {})
    episode = data.get("episode", {})

    def esc(value) -> str:
        return html.escape(str(value if value is not None else "—"))

    def state_class(value) -> str:
        text = str(value).lower()
        if any(word in text for word in ("active", "implemented", "available", "completed", "streaming")):
            return "good"
        if any(word in text for word in ("missing", "idle", "not selected", "not running", "waiting")):
            return "warn"
        return "neutral"

    component_keys = [
        ("Warehouse simulator", "warehouse_simulator"),
        ("3D viewer", "3d_viewer"),
        ("Event recorder", "event_recorder"),
        ("Selected policy", "selected_policy"),
        ("Agent mode", "agent_mode"),
        ("DQN network", "dqn_network"),
        ("Replay buffer", "replay_buffer"),
        ("Target network", "target_network"),
        ("Training loop", "training_loop"),
        ("DQN checkpoint", "dqn_checkpoint"),
        ("DQN inference", "dqn_inference"),
        ("DQN training", "dqn_training"),
        ("Evaluation", "evaluation_pipeline"),
    ]
    rows = "".join(
        '<div class="status-row"><span>' + esc(label) + '</span><b class="' +
        state_class(system.get(key, "Unknown")) + '">' + esc(
            system.get(key, "Unknown") if key != "dqn_checkpoint" else system.get(key, {}).get("status", "Unknown")
        ) + '</b></div>'
        for label, key in component_keys
    )
    metric_keys = [
        ("Reshuffles", "reshuffles"),
        ("Items retrieved", "retrieved"),
        ("Failed retrievals", "failed"),
        ("Unplaced items", "unplaced"),
        ("Retrieval delay", "total_retrieval_delay"),
        ("Episode return", "cumulative_return"),
    ]
    metric_cards = "".join(
        '<div class="metric"><span>' + esc(label) + '</span><strong>' +
        esc(episode.get(key, "—")) + '</strong></div>'
        for label, key in metric_keys
    )
    return (
        '<style>'
        '.rl-dash{font:13px/1.45 system-ui,sans-serif;color:var(--body-text-color);'
        'background:var(--background-fill-primary);padding:12px;border:1px solid var(--border-color-primary);'
        'border-radius:12px;box-sizing:border-box;min-height:740px}'
        '.rl-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}'
        '.rl-head strong{font-size:16px}.rl-chip{font-size:11px;padding:3px 8px;border-radius:20px;'
        'background:var(--block-background-fill);border:1px solid var(--border-color-primary)}'
        '.rl-section{font-weight:700;font-size:12px;text-transform:uppercase;letter-spacing:.06em;'
        'margin:14px 0 7px;color:var(--body-text-color-subdued)}'
        '.status-row{display:flex;justify-content:space-between;gap:8px;padding:6px 0;'
        'border-bottom:1px solid var(--border-color-primary)}.status-row span{min-width:0}'
        '.status-row b{font-size:11px;text-align:right}.good{color:#16a34a}.warn{color:#d97706}.neutral{color:var(--body-text-color)}'
        '.decision{padding:10px;border-radius:9px;background:var(--block-background-fill);'
        'border:1px solid var(--border-color-primary);overflow-wrap:anywhere}'
        '.metrics{display:grid;grid-template-columns:1fr 1fr;gap:7px}'
        '.metric{padding:9px;border-radius:8px;background:var(--block-background-fill);'
        'border:1px solid var(--border-color-primary)}.metric span{display:block;font-size:11px;'
        'color:var(--body-text-color-subdued)}.metric strong{font-size:17px}'
        '</style>'
        '<div class="rl-dash">'
        '<div class="rl-head"><strong>System health</strong><span class="rl-chip">' +
        esc(episode.get("status", "Idle")) + '</span></div>'
        '<div class="rl-section">Component status</div>' + rows +
        '<div class="rl-section">Latest agent decision</div>'
        '<div class="decision"><b>' + esc(decision.get("selected_action", "No action yet")) +
        '</b><br>Policy: ' + esc(system.get("selected_policy", "Not started")) +
        '<br>Decision count: ' + esc(decision.get("decision_count", 0)) +
        '<br>Simulation time: ' + esc(decision.get("simulation_time", 0)) +
        '<br>Last reward: ' + esc(decision.get("last_reward", "—")) + '</div>'
        '<div class="rl-section">Episode performance</div><div class="metrics">' +
        metric_cards + '</div></div>'
    )


POLICY_NAMES = BASELINE_NAMES + (["Trained DQN"] if checkpoint_status()["status"] == "Available" else [])

# Embed the viewer document in the Gradio page. The iframe receives immutable
# simulator snapshots; it does not make warehouse decisions.
VIEWER_SHELL_JS = json.dumps(render_viewer_shell())
VIEWER_JS_ON_LOAD = """
    const viewerShell = __VIEWER_SHELL__;
    let activeFrame = null;
    const postRecording = frame => {
        if (!frame?.contentWindow || typeof props.value !== 'string') return;
        try {
            const recording = JSON.parse(props.value);
            frame.contentWindow.postMessage({
                type: 'warehouse-recording',
                recording
            }, '*');
        } catch (error) {
            console.error('Warehouse viewer: invalid recording payload', error);
        }
    };
    const attachViewer = () => {
        const frame = element.querySelector('iframe');
        if (!frame) return;
        if (frame !== activeFrame) {
            activeFrame = frame;
            frame.addEventListener('load', () => postRecording(frame));
            frame.srcdoc = viewerShell;
        } else {
            postRecording(frame);
        }
    };
    attachViewer();
    watch('value', attachViewer);
""".replace("__VIEWER_SHELL__", VIEWER_SHELL_JS)


@spaces.GPU(duration=60)
def run_demo_live(
    policy_name: str,
    scenario: str,
    num_items: int,
    seed: int,
    num_stacks: int = 10,
    stack_height: int = 5,
    temp_capacity: int = 10,
):
    config = WarehouseConfig(
        num_items=int(num_items),
        scenario=scenario,
        num_stacks=int(num_stacks),
        stack_height=int(stack_height),
        temp_capacity=int(temp_capacity),
    )
    env = WarehouseEnv(config)
    obs, reset_info = env.reset(seed=int(seed))

    if policy_name == "Random":
        policy = RandomPlacement(seed)
    elif policy_name == "First Fit":
        policy = FirstFit()
    elif policy_name == "Greedy (Min Height)":
        policy = GreedyMinHeight()
    elif policy_name == "Earliest Retrieval First":
        policy = EarliestRetrievalFirst()
    elif policy_name == "Improved Greedy":
        policy = ImprovedGreedy()
    elif policy_name == "Trained DQN":
        if not CHECKPOINT.is_file():
            raise gr.Error("No trained checkpoint found at artifacts/dqn_warehouse.pt.")
        policy = DQNAgent(flatten_observation(obs).size, env.action_space.n, DQNConfig())
        checkpoint_metadata = policy.load(CHECKPOINT)
        checkpoint_version = int(checkpoint_metadata.get("observation_version", 1))
        if checkpoint_version != config.observation_version:
            raise gr.Error(
                "Checkpoint observation version mismatch: "
                f"expected {config.observation_version}, found {checkpoint_version}."
            )
    else:
        raise gr.Error("Unknown policy selected")

    total_reward = 0.0
    decisions = 0
    last_action = "No action yet"
    last_reward = None
    done = bool(reset_info.get("terminated", False))

    while not done:
        mask = np.asarray(obs["action_mask"], dtype=bool)
        if not mask.any():
            obs, reward, terminated, truncated, _ = env.step(0)
            total_reward += reward
            last_action = "No valid placement action; simulator fallback"
            last_reward = float(reward)
            done = terminated or truncated
        else:
            incoming_item_id = env.current_item.id if env.current_item is not None else "unknown"
            action = (
                policy.select_action(obs, explore=False)
                if policy_name == "Trained DQN"
                else policy.select_action(obs, mask)
            )
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            decisions += 1
            last_action = f"Place {incoming_item_id} in stack {int(action)}"
            last_reward = float(reward)
            done = terminated or truncated

        live_metrics = env.get_metrics()
        live_metrics["episode_return"] = round(total_reward, 4)
        live_metrics["agent_decisions"] = decisions
        live_metrics["system_dashboard"] = build_dashboard(
            policy_name=policy_name,
            run_state="Running",
            scenario=scenario,
            seed=int(seed),
            sim_time=int(env.sim_time),
            decisions=decisions,
            latest_action=last_action,
            latest_reward=last_reward,
            episode_return=total_reward,
            metrics=live_metrics,
        )
        yield (
            env.render(),
            live_metrics,
            json.dumps(env.recorder.to_dict(), separators=(",", ":")),
            render_dashboard_html(live_metrics["system_dashboard"]),
        )

    final_metrics = env.get_metrics()
    final_metrics["episode_return"] = round(total_reward, 4)
    final_metrics["agent_decisions"] = decisions
    final_metrics["system_dashboard"] = build_dashboard(
        policy_name=policy_name,
        run_state="Completed",
        scenario=scenario,
        seed=int(seed),
        sim_time=int(env.sim_time),
        decisions=decisions,
        latest_action=last_action,
        latest_reward=last_reward,
        episode_return=total_reward,
        metrics=final_metrics,
    )
    yield (
        env.render(),
        final_metrics,
        json.dumps(env.recorder.to_dict(), separators=(",", ":")),
        render_dashboard_html(final_metrics["system_dashboard"]),
    )


def run_demo(policy_name: str, scenario: str, num_items: int, seed: int):
    """Synchronous compatibility entry point for tests and non-streaming callers."""
    latest = None
    for latest in run_demo_live(policy_name, scenario, num_items, seed):
        pass
    if latest is None:
        raise RuntimeError("The warehouse episode produced no state")
    state, metrics, recording_json, _dashboard_html = latest
    html = render_recording_html(json.loads(recording_json))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", prefix="warehouse_episode_", delete=False, encoding="utf-8"
    ) as playback_file:
        playback_file.write(html)
        playback_path = playback_file.name
    return state, metrics, playback_path


def run_algorithm_comparison(
    policy_a: str,
    policy_b: str,
    scenario: str,
    num_items: int,
    seed: int,
    num_stacks: int,
    stack_height: int,
    temp_capacity: int,
):
    """Run two policies on the same instance and create a side-by-side replay."""
    def collect(policy_name: str):
        latest = None
        for latest in run_demo_live(
            policy_name,
            scenario,
            int(num_items),
            int(seed),
            int(num_stacks),
            int(stack_height),
            int(temp_capacity),
        ):
            pass
        if latest is None:
            raise RuntimeError(f"{policy_name} produced no episode recording")
        _state, metrics, recording_json, _dashboard = latest
        return json.loads(recording_json), metrics

    recording_a, metrics_a = collect(policy_a)
    recording_b, metrics_b = collect(policy_b)

    metric_keys = (
        ("Reshuffles", "reshuffles"),
        ("Items retrieved", "retrieved"),
        ("Failed items", "failed"),
        ("Unplaced items", "unplaced"),
        ("Retrieval delay", "total_retrieval_delay"),
        ("Episode return", "episode_return"),
        ("Agent decisions", "agent_decisions"),
    )
    lines = [
        f"## Comparison: {policy_a} vs {policy_b}",
        "",
        f"Scenario **{scenario}**, items **{int(num_items)}**, seed **{int(seed)}**, "
        f"stacks **{int(num_stacks)}**, capacity **{int(stack_height)}**, "
        f"temporary capacity **{int(temp_capacity)}**.",
        "",
        "| Metric | " + policy_a + " | " + policy_b + " | B − A |",
        "|---|---:|---:|---:|",
    ]
    for label, key in metric_keys:
        value_a = metrics_a.get(key, "—")
        value_b = metrics_b.get(key, "—")
        try:
            delta = float(value_b) - float(value_a)
            delta_text = f"{delta:.3f}"
        except (TypeError, ValueError):
            delta_text = "—"
        lines.append(f"| {label} | {value_a} | {value_b} | {delta_text} |")

    comparison_html = render_comparison_html(
        recording_a,
        recording_b,
        label_a=policy_a,
        label_b=policy_b,
    )
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".html",
        prefix="warehouse_algorithm_arena_",
        delete=False,
        encoding="utf-8",
    ) as report_file:
        report_file.write(comparison_html)
        report_path = report_file.name

    return "\n".join(lines), report_path


with gr.Blocks(title="Smart Warehouse RL Control Center") as demo:
    gr.Markdown("# Smart Warehouse RL Control Center")
    gr.Markdown(
        "Run warehouse policies, inspect their decisions, and monitor the simulator "
        "beside the live 3D warehouse. The Python simulator is the source of truth."
    )
    with gr.Row():
        policy = gr.Dropdown(POLICY_NAMES, value=POLICY_NAMES[0], label="Placement policy")
        scenario = gr.Dropdown(["A", "B", "C"], value="B", label="Information scenario")
    with gr.Row():
        num_items = gr.Slider(10, 100, value=40, step=5, label="Items per episode")
        seed = gr.Number(value=200, precision=0, label="Episode seed")
    with gr.Row():
        num_stacks = gr.Slider(4, 16, value=10, step=1, label="Warehouse stacks")
        stack_height = gr.Slider(3, 8, value=5, step=1, label="Stack capacity")
        temp_capacity = gr.Slider(0, 20, value=10, step=1, label="Temporary storage capacity")
    run = gr.Button("Run episode", variant="primary")

    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=520):
            gr.Markdown("## Live 3D warehouse")
            playback = gr.HTML(
                value=json.dumps({
                    "snapshots": [{
                        "sim_time": 0,
                        "stacks": [],
                        "temp_storage": [],
                        "incoming_item": None,
                        "retrieval_queue": [],
                    }],
                    "events": [],
                }),
                label="Live 3D warehouse",
                html_template=(
                    '<iframe title="Live 3D warehouse viewer" '
                    'style="width:100%;height:760px;border:0;border-radius:10px;'
                    'background:#f3f6fa"></iframe>'
                ),
                js_on_load=VIEWER_JS_ON_LOAD,
            )
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("## System and agent dashboard")
            dashboard = gr.HTML(
                value=render_dashboard_html(build_dashboard()),
                label="Live system status",
            )

    with gr.Row():
        warehouse = gr.Textbox(label="Warehouse state", lines=12, max_lines=18)
        metrics = gr.JSON(label="Episode performance metrics")

    run.click(
        run_demo_live,
        inputs=[policy, scenario, num_items, seed, num_stacks, stack_height, temp_capacity],
        outputs=[warehouse, metrics, playback, dashboard],
    )
    gr.Markdown(
        "**Status note:** DQN inference is available only when a trained checkpoint exists. "
        "The DQN training pipeline is separate from episode execution. Scenario A/B are "
        "partially observable. Scenario C uses finite schedule lookahead."
    )

    gr.Markdown("---")
    gr.Markdown("## Algorithm Arena")
    gr.Markdown(
        "Run two policies on the same warehouse configuration and episode seed. "
        "The generated HTML report places both 3D recordings side by side."
    )
    with gr.Row():
        compare_policy_a = gr.Dropdown(
            POLICY_NAMES, value="Improved Greedy", label="Policy A"
        )
        compare_policy_b = gr.Dropdown(
            POLICY_NAMES, value="Random", label="Policy B"
        )
        compare_scenario = gr.Dropdown(["A", "B", "C"], value="B", label="Scenario")
    with gr.Row():
        compare_items = gr.Slider(10, 100, value=40, step=5, label="Items")
        compare_seed = gr.Number(value=5000, precision=0, label="Shared episode seed")
    with gr.Row():
        compare_stacks = gr.Slider(4, 16, value=10, step=1, label="Stacks")
        compare_height = gr.Slider(3, 8, value=5, step=1, label="Stack capacity")
        compare_temp = gr.Slider(0, 20, value=10, step=1, label="Temporary capacity")
    compare_button = gr.Button("Compare policies", variant="primary")
    comparison_report = gr.Markdown(label="Policy comparison")
    comparison_file = gr.File(label="Side-by-side 3D comparison report")
    compare_button.click(
        run_algorithm_comparison,
        inputs=[
            compare_policy_a,
            compare_policy_b,
            compare_scenario,
            compare_items,
            compare_seed,
            compare_stacks,
            compare_height,
            compare_temp,
        ],
        outputs=[comparison_report, comparison_file],
    )

if __name__ == "__main__":
    demo.launch()
