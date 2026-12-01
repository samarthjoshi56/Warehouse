"""Gradio control center for the Smart Warehouse RL simulator."""
from __future__ import annotations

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
            "event_recorder": "Active" if run_state == "Running" else "Ready",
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
                "Active" if is_dqn and run_state in {"Running", "Completed"} else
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
            live_metrics["system_dashboard"],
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
        final_metrics["system_dashboard"],
    )


def run_demo(policy_name: str, scenario: str, num_items: int, seed: int):
    """Synchronous compatibility entry point for tests and non-streaming callers."""
    latest = None
    for latest in run_demo_live(policy_name, scenario, num_items, seed):
        pass
    if latest is None:
        raise RuntimeError("The warehouse episode produced no state")
    state, metrics, recording_json, _dashboard = latest
    html = render_recording_html(json.loads(recording_json))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", prefix="warehouse_episode_", delete=False, encoding="utf-8"
    ) as playback_file:
        playback_file.write(html)
        playback_path = playback_file.name
    return state, metrics, playback_path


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
            dashboard = gr.JSON(
                label="Live system status",
                value=build_dashboard(),
                height=760,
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

if __name__ == "__main__":
    demo.launch()
