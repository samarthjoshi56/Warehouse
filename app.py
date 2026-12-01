"""Gradio demo for the Smart Warehouse Storage Optimisation Agent."""
from __future__ import annotations
import spaces
import json
from pathlib import Path
import tempfile
import numpy as np
import gradio as gr

from agents.dqn import DQNAgent, DQNConfig, flatten_observation
from baselines.strategies import RandomPlacement, FirstFit, GreedyMinHeight, EarliestRetrievalFirst, ImprovedGreedy
from environment.config import WarehouseConfig
from environment.warehouse import WarehouseEnv
from visualization.renderer_3d import render_recording_html, render_viewer_shell

CHECKPOINT = Path("artifacts/dqn_warehouse.pt")
BASELINE_NAMES = ["Random", "First Fit", "Greedy (Min Height)", "Earliest Retrieval First", "Improved Greedy"]
POLICY_NAMES = BASELINE_NAMES + (["Trained DQN"] if CHECKPOINT.exists() else [])

# Embed the complete viewer document in the Gradio page. This avoids a
# server-function round trip whose result could leave iframe.srcdoc undefined.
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
        if not CHECKPOINT.exists():
            raise gr.Error("No trained checkpoint found. Add artifacts/dqn_warehouse.pt to the Space.")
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
    steps = 0
    done = bool(reset_info.get("terminated", False))
    while not done:
        mask = obs["action_mask"]
        if not np.asarray(mask).any():
            obs, reward, terminated, truncated, _ = env.step(0)
            total_reward += reward
            done = terminated or truncated
        else:
            if policy_name == "Trained DQN":
                action = policy.select_action(obs, explore=False)
            else:
                action = policy.select_action(obs, mask)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        live_metrics = env.get_metrics()
        live_metrics["episode_return"] = round(total_reward, 4)
        live_metrics["agent_decisions"] = steps
        yield env.render(), live_metrics, json.dumps(env.recorder.to_dict(), separators=(",", ":"))
    metrics = env.get_metrics()
    metrics["episode_return"] = round(total_reward, 4)
    metrics["agent_decisions"] = steps
    yield env.render(), metrics, json.dumps(env.recorder.to_dict(), separators=(",", ":"))


def run_demo(policy_name: str, scenario: str, num_items: int, seed: int):
    """Synchronous compatibility entry point for tests and non-streaming callers."""
    latest = None
    for latest in run_demo_live(policy_name, scenario, num_items, seed):
        pass
    if latest is None:
        raise RuntimeError("The warehouse episode produced no state")
    state, metrics, recording_json = latest
    html = render_recording_html(json.loads(recording_json))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", prefix="warehouse_episode_", delete=False, encoding="utf-8"
    ) as playback_file:
        playback_file.write(html)
        playback_path = playback_file.name
    return state, metrics, playback_path


with gr.Blocks(title="Smart Warehouse RL Agent") as demo:
    gr.Markdown("# Smart Warehouse Storage Optimisation Agent")
    gr.Markdown("Compare warehouse placement strategies. The primary metric is the number of reshuffling operations. Each run includes a 3D replay of the recorded simulator transitions.")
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
    with gr.Row():
        warehouse = gr.Textbox(label="Final warehouse state", lines=18, max_lines=24)
        metrics = gr.JSON(label="Episode metrics")
    gr.Markdown("The 3D warehouse updates after each simulator action. The Python simulator remains the source of truth.")
    playback = gr.HTML(
        value=json.dumps({"snapshots": [{"sim_time": 0, "stacks": [], "temp_storage": [],
                                        "incoming_item": None, "retrieval_queue": []}], "events": []}),
        label="Live 3D warehouse",
        html_template='<iframe title="Live 3D warehouse viewer" style="width:100%;height:760px;border:0;border-radius:10px;background:#f3f6fa"></iframe>',
        js_on_load=VIEWER_JS_ON_LOAD,
    )
    run.click(
        run_demo_live,
        inputs=[policy, scenario, num_items, seed, num_stacks, stack_height, temp_capacity],
        outputs=[warehouse, metrics, playback],
    )
    gr.Markdown("**Note:** DQN is available only when a trained checkpoint is included. Scenario A/B are partially observable. Scenario C uses a finite schedule lookahead and is an approximation to full scheduler observability.")

if __name__ == "__main__":
    demo.launch()
