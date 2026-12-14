---
title: Smart Warehouse Storage Optimisation Agent
sdk: gradio
app_file: app.py
python_version: "3.10"
---

# Smart Warehouse Storage Optimisation Agent

A reinforcement-learning project that learns item-placement policies for a stack-based LIFO warehouse. The operational objective is to reduce reshuffling while completing scheduled retrievals. The Python simulator is the source of truth; the browser viewer only renders recorded simulator state and events.

## Current status

- **Phase 1:** Repository and 3D integration audit completed. See `docs/PHASE_1_3D_AUDIT.md` for verified findings and remaining validation items.
- **Phase 2:** Warehouse simulator, event recording, immutable state snapshots, 2D SVG rendering, and an interactive Three.js warehouse viewer are implemented. The Gradio demo streams simulator snapshots into a live 3D view during an episode. The viewer supports 3D orbit/zoom, 2D inspection, item selection, retrieval-queue and capacity details, and recorded playback.
- **Phase 3:** Masked Double DQN, replay buffer, training loop, checkpointing, and held-out evaluation implemented. A trained checkpoint must be generated locally; no unvalidated weights are committed.
- **Phase 4:** Interactive Gradio application is provided for baseline and optional trained-DQN demonstrations.

## Project structure

```
environment/     Simulator, events, item/stack models, metrics
agents/          Agent interfaces and masked DQN
baselines/       Random, First Fit, ERF, Min Height, Improved Greedy
training/        Replay buffer, DQN training and evaluation
evaluation/     Episode runner and statistical reporting
visualization/   Event recording, 2D SVG and Three.js playback
app.py           Gradio demo entry point
docs/            Phase 1 specifications and design audits
tests/           Automated tests
```

## Phase documentation

- `docs/PHASE_2_IMPLEMENTATION.md` — simulator implementation and validation status.
- `docs/PHASE_2_STRESS_VALIDATION.md` — 450-episode multi-scenario stress check.
- `docs/PHASE_3_EVALUATION.md` — initial DQN test results and limitations.
- `docs/PHASE_4_DEPLOYMENT.md` — Hugging Face Spaces setup and CI deployment.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run tests

```bash
pytest -q
```

## Train DQN

Training defaults to seeds 0–49. Define and record separate training, validation, and test seed sets for each new experiment. See `docs/BENCHMARK_PROTOCOL.md`.

```bash
python -m training.train_dqn --episodes 50 --seed-start 0 --scenario B --output artifacts/dqn_warehouse.pt
```

The command writes a PyTorch checkpoint and per-episode CSV log. Observation V1 is the default. To train with the experimental V2 encoding, add `--observation-version 2`. See `docs/OBSERVATION_V2_DESIGN.md` for the encoding and controlled comparison plan.

## Evaluate on held-out test seeds

```bash
python -m training.evaluate --checkpoint artifacts/dqn_warehouse.pt --scenario B --output artifacts/test_results.csv
```

The legacy evaluator defaults to seeds 200–229. These are historical test seeds and must not be used for tuning or new model selection. Use a new locked test set for each new research cycle. See `docs/BENCHMARK_PROTOCOL.md`.

## Run a paired research benchmark

The research benchmark runs the five heuristic policies on identical scenario and seed combinations. It writes raw episode results, descriptive summaries, paired differences against Improved Greedy, and a run manifest.

```bash
PYTHONPATH=. python -m research_lab.benchmark \
  --scenarios ABC \
  --seeds 30 \
  --seed-start 5000 \
  --items 40
```

Add `--dqn-checkpoint artifacts/dqn_warehouse.pt` to include a trained DQN checkpoint. The runner verifies the checkpoint observation version and records its SHA-256 hash in the manifest. Use `--observation-version 2` for a checkpoint trained with Observation V2; the default is V1. Use `--num-groups` and `--stack-groups 0,1,0,1,...` to benchmark heterogeneous stack compatibility.

Add `--include-counterfactual --rollout-depth 12` to include the cloned-environment counterfactual policy. This can be much slower because it evaluates candidate actions with simulator rollouts.

To compare the learned-score top-k hybrid, first collect labels at the same rollout horizon, train the per-action score model, and then pass its checkpoint to the benchmark:

```bash
python training/collect_counterfactual_labels.py --seeds 30 --items 40 --rollout-depth 12 --scenarios ABC --start-seed 6000 --output artifacts/counterfactual_labels_12.npz
python training/train_counterfactual_score_regression.py --data artifacts/counterfactual_labels_12.npz --holdout-seeds 5 --model extra --output artifacts/counterfactual_score_12.npz
PYTHONPATH=. python -m research_lab.benchmark --scenarios ABC --seeds 30 --seed-start 5000 --items 40 --score-model artifacts/counterfactual_score_12.npz --top-k 3 --rollout-depth 12
```

The score model checkpoint records the training rollout horizon. The hybrid rejects a different inference horizon. If any legal action has no valid model, it falls back to evaluating all legal actions rather than silently excluding that action. Install `requirements-research.txt` before collecting or training score models.

Results are written under `artifacts/research_runs/<run-id>/`. Each run includes raw episode results, descriptive summaries, paired differences, a machine-readable manifest, and `paired_tests.csv` with two-sided Wilcoxon tests and Bonferroni-corrected p-values for reshuffles. Do not tune new policies on historical test seeds 200–229. Read `docs/BENCHMARK_PROTOCOL.md` before interpreting results.

## Six-stage learning and hybrid experiment

The reproducible learning workflow is defined in `.github/workflows/research-learning-experiments.yml`. It runs five independent DQN training seeds and five independent masked-PPO training seeds, selects one checkpoint per algorithm using validation seeds only, collects episode-separated counterfactual labels, trains a learned per-action score model, and compares all methods on a locked test set.

Masked PPO is implemented in `agents/ppo.py` and trained with `python -m training.train_ppo`. The action mask is applied to the categorical policy distribution. The workflow trains on Scenario B and uses separate validation and test seed ranges. The final comparison includes the five heuristic baselines, selected DQN, selected PPO, full counterfactual rollout, and learned-score top-k rollout.

Run the learning workflow from GitHub Actions or let a push to the research branch trigger it. It can take several hours. Model checkpoints, labels, validation reports, and raw comparison results are stored as workflow artifacts and are not committed to Git.

The six stages are:
1. Train five independent DQN checkpoints.
2. Select DQN using validation episodes, then evaluate it on locked test seeds.
3. Collect counterfactual labels by complete episode and train a score model with episode-level holdout.
4. Evaluate the learned-score top-k hybrid at the same rollout horizon used to create its labels.
5. Train and validate five independent action-masked PPO checkpoints.
6. Compare all policies on the same locked test episodes, with paired confidence intervals and corrected significance tests.

See `docs/LEARNING_EXPERIMENT_PLAN.md` for seed allocation, selection rules, and interpretation limits.

## Algorithm Arena

The Gradio app includes an Algorithm Arena section. It runs two selected policies on the same scenario, warehouse dimensions, and episode seed. It returns a metric-difference table and a standalone HTML report with both 3D recordings side by side. Each recording has independent playback controls.

The comparison uses the same initial instance. It does not claim that the two policies make identical decisions or consume identical compute.

## Scenarios

- `A`: no expected retrieval-time information (POMDP setting).
- `B`: noisy expected retrieval-time information (POMDP setting).
- `C`: known retrieval-time information with a finite lookahead window. The window is an approximation to the complete scheduler state, not a strict Markov-state guarantee.

## Hugging Face Spaces

Set the Space SDK to **Gradio** and use `app.py` as the entry point. Upload a trained checkpoint to `artifacts/dqn_warehouse.pt` to enable the DQN option. Without a checkpoint, the demo runs the heuristic baselines only.

## Research program

The current research plan and benchmark rules are maintained separately from the simulator implementation:

- [Research program and hypotheses](docs/RESEARCH_PROGRAM.md)
- [Benchmark and statistical protocol](docs/BENCHMARK_PROTOCOL.md)
- [Prioritized research backlog](docs/RESEARCH_BACKLOG.md)
- [Autonomous research agent architecture](docs/RESEARCH_AGENT_ARCHITECTURE.md)
- [Curated literature map](docs/RESEARCH_LITERATURE_MAP.md)
- [Runtime and reproducibility audit](docs/RESEARCH_REPRODUCIBILITY_AUDIT.md)

The research branch is based on `feature/3d-warehouse-simulation`. These documents do not change simulator behavior.

## Experimental research extensions

Counterfactual rollout experiments and learned-label baselines are documented separately. These are research-only and are not enabled in the demo.

- [Counterfactual rollout pilot](docs/COUNTERFACTUAL_PLACEMENT_EXPERIMENT.md)
- [Rollout horizon comparison](docs/COUNTERFACTUAL_HORIZON_COMPARISON.md)
- [Counterfactual label-learning results](docs/COUNTERFACTUAL_LABEL_LEARNING.md)
- [Counterfactual score regression experiment](docs/COUNTERFACTUAL_SCORE_REGRESSION.md)
- [Counterfactual label collection script](training/collect_counterfactual_labels.py)
- [Counterfactual score regression script](training/train_counterfactual_score_regression.py)
- [Research-only dependencies](requirements-research.txt)

Install research dependencies separately when needed:

```bash
pip install -r requirements-research.txt
```

## Important limitations

- The simulator is a research implementation, not a production warehouse control system.
- Feed-forward DQN is a baseline learner for the partially observable A/B scenarios; recurrent policies may be more suitable.
- Training success does not establish superiority. Use the held-out multi-seed evaluation before making performance claims.
- The finite lookahead buffer in Scenario C does not expose the entire future scheduler queue.


## Blocker-Aware research benchmark

A blocker-aware heuristic is available as `baselines.BlockerAwarePlacement`. It remains research-only. Run paired-seed benchmarks with:

```bash
PYTHONPATH=. python training/evaluate_blocker_aware.py --seeds 30 --items 20
```

Results and interpretation are documented in `docs/BLOCKER_AWARE_EXPERIMENT.md`. This policy is not enabled in the Gradio demo because it has not shown robust gains across scenarios and item sizes.


- [Observation representation audit](docs/OBSERVATION_REPRESENTATION_AUDIT.md)
- [Observation V2 design and experiment protocol](docs/OBSERVATION_V2_DESIGN.md)

### Evaluation integrity update

Counterfactual model validation now uses scenario-stratified episode-level holdout. Earlier decision-level validation metrics may be optimistic and should be treated as exploratory. See `docs/EPISODE_LEVEL_EVALUATION_AUDIT.md`.
