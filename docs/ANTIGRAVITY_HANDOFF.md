# Antigravity Handoff — Smart Warehouse RL Agent

**Repository:** `samarthjoshi56/Warehouse`  
**Default branch:** `main`  
**Starting revision:** `23fa9b0` (handoff prepared after the five-seed workflow default change)  
**Project goal:** Validate the warehouse simulator and determine whether DQN Observation V2 improves on V1 and the existing heuristic baselines.

## 1. Current verified state

- Warehouse simulator, event handling, temporary storage, restoration, and five heuristic baselines are implemented.
- Masked Double DQN, checkpointing, replay-buffer persistence, and held-out evaluation are implemented.
- Observation V1 remains the default. Observation V2 is opt-in.
- V2 changes categorical group representation and incoming-item compatibility encoding. It does not intentionally change simulator mechanics or reward.
- A paired V1/V2 experiment runner and a manual GitHub Actions workflow exist.
- Latest verified CI before this handoff: commit `a7a5433`, run `44949247425`, test job passed. Deploy job was skipped because Hugging Face secrets were missing.
- Workflow default was then changed to five training seeds in commit `23fa9b0`. Verify its CI before making further edits.
- No trained DQN checkpoint is committed. Checkpoints and experiment outputs are generated locally or as workflow artifacts.
- Counterfactual, blocker-aware, imitation, and score-regression methods remain research-only. Existing evidence does not justify promoting them.

## 2. First priority: run the controlled V1/V2 experiment

Use the existing runner. Do not rewrite the experiment or add a new agent before obtaining a clean result.

Recommended primary run (Scenario B):
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch
pip install -r requirements.txt
PYTHONPATH=. python -m training.compare_observation_versions \
  --scenario B \
  --episodes 100 \
  --train-seeds 5 \
  --eval-seeds 30 \
  --seed-start 0 \
  --output-dir artifacts/observation_v1_v2
```

The runner trains V1 and V2 for each paired training seed and evaluates both on the same held-out seeds 10000–10029. Training seed blocks are disjoint. Do not change those seed rules during the primary comparison.

Expected outputs:
- `paired_evaluation.csv`
- `summary.json`
- `paired_differences.json`
- Per-version, per-training-seed evaluation CSVs
- Checkpoints, replay buffers, and per-run config JSON files

The GitHub Actions workflow can run the same experiment from **Actions → Observation V1 vs V2 experiment → Run workflow**. It now defaults to five training seeds. The workflow timeout is six hours. Use a local machine if the workflow times out.

## 3. Required result analysis

Use reshuffles as the primary metric. Lower is better.

Report, for V1 and V2:
- Mean and standard deviation of reshuffles.
- Paired V2-minus-V1 differences for each training seed.
- The existing per-training-seed bootstrap confidence intervals across evaluation seeds.
- Variation across the independent training seeds. Do not treat 150 evaluation episodes as 150 independent training runs.
- Retrieved, failed, unplaced, total retrieval delay, return, and runtime.
- Any incomplete episodes, missing metrics, or seed-pairing errors.

A negative V2-minus-V1 reshuffle difference favours V2. A positive difference favours V1.

Do not claim an improvement from training reward alone. Do not promote V2 if the result is mixed across training seeds. Consider a stronger statistical summary across training seeds before making a final claim; the current JSON reports mean and standard deviation across training seeds but does not calculate a confidence interval across training seeds.

After Scenario B, run the same controlled comparison for Scenarios A and C if compute permits. Keep the same protocol and record each scenario separately. Do not pool scenarios into one score.

## 4. Audit items before changing algorithms

Inspect these points and add tests where needed:

1. **Episode completion:** Confirm that the comparison evaluator never exits an episode early when the action mask is empty. Verify terminal and truncated episodes explicitly.
2. **Metric validity:** Confirm every evaluated episode has a finite `runtime_seconds` value and a valid terminal metric record.
3. **Configuration parity:** Confirm V1 and V2 use the same simulator configuration, DQN hyperparameters, model seed, training episode seeds, and evaluation seeds.
4. **Checkpoint validation:** Confirm the checkpoint observation-version metadata is checked before inference.
5. **Resume behaviour:** Confirm replay-buffer and optimizer state resume correctly. Do not use resume for the paired experiment unless both versions resume from equivalent states.
6. **Statistical reporting:** Add a training-seed-level uncertainty interval if the analysis supports a defensible method. Keep evaluation-seed uncertainty separate from training-seed variability.
7. **Reproducibility:** Preserve raw CSVs, config JSON, exact commit SHA, Python/package versions, and command used for every run.

Do not modify warehouse mechanics, reward weights, or baseline logic as part of the V1/V2 comparison. Those changes would invalidate the controlled experiment.

## 5. Remaining project work, in priority order

### P0 — Experimental evidence
- Run the five-seed, 30-evaluation-seed V1/V2 comparison.
- Audit episode completion and metric validity.
- Analyse paired results and document a clear V1/V2 decision.
- Repeat for A and C after the primary B run.

### P1 — Baseline and simulator validation
- Re-run the current five heuristic baselines on a fresh, documented set of seeds.
- Confirm item conservation, stack capacity, compatibility, LIFO retrieval, temporary-storage limits, and event ordering.
- Compare simulator tests against the full Phase 1 specification. The README says some Phase 1 documents are not synchronized to this branch; locate and restore the authoritative specifications before claiming full specification coverage.
- Keep the best heuristic as the performance reference.

### P2 — Model work, only after P0
- If V2 has a repeatable gain, keep it opt-in until a final held-out comparison supports promotion.
- If V2 does not help, keep V1 as default and document the negative result.
- Only then decide whether to test recurrent policies, history stacking, or a different RL method. Scenario A/B are partially observable; Scenario C has only finite lookahead.
- Do not promote counterfactual or blocker-aware experiments without repeatable gains across scenarios and item sizes.

### P3 — Demo and deployment
- Run the Gradio app locally and validate all five heuristic policies.
- Train and validate a checkpoint before presenting DQN as a useful policy.
- Hugging Face deployment requires repository secrets `HF_TOKEN` and `HF_SPACE_ID`. Do not claim deployment until the deploy job actually pushes successfully.
- Check whether the Space needs a trained checkpoint and ensure the artifact is supplied through a suitable storage path.

### P4 — Project quality
- Update README status and phase documents from measured evidence.
- Document exact commands, environment, seed ranges, metrics, limitations, and results.
- Keep generated checkpoints, replay buffers, and large experiment artifacts out of normal source commits unless there is a clear reason to version them.

## 6. Working rules

- Start from the latest `main`; do not use an old local archive as the source of truth.
- Inspect the current code and tests before editing.
- Make small, reviewable commits.
- Add regression tests for every correctness fix.
- Run `python -m compileall -q .` and `PYTHONPATH=. python -m pytest -q`.
- Report actual test and CI results. Never state that a test passed unless it ran.
- Do not change multiple experimental variables in one comparison.
- Preserve failed and inconclusive results. Do not hide them or select only favourable seeds.
- Do not commit secrets, local virtual environments, or generated model checkpoints.

## 7. First task for the coding agent

1. Pull the latest `main`.
2. Verify the workflow-default commit and CI.
3. Audit the V1/V2 evaluator for episode termination and runtime metric validity.
4. Add tests for any confirmed defect.
5. Run the controlled Scenario B experiment with five training seeds and 30 evaluation seeds.
6. Produce a concise results report and recommend whether to retain V1 or continue evaluating V2.

Do not start new algorithm experiments until the controlled comparison is complete.
