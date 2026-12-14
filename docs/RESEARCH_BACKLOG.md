# Warehouse Research Backlog

This backlog maps the current codebase and literature to controlled experiments. Status refers to repository evidence, not a claim that an experiment is complete or scientifically conclusive.

## P0 — Reproducibility and benchmark integrity

### R0.1 Reproduce the historical baseline
**Status:** Required.

Run the five heuristics on the same new, locked episode seeds in A, B, and C. Save raw metrics and runtime. Verify all episodes complete.

Acceptance:
- Identical environment configuration across policies.
- Paired episode keys.
- Zero unexplained incomplete episodes.
- Raw results and manifest saved.

### R0.2 Audit no-action and terminal handling
**Status:** Required.

Review `training/train_dqn.py`, `training/evaluate.py`, `evaluation/runner.py`, and `training/compare_observation_versions.py`. Align their handling of reset-terminal states, empty action masks, and truncated episodes. Add regression tests.

Acceptance:
- No evaluator silently exits an incomplete episode.
- Every episode records terminal/truncated status and reason.
- Training and evaluation use the same environment transition semantics.

### R0.3 Lock a new benchmark split
**Status:** Required.

Do not tune on historical test seeds 200–229. Define new train, validation, and test episode keys. Keep all decisions from an episode in one split.

## P1 — Learned cost estimation and hybrid search

### R1.1 Re-evaluate counterfactual score regression
**Status:** Existing exploratory code and small held-out tests.

Current implementation: `training/collect_counterfactual_labels.py`, `training/train_counterfactual_score_regression.py`, and `training/episode_split.py`.

Hypothesis: predicting the downstream cost of every legal action gives a more useful ranking signal than imitating only the oracle-selected action.

Required changes:
- Collect more episodes per scenario.
- Increase held-out episode count.
- Save per-action predictions and residuals.
- Report per-scenario regret and rank correlation.
- Compare against Improved Greedy and full rollout.
- Record model fit and inference latency.

### R1.2 Learned-score top-k rollout
**Status:** Implemented in the research branch; CI and benchmark evidence pending.

Implementation: `agents/hybrid_counterfactual.py` provides `HybridScoreRollout`. The benchmark runner accepts `--score-model` and `--top-k`. The label collector and score-regression trainer now persist the rollout horizon and source metadata. The policy rejects horizon mismatches and falls back to full legal-action rollout if any legal action lacks a valid model.

Pipeline:
1. Score every legal action with the learned per-action cost model.
2. Select the top-k candidates.
3. Clone the simulator only for those candidates.
4. Run the same continuation policy and horizon.
5. Choose the lowest measured rollout cost.

Compare k = 1, 2, 3, and all legal actions. Use the same episode seeds and rollout horizon. Treat the learned cost as a surrogate: validate its ranking regret against exact costs on tractable small instances when the R3.1 solver is available.

Primary outputs:
- Reshuffles.
- Regret relative to full rollout.
- Mean and p95 decision latency.
- Rollout count per decision.
- Failure and completion metrics.

A hybrid is useful only if it reduces compute while retaining decision quality.

### R1.3 Counterfactual horizon and continuation ablation
**Status:** Existing pilot; incomplete evidence.

Compare:
- Short fixed horizon.
- Medium fixed horizon.
- Full episode.
- Improved Greedy continuation.
- Alternative continuation policies.

Do not compare horizons on different seed sets. Measure runtime scaling with items and legal action count.

### R1.5 Masked PPO baseline
**Status:** Proposed; high priority based on warehouse literature.

A real-warehouse dynamic storage assignment study reports that action-masked PPO learned more effectively than DQN in its setting. This is not proof that PPO will win in our simulator, but it makes PPO a necessary controlled baseline before we add graph encoders.

Experiment:
- Use the same observation semantics and action mask as DQN.
- Keep reward, simulator, training scenarios, and evaluation episodes fixed.
- Compare PPO and DQN across at least five independent training seeds.
- Compare both against Improved Greedy and the other heuristic baselines.
- Report sample efficiency, final performance, training stability, inference latency, and variance across training seeds.
- Audit the Gymnasium / Stable-Baselines3 / sb3-contrib version compatibility before adding dependencies. A custom PPO implementation is an alternative if the maskable implementation conflicts with the repository's Gymnasium version.

Acceptance:
- Identical environment and reward definition.
- Correct action masking in both training and inference.
- No test-seed use for hyperparameter selection.
- Paired test metrics and uncertainty intervals.
- Checkpoint and training configuration are reproducible.

### R1.4 Beam search / policy-guided MCTS
**Status:** Proposed.

Use Improved Greedy or a learned score model to order candidate actions. Compare bounded beam search and policy-guided Monte Carlo Tree Search. Apply a transposition/state hash only after defining which simulator fields are required for state equivalence.

Do not add search until the baseline and rollout runtime are measured.

## P2 — Better state representation and learning

### R2.1 Observation V1 vs V2
**Status:** Experiment runner exists; complete results not verified in this audit.

V2 uses one-hot stack-group features and a binary compatibility vector. Compare V1 and V2 with identical training budgets, seeds, architecture, reward, and test episodes. Use multiple training seeds.

### R2.2 Recurrent policy for partial observability
**Status:** Proposed.

Scenarios A and B are partially observable. Test history stacking or a recurrent policy (for example, recurrent PPO or recurrent DQN) against feed-forward DQN and Improved Greedy. Keep the observation and reward ablations separate.

### R2.3 Graph representation
**Status:** Proposed; not yet justified by measured scale.

Candidate graph:
- Stack nodes with capacity, height, and compatibility attributes.
- Item nodes with priority and retrieval-time estimates.
- Membership/containment edges between items and stacks.
- Ordered blocker edges between adjacent items.
- Candidate placement edges from the incoming item to legal stacks.

Compare a simple graph encoder with the current MLP only after the benchmark shows that larger or variable-size layouts expose a real limitation.

### R2.4 Graph-guided search and learned branching
**Status:** Proposed; depends on R3.1.

After an exact small-instance solver exists, investigate graph-based branching and candidate ranking. The target is not only a GNN policy that chooses a stack. It is also a model that helps a search solver decide which candidate or branch to explore first.

Candidate approaches:
- Heterogeneous graph encoder for items, stacks, slots, and blocker relations.
- Graph pointer network to rank legal placement actions.
- Bipartite variable-constraint graph if the exact formulation is MILP.
- GNN-guided branch ordering with the exact solver retaining correctness.

Compare against the current per-action MLP cost model and hand-designed search ordering. Measure node expansions, bound quality, solve time, and final solution cost. A learned brancher must never prune a branch unless the exact solver's valid pruning rule permits it.

## P3 — Exact optimisation and theoretical references

### R3.1 Exact small-instance solver
**Status:** Proposed.

Define a restricted deterministic instance with fixed arrivals, known retrieval schedule, stack capacities, compatibility, and temporary-storage semantics. Build an exact dynamic-programming, branch-and-bound, CP-SAT, or MILP reference. Validate against exhaustive enumeration on the smallest instances. Use exact costs to test how well the current surrogate score-regression model ranks actions; do not assume a learned proxy preserves the true relocation optimum.

Do not use an exact CRP formulation without proving that its assumptions match the simulator.

### R3.2 Lower bounds and admissible heuristics
**Status:** Proposed.

Investigate lower bounds for the remaining unavoidable relocations. If a heuristic is claimed admissible, test it against exact optima on all tractable states.

### R3.3 Robustness under retrieval uncertainty
**Status:** Proposed.

Evaluate stochastic retrieval-time scenarios and risk-sensitive objectives. Compare mean cost with tail metrics such as 90th/95th percentile cost and conditional value at risk. Keep the scenario-generation distribution fixed and documented.

## P4 — Autonomous experiment system

### R4.1 Experiment manifest and runner
**Status:** Proposed.

Create a deterministic command-line interface that reads a config, validates it, executes one experiment, and writes a manifest plus raw results.

### R4.2 Research agents
**Status:** Proposed.

Roles:
- Literature agent: retrieves papers and records DOI, publication status, and claim-level evidence.
- Hypothesis agent: proposes experiments tied to specific code and prior results.
- Experiment agent: writes configuration files only; does not edit simulator code.
- Execution agent: runs approved commands in a resource-limited environment.
- Analysis agent: computes metrics from raw artifacts.
- Verification agent: reruns selected checks and audits report claims.

The agents must not write directly to the benchmark's locked test set, alter historical results, or merge code automatically.

### R4.3 Report generation
**Status:** Proposed.

Generate a report from machine-readable experiment artifacts. Every numerical claim must link to a run ID and source artifact. LLM-written summaries are drafts until the verification step passes.

## P5 — Visual comparison and digital twin

### R5.1 Algorithm Arena
**Status:** Implemented in the research branch; browser validation pending.

Run policies on the same initial state and episode seed. The Gradio app now produces a metric-difference table and a standalone two-pane 3D HTML report. Each pane has independent playback controls; timeline synchronization is not yet implemented. Add decision timeline, compute-cost metrics, and synchronized simulation-time comparison after validating the first version.

### R5.2 Decision explanation
**Status:** Proposed.

Show:
- Legal actions.
- Heuristic score or learned cost estimate.
- Candidates evaluated.
- Predicted versus realised downstream cost.
- Selected action and tie-break reason.

Do not describe post-hoc model explanations as the true internal reasoning of a neural network.

### R5.3 Experiment replay
**Status:** Recorder and playback foundation exists.

Persist immutable episode recordings with policy name, configuration, seed, code revision, and metric summary.

## Research stop conditions

Stop or redesign an experiment when:
- It changes multiple independent variables.
- It leaks test episodes into model selection.
- The simulator fails integrity checks.
- The baseline cannot be reproduced.
- Runtime prevents a meaningful comparison.
- A reported gain is smaller than the uncertainty or operationally irrelevant.
