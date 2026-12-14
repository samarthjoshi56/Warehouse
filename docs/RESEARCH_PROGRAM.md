# Warehouse Optimisation Research Program

**Status:** Research foundation  
**Base:** `feature/3d-warehouse-simulation`  
**Research branch:** `research/warehouse-optimization-lab`

## 1. Research objective

Develop a reproducible decision-support platform for dynamic LIFO warehouse storage and retrieval. The platform must compare classical heuristics, search, mathematical optimisation, learned policies, and hybrid methods under identical simulator conditions.

The objective is not to maximise model complexity. The objective is to reduce operational cost while preserving feasibility, robustness, and acceptable decision latency.

## 2. Exact problem represented by this repository

The current simulator models a dynamic stack-based storage problem:

- Items arrive over time.
- Items are assigned to compatible stacks.
- Only the top item of a stack can be retrieved directly.
- Retrieval events can require temporary relocation of blockers.
- Temporary storage has finite capacity.
- Retrieval-time information varies by scenario.
- The policy chooses a stack for each incoming item.

This problem is closely related to container relocation, block relocation, pre-marshalling, and storage-location assignment. It is not identical to every classical formulation in those areas. In particular, the current simulator combines online arrivals, uncertain retrieval times, stack compatibility, temporary storage, and an event scheduler. Papers that assume a fixed retrieval sequence or a static initial layout must be adapted carefully.

## 3. Current verified foundation

The development branch already contains:

- A Gymnasium-style Python simulator.
- Five heuristic policies: Random, First Fit, Greedy Min Height, Earliest Retrieval First, and Improved Greedy.
- Masked Double DQN with replay buffer and checkpointing.
- Scenarios A, B, and C.
- Observation V1 and experimental V2.
- Counterfactual rollout evaluation using cloned simulator states.
- Counterfactual label collection and per-action score regression.
- Episode-level holdout utilities.
- Deterministic event recording and state snapshots.
- 2D SVG rendering and a Three.js viewer.
- Gradio integration and browser smoke tests.
- A formal 38-case simulator validation matrix.

The Python simulator remains the source of truth. The browser renderer must remain read-only.

## 4. Current evidence and limits

The existing 100-item Scenario B report records the following mean reshuffles on 30 held-out episode seeds:

| Policy | Mean reshuffles |
|---|---:|
| Improved Greedy | 7.67 |
| Greedy Min Height | 8.37 |
| Earliest Retrieval First | 9.23 |
| Random | 10.50 |
| DQN | 12.27 |
| First Fit | 13.57 |

The report also records paired Wilcoxon comparisons in which DQN was worse than every listed baseline after Bonferroni correction. This is the current historical result, not a newly rerun benchmark.

The small counterfactual full-rollout pilot reported 3.533 mean reshuffles against 6.533 for Improved Greedy on 15 paired 30-item scenario-seed cases. This pilot used full-episode cloned-environment rollouts with Improved Greedy continuation. It is computationally expensive and uses privileged simulator access. It is an oracle-style research baseline, not a fair observation-only deployment policy.

Counterfactual score-regression experiments reported promising but exploratory regret values. Their held-out sets contained only two episode seeds per scenario. These results do not establish robust generalisation.

## 5. Main research question

Can a learned cost model reduce the number of expensive counterfactual rollouts required per decision while retaining most of the decision quality of full counterfactual search?

### Hypotheses

- H1: Improved Greedy is a strong, low-cost reference policy.
- H2: Full counterfactual rollout can improve placement decisions on small and medium instances, but its compute cost grows with the number of valid actions and rollout horizon.
- H3: A model trained to predict per-action downstream cost can rank candidate actions better than a model trained only to imitate the selected action.
- H4: A hybrid policy that scores all valid actions cheaply and applies rollouts only to the top-k candidates can approach full-rollout quality at lower latency.
- H5: Better categorical and compatibility features may improve learned cost estimates, but observation changes must be tested independently from reward and architecture changes.

## 6. Research rules

1. Never change simulator dynamics and policy logic in the same experiment.
2. Keep training, validation, and test episode keys separate.
3. Use paired episode seeds when comparing policies.
4. Save raw per-episode results, not only aggregate means.
5. Record code revision, configuration, seeds, dependency versions, hardware, runtime, and checkpoint hash.
6. Report all primary metrics and uncertainty intervals.
7. Do not select the best model using the final test set.
8. Label small pilots as exploratory.
9. Compare decision quality and compute cost together.
10. Do not claim optimality unless an exact solver proves it for the tested instance.
11. Preserve the current best baseline even when a new model is under development.
12. Treat LLM-generated papers, code, hypotheses, and conclusions as untrusted until verified.

## 7. Scope boundaries

The first research cycle stays within the existing stack-placement and retrieval simulator.

The following are later extensions, not part of the current model:

- Robot fleet routing and collision avoidance.
- Aisle-level path planning.
- Multi-robot task allocation.
- Real warehouse-management-system integration.
- Physical equipment control.
- Live sensor ingestion.

These require new state variables, actions, constraints, and benchmarks. They must not be presented as capabilities of the current simulator.

## 8. Research phases

### R0 — Benchmark integrity
Reproduce current baselines, verify episode completion, confirm paired seeds, and lock the benchmark protocol.

### R1 — Search and hybrid policies
Compare Improved Greedy, bounded rollout, beam search, and learned cost ranking. Measure quality-latency trade-offs.

### R2 — Better representations
Compare Observation V1 and V2. Then test graph representations only if a measured limitation remains.

### R3 — Exact small-instance references
Build or integrate an exact solver for restricted small instances. Use it to measure optimality gaps and validate heuristics.

### R4 — Autonomous experiment workflow
Automate configuration generation, execution, analysis, and report drafting. Require independent verification before accepting claims.

### R5 — Digital-twin benchmark interface
Expose identical episodes, synchronized playback, decision explanations, and metric comparisons in the existing viewer.

## 9. First milestone

Complete R0 and run the first controlled R1 experiment:

**Improved Greedy vs full counterfactual rollout vs learned-score top-k rollout.**

The result must include paired episode-level metrics, confidence intervals, runtime per decision, total runtime, and failure counts. No method is promoted based on reshuffle count alone.
