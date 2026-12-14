# Warehouse Benchmark Protocol

**Status:** Proposed protocol for all new research runs.

## 1. Evaluation units

The independent evaluation unit is a complete episode identified by:

`(scenario, environment_seed, warehouse_configuration)`

Individual decisions within one episode are correlated. Do not split decisions from the same episode across training and validation sets.

## 2. Policy set

Every primary benchmark should include:

1. Random.
2. First Fit.
3. Greedy Min Height.
4. Earliest Retrieval First.
5. Improved Greedy.
6. Masked Double DQN, when a checkpoint is available.
7. CounterfactualGreedy with a stated rollout horizon.
8. Learned per-action cost ranking.
9. Hybrid learned-score plus top-k rollout.

Add exact or mathematical optimisation references only when the formulation matches the simulator assumptions.

## 3. Scenario set

- A: expected retrieval-time information is unavailable to the policy.
- B: expected retrieval-time information is noisy.
- C: the policy receives a finite retrieval schedule lookahead.

Report each scenario separately. Do not combine scenarios into one headline number without also reporting the per-scenario results.

## 4. Instance sizes

Use a staged scale:

- Small: 20 items.
- Medium: 40 items.
- Full: 100 items.
- Stress: larger sizes only after simulator limits and runtime are measured.

Keep stack count, stack height, temporary capacity, group count, explicit per-stack group compatibility, observation version, and timing distributions in the experiment configuration. The research runner exposes `--num-groups` and `--stack-groups`. Do not compare results from different configurations as if they were paired.

## 5. Seed protocol

For each experiment, define disjoint seed ranges before execution:

- Training seeds: model fitting only.
- Validation seeds: model selection and hyperparameter selection.
- Test seeds: final evaluation only.

Use at least 30 paired test episodes per scenario for initial policy comparisons. Increase the sample size when paired confidence intervals are too wide or the result is close to zero. For stochastic training methods, use multiple independent training seeds. A practical first pass is five training seeds; report variation across training runs as well as episode variation.

Do not tune on the historical DQN test seeds 200–229. Keep those results as a historical benchmark only. Define new locked test ranges for new experiments.

## 6. Primary and secondary metrics

### Primary metric

- Total reshuffles per completed episode.

### Operational metrics

- Reshuffles per successfully retrieved item.
- Retrieved items.
- Failed items.
- Unplaced items.
- Unretrievable items, if separately available.
- Total retrieval delay.
- Episode completion rate.
- Temporary-storage peak occupancy.
- Invalid action count.

### Compute metrics

- Total wall-clock episode time.
- Mean and p95 policy decision latency.
- Total rollout evaluations and hybrid fallback decisions.
- Mean number of candidate evaluations per decision.
- Number of simulator clones / rollouts.
- Hybrid fallback decision count when a legal action lacks a valid learned score model.
- Model inference time.
- Peak memory, when available.

A policy that reduces reshuffles but requires impractical compute must be reported as a quality-latency trade-off.

## 7. Statistical reporting

For every policy and scenario, report:

- Number of episodes.
- Mean and standard deviation.
- Median and interquartile range.
- 95% confidence interval for the mean.
- Paired per-seed differences against Improved Greedy.
- A paired test selected before examining results.

Use paired bootstrap confidence intervals for mean paired differences. The primary inferential test is a two-sided Wilcoxon signed-rank test on per-seed reshuffle differences. Exclude zero differences using the Wilcox zero method. Apply Bonferroni correction across all non-reference policy comparisons within each scenario. If every paired difference is zero, report p=1.0. Report both raw and adjusted p-values. Do not change the test or correction after inspecting test results.

Report effect size and interval, not only a p-value. A statistically detectable change can still be operationally negligible.

## 8. Completion and integrity checks

Every run must verify:

- All items are accounted for.
- No stack exceeds capacity.
- Temporary storage never exceeds capacity.
- Every selected action is legal.
- The episode reaches a terminal or explicitly documented truncated state.
- Retrieved, failed, pending, and stored counts reconcile.
- No policy silently stops when no placement action is available.
- Metrics are finite and consistent.

The evaluator must record why an episode stopped. A partial episode must not be treated as a successful completion.

## 9. Exact references and lower bounds

For small instances, use exact search or a mathematically equivalent formulation where feasible. Compare heuristic results with the proven optimum.

For larger instances, a lower bound may be useful. Label it as a lower bound, not an optimum.

For cost minimisation:

`optimality_gap_percent = 100 * (policy_cost - reference_cost) / reference_cost`

Use this only when the reference is valid for the same problem definition and the denominator is positive.

## 10. Required experiment artifacts

Each run must save:

- Immutable experiment configuration.
- Git commit SHA.
- Dependency lock or exact package versions.
- Training and evaluation seeds.
- Checkpoint and checkpoint hash.
- Raw episode-level CSV or Parquet.
- Summary metrics.
- Paired differences.
- Confidence intervals and test outputs.
- Runtime measurements.
- Standard output and error logs.
- A machine-readable run manifest.

Never keep only screenshots or aggregate tables.

## 11. Promotion criteria

A new policy can become a candidate default only when:

1. It passes the full simulator integrity checks.
2. It beats or matches Improved Greedy on the predeclared primary metric.
3. The paired confidence interval supports the claimed improvement or non-inferiority.
4. It does not create unacceptable failure, delay, or storage-capacity regressions.
5. Its inference latency is acceptable for the intended use.
6. Its result is reproduced with independent training seeds when learning is involved.
7. Its checkpoint and configuration are reproducible.

The public demo may expose experimental methods, but it must label them as experimental and show their measured status.
