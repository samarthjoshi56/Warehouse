# Six-stage learning and hybrid experiment

## Objective

Test whether learned policies improve the existing warehouse simulator. The reference policy is Improved Greedy. Do not promote a learned policy based on training reward alone.

## Seed allocation

| Purpose | Seed range | Use |
|---|---:|---|
| DQN training | 10000–10059, 10100–10159, 10200–10259, 10300–10359, 10400–10459 | 60 episodes per training seed, Scenario B |
| PPO training | 20000–20059, 20100–20159, 20200–20259, 20300–20359, 20400–20459 | 60 episodes per training seed, Scenario B |
| Validation | 7000–7019 | Select one checkpoint per algorithm |
| Counterfactual label collection | 30000–30009 per scenario | Training data for the score model; 20 items, rollout horizon 6 |
| Final locked test | 8000–8029 per scenario | One final comparison; 40 items |

The validation set is used for checkpoint selection. The locked test set is not used for training, model selection, or threshold tuning. The counterfactual score trainer also reserves two complete episode seeds per scenario as its internal episode-level holdout.

## Stage 1 — DQN

Train five independent masked Double-DQN models. Each run has its own random seed and checkpoint. The workflow retains all five checkpoints and episode logs.

## Stage 2 — DQN validation and test

Select the checkpoint with the lowest mean reshuffle count on Scenario B validation episodes. Compare the selected checkpoint with Improved Greedy on the same validation seeds. Use return only as a deterministic tie-breaker. The selected checkpoint is then included in the final locked test benchmark across A/B/C.

The selected model's validation score is not an unbiased estimate of generalisation. Use only the locked test result for final claims.

## Stage 3 — Counterfactual labels

Collect per-action rollout costs using complete episodes. Keep all decisions from one episode together when splitting train and holdout data. Train one score regressor per action. The primary target is the number of reshuffles observed over the configured rollout horizon.

The current workflow uses a six-placement rollout horizon. Do not compare a model trained at one horizon with a hybrid rollout at another horizon.

## Stage 4 — Learned-score top-k hybrid

The learned model ranks legal actions. The hybrid then verifies the top three candidates with simulator rollouts. If any legal action has no valid model prediction, the hybrid falls back to all legal actions. The final benchmark records rollout count, fallback count, decision latency, and episode duration.

This is a search accelerator experiment. It is not a learned policy that acts without simulator access.

## Stage 5 — Masked PPO

Train five independent PPO actor-critic models. The policy distribution masks invalid stack actions before sampling. Use Generalised Advantage Estimation and clipped PPO updates. Select one checkpoint using the same validation episodes as DQN.

The first PPO implementation is a feed-forward baseline. It does not solve partial observability. A recurrent policy is a separate research question.

## Stage 6 — Locked comparison

The final benchmark compares:
- Random
- First Fit
- Greedy Min Height
- Earliest Retrieval First
- Improved Greedy
- Selected DQN
- Selected masked PPO
- Full counterfactual rollout
- Learned-score top-k plus rollout

Every policy receives the same scenario, item count, and episode seed. The benchmark writes raw episode rows, descriptive summaries, paired differences, bootstrap intervals, Wilcoxon tests, and Bonferroni-adjusted p-values.

## Interpretation rules

1. Report each scenario separately.
2. Report completion, failed items, unplaced items, retrieval delay, and reshuffles.
3. Report latency and rollout count with quality metrics.
4. A model that beats the baseline only on validation is not a successful result.
5. A lower reshuffle count is not sufficient if the method increases failures or causes incomplete episodes.
6. The learned-score model's action-ranking regret is an auxiliary metric. The final hybrid episode benchmark is the operational comparison.
7. Keep all generated checkpoints, labels, and benchmark artifacts in CI artifacts. Do not commit model binaries or generated datasets.

## Known limits

- DQN and PPO are initially trained on Scenario B. Their results on A and C measure transfer, not scenario-specific optimal training.
- Counterfactual labels use 20-item episodes; the final operational benchmark uses 40-item episodes. This tests transfer across instance size.
- The score-model internal holdout is for model diagnostics. It does not replace the final locked policy benchmark.
- The first run is a research baseline, not production validation.
