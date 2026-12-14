# Warehouse baseline benchmark results

**Status:** Initial locked-seed baseline evaluation  
**Run:** `20261214T232531Z-0afe7b6d`  
**Commit:** `1b670f2e79709582118778f5f275b458d14730ec`  
**GitHub Actions:** [Run 49418992028](https://github.com/samarthjoshi56/Warehouse/actions/runs/49418992028)

## Experimental setup

- Scenarios: A, B, and C.
- Evaluation seeds: 6000–6029 (30 paired seeds per scenario).
- Items per episode: 40.
- Warehouse: 10 stacks, stack height 5, temporary capacity 10.
- Observation version: V1.
- Policies: Random, First Fit, Greedy Min Height, Earliest Retrieval First, Improved Greedy.
- Total episodes: 450.
- Runtime: approximately 28 seconds on an Intel Xeon 6975P-C host with 4 logical CPUs.
- Python: 3.10.22. NumPy: 2.2.6. PyTorch: 2.13.0+cpu.

All 450 episodes completed. The run recorded zero failed items and zero unplaced items.

## Mean results

Lower reshuffle counts and lower retrieval delay are better.

| Scenario | Policy | Mean reshuffles | Mean retrieval delay |
|---|---|---:|---:|
| A | Improved Greedy | 9.83 | 0.0 |
| A | Greedy Min Height | 9.83 | 0.0 |
| A | Random | 11.50 | 0.0 |
| A | First Fit | 13.80 | 0.0 |
| A | Earliest Retrieval First | 13.80 | 0.0 |
| B | Improved Greedy | 8.67 | 354.2 |
| B | Earliest Retrieval First | 9.40 | 377.6 |
| B | Greedy Min Height | 10.17 | 418.5 |
| B | Random | 10.97 | 457.7 |
| B | First Fit | 13.43 | 586.1 |
| C | Improved Greedy | 6.17 | 254.9 |
| C | Earliest Retrieval First | 8.50 | 341.8 |
| C | Greedy Min Height | 9.47 | 386.1 |
| C | Random | 10.73 | 440.7 |
| C | First Fit | 13.17 | 580.4 |

## Paired primary tests

The primary metric is reshuffles per episode. Each policy is compared with Improved Greedy on identical seeds. The test is a two-sided Wilcoxon signed-rank test. Bonferroni correction is applied across the four non-reference policy comparisons within each scenario.

Positive differences mean the compared policy produced more reshuffles than Improved Greedy.

| Scenario | Policy | Mean paired difference | 95% bootstrap CI | Adjusted p-value |
|---|---|---:|---:|---:|
| A | Earliest Retrieval First | +3.97 | [2.83, 5.00] | 0.000124 |
| A | First Fit | +3.97 | [2.83, 5.03] | 0.000124 |
| A | Greedy Min Height | 0.00 | [0.00, 0.00] | 1.000 |
| A | Random | +1.67 | [0.63, 2.53] | 0.00332 |
| B | Earliest Retrieval First | +0.73 | [-0.10, 1.57] | 0.311 |
| B | First Fit | +4.77 | [3.70, 5.80] | 0.0000148 |
| B | Greedy Min Height | +1.50 | [0.87, 2.17] | 0.00166 |
| B | Random | +2.30 | [1.27, 3.23] | 0.000931 |
| C | Earliest Retrieval First | +2.33 | [1.63, 3.07] | 0.0000603 |
| C | First Fit | +7.00 | [6.13, 7.83] | 0.00000639 |
| C | Greedy Min Height | +3.30 | [2.70, 3.87] | 0.0000106 |
| C | Random | +4.57 | [3.87, 5.20] | 0.0000100 |

## Interpretation

1. Improved Greedy is the strongest baseline in Scenarios B and C.
2. In Scenario A, Improved Greedy and Greedy Min Height produce identical results.
3. In Scenario B, the result for Earliest Retrieval First is not statistically different from Improved Greedy under the predeclared corrected test.
4. In Scenario C, every alternative baseline has a higher reshuffle count than Improved Greedy under the corrected test.
5. No policy produced failed or unplaced items in this experiment.

This benchmark establishes a reproducible baseline. It does **not** show that DQN, the learned-score hybrid, or counterfactual search improves performance. Those methods need separate evaluation with trained checkpoints and the same locked test protocol.

## Artifacts

The GitHub Actions artifact contains:

- `episode_results.csv`
- `summary.csv`
- `paired_differences.csv`
- `paired_tests.csv`
- `manifest.json`

Download the complete artifact from [GitHub Actions run 49418992028](https://github.com/samarthjoshi56/Warehouse/actions/runs/49418992028).
