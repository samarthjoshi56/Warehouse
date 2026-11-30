# Phase 1.3 simulator validation matrix

**Source specification:** `TESTING_STRATEGY.md`, version 1.3, recovered from the project's `smart-warehouse-complete-current.zip` archive.

**Scope:** 21 unit cases, 8 integration cases, and 9 edge cases. This is the 38-case simulator matrix. The test names below map the formal case IDs to executable pytest tests in the current repository.

## Unit tests

| ID | Executable test | Coverage |
|---|---|---|
| UT-01 | `test_ut01_empty_warehouse_has_empty_stacks_and_temp_storage` | Empty stacks and temporary storage |
| UT-02 | `test_ut02_full_warehouse_has_no_valid_action` | Full capacity and empty action mask |
| UT-03 | `test_ut03_valid_placement_updates_stack_and_item_status` | Placement state and item metadata |
| UT-04 | `test_ut04_placement_into_full_stack_is_rejected_without_mutation` | Full-stack action rejection |
| UT-05 | `test_ut05_incompatible_stack_is_rejected_without_mutation` | Compatibility enforcement |
| UT-06 | `test_ut06_stack_height_never_exceeds_capacity` | Stack capacity boundary |
| UT-07 | `test_ut07_top_item_retrieval_has_zero_reshuffles` | Top-item retrieval |
| UT-08 | `test_ut08_bottom_item_retrieval_counts_and_restores_blockers` | Bottom-item retrieval and blocker count |
| UT-09 | `test_ut09_four_blockers_are_counted_and_conserved` | Multi-blocker retrieval |
| UT-10 | `test_ut10_full_temp_storage_rejects_blocked_retrieval_atomically` | Temporary-storage capacity |
| UT-11 | `test_ut11_duplicate_item_id_is_rejected_across_warehouse_locations` | Duplicate item prevention |
| UT-12 | `test_ut12_item_conservation_holds_after_each_episode_step` | Conservation invariant |
| UT-13 | `test_ut13_restoration_uses_reverse_urgency_order_and_priority_tie_break` | Restoration order and priority tie-break |
| UT-14 | `test_ut14_reward_penalises_reshuffles_once_not_again_at_terminal` | Reward accounting and no double penalty |
| UT-15 | `test_ut15_improved_greedy_prefers_lifo_compatible_top` | Improved Greedy ordering compatibility |
| UT-16 | `test_ut16_actual_retrieval_time_does_not_change_partial_observation` | Hidden actual-time information |
| UT-17 | `test_ut17_urgency_key_is_a_total_deterministic_order` | Total urgency ordering |
| UT-18 | `test_ut18_improved_greedy_handles_five_extreme_states` | Numerical safety |
| UT-19 | `test_ut19_default_compact_observation_is_exactly_35_values` | Observation shape and normalization |
| UT-20 | `test_ut20_restoration_reverses_full_urgency_key_including_item_id` | Equal-time, equal-priority ID tie-break |
| UT-21 | `test_ut21_dormant_bypasses_do_not_increment_feasible_dispatch_counter` | K_defer counts feasible dispatch attempts only |

UT-16 through UT-20 are in `tests/test_spec_regressions.py`. The other unit cases are in `tests/test_phase13_formal_matrix.py`.

## Integration tests

| ID | Executable test | Coverage |
|---|---|---|
| IT-01 | `test_it01_five_sequential_arrivals_are_placed` | Sequential arrivals and placements |
| IT-02 | `test_it02_placement_then_middle_retrieval_preserves_other_items` | Placement followed by retrieval |
| IT-03 | `test_it03_four_item_retrieval_moves_exactly_two_blockers` | Retrieval with reshuffling |
| IT-04 | `test_it04_interleaved_arrival_and_retrieval_episode_conserves_items` | Interleaved event sequence |
| IT-05 | `test_it05_complete_episode_finishes_and_reports_finite_metrics` | Complete episode execution |
| IT-06 | `test_it06_simultaneous_retrieval_precedes_arrival_deterministically` | Same-time priority and deterministic trace |
| IT-07 | `test_it07_full_100_item_episode_completes_with_valid_metrics` | 100-item completion and metric integrity |
| IT-08 | `test_it08_non_preemptive_retrieval_pools_intermediate_events` | Multi-step clock and intermediate event pooling |

IT-07 is in `tests/test_spec_regressions.py`. The other integration cases are in `tests/test_phase13_formal_matrix.py`.

## Edge cases

| ID | Executable test | Coverage |
|---|---|---|
| EC-01 | `test_ec01_full_stack_rejects_arrival_and_records_failure` | Full warehouse on arrival |
| EC-02 | `test_ec02_incompatible_stack_is_not_used_when_other_group_is_free` | No compatible placement |
| EC-03 | `test_ec03_empty_temp_storage_handles_zero_and_positive_capacity` | Empty temporary storage at retrieval |
| EC-04 | `test_ec04_full_temp_storage_defers_without_overflow` | Full temporary storage |
| EC-05 | `test_ec05_identical_retrieval_times_complete_deterministically` | Equal retrieval timestamps |
| EC-06 | `test_ec06_earliest_retrieval_first_falls_back_when_estimate_is_missing` | Missing retrieval estimates |
| EC-07 | `test_ec07_duplicate_retrieval_of_completed_item_raises_without_side_effects` | Unavailable retrieval target |
| EC-08 | `test_ec08_repeated_feasible_dispatch_failures_terminate_at_k_defer` | Bounded feasible-dispatch failure handling |
| EC-09 | `test_ec09_deferred_blocked_retrieval_does_not_starve_feasible_direct_retrieval` | Resource-aware bypass and starvation prevention |

All edge-case tests are in `tests/test_phase13_formal_matrix.py`.

## Specification-to-implementation notes

The original v1.3 document describes a few behaviours that differ from the current simulator API. Tests preserve the simulator's documented mechanics and verify equivalent safety outcomes:

1. Retrieval restores blockers immediately after extracting the target. UT-08 and UT-09 therefore verify exact reshuffle counts, target removal, blocker conservation, and the final restored state. They do not require blockers to remain in temporary storage after the operation completes.
2. When an arrival has no compatible stack, `WarehouseEnv` records `item_failed`, increments failure metrics, and continues scheduling. EC-01 verifies this failure record and verifies that no stack overflows; it does not require the reset/arrival path to raise `NoValidPlacementError`.
3. EC-08 counts only actual feasible dispatch attempts. A resource-infeasible event remains dormant and does not consume K_defer. Repeated typed dispatch failures are bounded by `max_feasible_dispatch_failures` and end in an `unretrievable` item state.
4. IT-08 checks the non-preemptive duration for three blockers: (2b+1=7) ticks. A direct retrieval due during that interval is processed after the first operation, and the waiting arrival is made current after the due retrieval pool is drained.

## Runtime dependency pins

The runtime dependency pins are based on the successful CI installation resolved on Python 3.11:

| Package | Pin |
|---|---:|
| NumPy | `2.4.6` |
| Gymnasium | `1.4.0` |
| PyTorch | `2.15.0` |
| Gradio | `6.32.0` |
| SciPy | `1.17.1` |

Test-only pins are in `requirements-test.txt`: pytest 9.2.0, pytest-cov 7.1.0, and Playwright 1.65.2. CI installs the CPU PyTorch wheel, installs both requirement files, runs `pip check`, asserts the exact runtime versions, and then runs compilation and pytest.

**Validation status:** GitHub Actions run [#169](https://github.com/samarthjoshi56/Warehouse/actions/runs/46459576841) passed 126 collected tests, including all 38 formal cases. It also passed `pip check` and confirmed NumPy 2.4.6, Gymnasium 1.4.0, PyTorch 2.15.0+cpu, Gradio 6.32.0, and SciPy 1.17.1. Run #170 adds an explicit exact-version assertion to CI.
