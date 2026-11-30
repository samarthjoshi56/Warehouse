# Phase 2 — Simulator Implementation

**Status:** Initial implementation complete. The full 38-case Phase 1.3 simulator validation matrix is implemented and passed in GitHub Actions.

## Implemented modules

| Module | Responsibility |
|---|---|
| `environment/config.py` | Typed warehouse and reward configuration |
| `environment/item.py` | Item state, compatibility, urgency ordering |
| `environment/stack.py` | Bounded LIFO stack |
| `environment/temp_storage.py` | Fixed-capacity temporary storage |
| `environment/events.py` | Arrival and retrieval event records |
| `environment/episode.py` | Seeded episode and schedule generation |
| `environment/retrieval.py` | Blocker movement, target retrieval, deterministic restoration |
| `environment/state.py` | Agent-visible observation tensors |
| `environment/warehouse.py` | Gymnasium-style reset/step API, scheduler, reward and conservation checks |
| `environment/metrics.py` | Operational metrics independent of reward |
| `visualization/recorder.py` | Ordered physical-transition events and immutable state snapshots for replay |
| `visualization/renderer_2d.py` | Dependency-free SVG rendering of a recorded warehouse snapshot |
| `visualization/renderer_3d.py` | Three.js interactive 3D episode playback from recorded snapshots |
| `baselines/strategies.py` | Five baseline placement policies |

## Important simulator behaviour

- Stack placement and retrieval follow LIFO rules.
- Blockers move to temporary storage before the target item is retrieved.
- Restoration processes blockers in descending urgency-key order.
- Infeasible retrieval events are deferred so smaller feasible events can proceed.
- The action mask blocks full or incompatible stacks.
- The simulator checks item conservation after state transitions.
- Retrieval reward includes success reward, reshuffle cost, and delay cost.

## Validation completed

- Stack and temporary-storage capacity tests.
- Observation shape checks.
- Invalid-action rejection.
- Small end-to-end episodes with item-conservation checks.
- Blocker count and retrieval reward checks.
- Baseline action-mask checks.
- DQN action-mask and replay-buffer checks.
- Statistical summary checks.

The current repository contains 19 test modules plus `conftest.py`. GitHub Actions run [#169](https://github.com/samarthjoshi56/Warehouse/actions/runs/46459576841) collected and passed **126 tests**. The 38 formal Phase 1.3 cases are mapped to executable tests in `docs/PHASE_1_3_VALIDATION_MATRIX.md`. Parametrized tests expand the collected count beyond the directly declared test functions.

## Visual recording status

- The recorder starts with an initial full-state snapshot at reset.
- Placement, failed arrival, blocker relocation, target retrieval, and restoration transitions are recorded after each physical state change.
- Each event stores a sequence number, simulator time, item metadata, source, destination, and a resulting state snapshot.
- The recorder exports a JSON-serialisable document with schema version 1.
- The 2D renderer converts a recorded snapshot into standalone SVG.
- The Three.js renderer creates a 3D scene from recorded snapshots. It provides play/pause, step forward/back, frame seeking, playback speed, camera orbit, and zoom. During continuous playback, it interpolates the event item's position between the previous and next snapshots.
- Browser validation uses Playwright with headless Chromium and software WebGL. It confirms that the scene creates a visible canvas, playback advances to the next frame, and the page has no uncaught JavaScript errors.
- The Gradio integration test runs a seeded 100-item Scenario C episode, checks that all 100 items are retrieved with no failures or unplaced items, and enforces a 20 MiB HTML replay size ceiling.
- GitHub Actions run [#169](https://github.com/samarthjoshi56/Warehouse/actions/runs/46459576841) completed successfully: Python compilation passed and pytest reported **126 passed**. This run included the browser smoke test, 100-item replay test, and 38-case simulator matrix.
- The Gradio demo now returns an interactive HTML playback file with the episode metrics. Open the downloaded file in a browser to use the 3D controls.
- Three.js and OrbitControls load from jsDelivr. The 3D view therefore requires browser network access to that CDN.
- The latest verified feature-branch CI run (#169) passed Python compilation and all 126 pytest tests, including browser-level WebGL, 100-item replay checks, and the formal simulator matrix. The deployment job was skipped for the pull-request event, as intended.
## Known limitations

1. Scenario C exposes a finite lookahead buffer, not the complete future scheduler state. It is an approximation, not a strict MDP guarantee.
2. Scenarios A and B are partially observable. The current DQN is feed-forward and does not use recurrent state or frame stacking.
3. The bounded dispatch-failure policy counts only feasible dispatch attempts. Resource-infeasible events remain dormant and can be bypassed. The formal retry and starvation cases are covered by UT-21, EC-08, and EC-09.
4. The simulator does not implement the full arrival/retrieval distributions and initial-occupancy controls described in the experimental design.
