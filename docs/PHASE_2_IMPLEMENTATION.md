# Phase 2 — Simulator Implementation

**Status:** Initial implementation complete. The full Phase 1 test specification has not yet been implemented or verified.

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

The current repository contains 17 test modules. GitHub Actions run [#149](https://github.com/samarthjoshi56/Warehouse/actions/runs/46455648977) on commit `1622f12f46e080c8016f36e463495c43055a60eb` collected and passed 70 tests. Parametrized tests expand the collected count beyond the directly declared test functions. This is not equivalent to full coverage of every case in the 38-case Phase 1 review specification; the remaining domain edge cases must still be tracked separately.

## Visual recording status

- The recorder starts with an initial full-state snapshot at reset.
- Placement, failed arrival, blocker relocation, target retrieval, and restoration transitions are recorded after each physical state change.
- Each event stores a sequence number, simulator time, item metadata, source, destination, and a resulting state snapshot.
- The recorder exports a JSON-serialisable document with schema version 1.
- The 2D renderer converts a recorded snapshot into standalone SVG.
- The Three.js renderer creates a 3D scene from recorded snapshots. It provides play/pause, step forward/back, frame seeking, playback speed, camera orbit, and zoom. During continuous playback, it interpolates the event item's position between the previous and next snapshots.
- Browser validation uses Playwright with headless Chromium and software WebGL. It confirms that the scene creates a visible canvas, playback advances to the next frame, and the page has no uncaught JavaScript errors.
- The Gradio integration test runs a seeded 100-item Scenario C episode, checks that all 100 items are retrieved with no failures or unplaced items, and enforces a 20 MiB HTML replay size ceiling.
- GitHub Actions run [#149](https://github.com/samarthjoshi56/Warehouse/actions/runs/46455648977) completed successfully: Python compilation passed and pytest reported **70 passed**. This run included the browser smoke test and 100-item replay test.
- The Gradio demo now returns an interactive HTML playback file with the episode metrics. Open the downloaded file in a browser to use the 3D controls.
- Three.js and OrbitControls load from jsDelivr. The 3D view therefore requires browser network access to that CDN.
- The latest verified feature-branch CI run (#149) passed Python compilation and all 70 pytest tests, including browser-level WebGL and 100-item replay checks. The deployment job was skipped for the pull-request event, as intended.
## Known limitations

1. Scenario C exposes a finite lookahead buffer, not the complete future scheduler state. It is an approximation, not a strict MDP guarantee.
2. Scenarios A and B are partially observable. The current DQN is feed-forward and does not use recurrent state or frame stacking.
3. The `max_feasible_dispatch_failures` configuration field is not yet used as a complete retry/deadlock policy.
4. Some temporary-storage deadlock paths terminate with terminal penalties. More targeted edge-case tests are required.
5. The simulator does not implement the full arrival/retrieval distributions and initial-occupancy controls described in the experimental design.
