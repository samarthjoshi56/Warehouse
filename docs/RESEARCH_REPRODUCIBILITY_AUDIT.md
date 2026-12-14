# Research Reproducibility Audit

**Scope:** Cross-check repository documentation against the executable configuration on `feature/3d-warehouse-simulation`.

## 1. Runtime version drift

The current feature-branch files inspected in this audit report report:

| Source | Python | NumPy | PyTorch | Gradio | SciPy |
|---|---:|---:|---:|---:|---:|
| `.github/workflows/test-and-deploy-space.yml` | 3.10 | 2.2.6 | 2.13.0 | 6.32.0 | 1.15.3 |
| `requirements.txt` | — | 2.2.6 | 2.13.0 | 6.32.0 | 1.15.3 |
| README Space metadata | 3.10 | — | — | — | — |
| `docs/PHASE_1_3_VALIDATION_MATRIX.md` | 3.11 (described in text) | 2.4.6 | 2.15.0 | 6.32.0 | 1.17.1 |
| `docs/PHASE_1_3D_AUDIT.md` | 3.11 (described in text) | — | — | — | — |
| Draft PR #2 description | — | 2.4.6 | 2.15.0 | 6.32.0 | 1.17.1 |

The executable workflow and requirements file agree with each other. The phase audit, validation matrix, and draft PR description report a different runtime.

The successful PR #2 validation run is workflow run [46460023729](https://github.com/samarthjoshi56/Warehouse/actions/runs/46460023729). It tested the synthetic PR merge commit `72a5dd8ffb93dcedb6d41822d3ea80694e3e4fcd`, not the current `feature/3d-warehouse-simulation` branch tip. Its job log confirms Python 3.11.18, NumPy 2.4.6, Gymnasium 1.4.0, PyTorch 2.15.0+cpu, Gradio 6.32.0, and SciPy 1.17.1. It passed 126 pytest tests. The deploy job was skipped because this was a pull-request run. This validates the PR #2 merge snapshot, not the newer branch files currently returned by the branch ref.

### Required correction

1. Treat each tested commit as a separate immutable environment snapshot.
2. The PR #2 merge snapshot was validated on Python 3.11 with NumPy 2.4.6, Gymnasium 1.4.0, PyTorch 2.15.0, Gradio 6.32.0, and SciPy 1.17.1.
3. The current feature-branch ref returned a different workflow and requirements set. Determine whether this is an intentional rollback or an accidental change.
4. Re-run CI on the current feature-branch tip before relying on the older PR #2 test result.
5. Keep the Space Python version, CI Python version, and local setup instructions aligned.

Do not silently change package pins as part of a research experiment. Dependency changes require their own validation run.

## 2. Research documentation drift

The feature-branch README refers to `docs/EXPERIMENTAL_DESIGN.md`, but that path was not present when queried. The research branch replaces this dependency in its README training guidance with `docs/BENCHMARK_PROTOCOL.md`.

The README also describes seeds 200–229 as the default held-out test set. The research protocol now marks these as historical and prohibits their use for new tuning or model selection.

## 3. Evidence boundaries

The following claims are different and must not be conflated:

- A GitHub Actions workflow run completed successfully.
- A particular commit passed a particular test suite.
- A Hugging Face Space deployment completed.
- A model achieved a performance improvement on a held-out benchmark.
- A model is suitable for production warehouse control.

A successful CI run does not prove deployment, optimality, real-world performance, or production readiness.

## 4. Follow-up actions

- [ ] Confirm the exact commit SHA tested by the latest successful workflow run.
- [ ] Retrieve the run logs and verify installed Python and package versions.
- [ ] Reconcile `docs/PHASE_1_3_VALIDATION_MATRIX.md` with the executable workflow.
- [ ] Reconcile `docs/PHASE_1_3D_AUDIT.md` with the executable workflow.
- [ ] Confirm whether the Hugging Face deployment job actually pushed a Space update.
- [ ] Record the final verification in a new commit; preserve the old historical report for traceability.


## 5. Confirmed PR #2 validation snapshot

The PR #2 workflow job log resolves the earlier ambiguity:

- Workflow run: [46460023729](https://github.com/samarthjoshi56/Warehouse/actions/runs/46460023729)
- Tested merge commit: `72a5dd8ffb93dcedb6d41822d3ea80694e3e4fcd`
- Python: 3.11.18
- NumPy: 2.4.6
- Gymnasium: 1.4.0
- PyTorch: 2.15.0+cpu
- Gradio: 6.32.0
- SciPy: 1.17.1
- Result: 126 tests passed in 8.42 seconds.
- Hugging Face deployment: skipped because the event was a pull request.

The current `feature/3d-warehouse-simulation` ref was separately observed to contain Python 3.10 and older runtime pins. This branch-tip state has not been verified by the PR #2 run above. The next action is to inspect and test the current branch tip, then either restore the validated environment or document and validate the intentional change.
