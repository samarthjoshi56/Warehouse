# Research Reproducibility Audit

**Scope:** Cross-check repository documentation against the executable configuration on `feature/3d-warehouse-simulation`.

## 1. Runtime version drift

The current feature-branch files inspected in this audit report:

| Source | Python | NumPy | PyTorch | Gradio | SciPy |
|---|---:|---:|---:|---:|---:|
| `.github/workflows/test-and-deploy-space.yml` | 3.10 | 2.2.6 | 2.13.0 | 6.32.0 | 1.15.3 |
| `requirements.txt` | — | 2.2.6 | 2.13.0 | 6.32.0 | 1.15.3 |
| README Space metadata | 3.10 | — | — | — | — |
| `docs/PHASE_1_3_VALIDATION_MATRIX.md` | 3.11 (described in text) | 2.4.6 | 2.15.0 | 6.32.0 | 1.17.1 |
| `docs/PHASE_1_3D_AUDIT.md` | 3.11 (described in text) | — | — | — | — |
| Draft PR #2 description | — | 2.4.6 | 2.15.0 | 6.32.0 | 1.17.1 |

The executable workflow and requirements file agree with each other. The phase audit, validation matrix, and draft PR description report a different runtime.

The workflow run associated with the audited feature-branch revision completed successfully. This confirms the workflow's own test job result, not the contradictory package versions stated in the documentation.

### Required correction

1. Treat `requirements.txt` and the workflow's exact-version assertion as the executable source of truth for that commit.
2. Confirm the actual successful run's commit SHA and logs before updating historical validation records.
3. Update the validation matrix and phase audit to the versions actually tested by the cited run.
4. Update the draft PR description if it still describes a different runtime.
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
