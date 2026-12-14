# Verifiable Research Agent Architecture

**Status:** Design proposal. No autonomous agent is enabled by this document.

## 1. Design goal

Automate repetitive research work without allowing an LLM to define, execute, and certify its own success.

The Python simulator, benchmark protocol, experiment runner, and statistical analysis code remain authoritative. LLM agents assist with literature review, hypothesis generation, experiment configuration, and report drafting.

## 2. System boundaries

### Trusted components
- Warehouse simulator.
- Versioned benchmark definitions.
- Deterministic experiment runner.
- Seed registry.
- Metrics and statistical analysis code.
- Artifact hashes and run manifests.
- Independent test suite.

### Untrusted components
- LLM-generated hypotheses.
- LLM-generated code.
- Retrieved paper summaries.
- Agent-generated interpretations.
- Automatically generated reports.

Untrusted outputs require validation before use.

## 3. Agent roles

### Literature agent
Input: research question and topic scope.

Output:
- Paper title and authors.
- DOI or stable URL.
- Publication venue and year.
- Peer-reviewed, preprint, or unknown status.
- Exact method extracted.
- Assumptions and problem formulation.
- Evidence location in the paper.
- Relevance to the current simulator.

It must distinguish a paper's reported result from a result reproduced in this repository.

### Hypothesis agent
Input: verified literature records, existing experiment results, and code inventory.

Output:
- One falsifiable hypothesis.
- Independent variable.
- Controlled variables.
- Outcome metrics.
- Expected failure modes.
- Required compute.
- Stop condition.

### Experiment designer
Output: a schema-validated configuration file. It cannot edit simulator code or change locked test seeds.

### Execution worker
Runs only allow-listed commands. It uses time, memory, and episode limits. Each run writes logs and raw outputs to a unique run directory.

### Analysis agent
Reads raw outputs and produces tables and plots using fixed analysis functions. It cannot change the metric definitions after seeing results.

### Verification agent
Checks:
- Code revision and config hashes.
- Seed separation.
- Episode completion.
- Item conservation.
- Missing or duplicate rows.
- Metric calculations.
- Statistical test implementation.
- Claim-to-artifact links.
- Reproduction of a sample of runs.

### Report agent
Drafts a technical report from verified structured outputs. It cannot invent missing values or cite a paper that is not in the literature registry.

## 4. Experiment lifecycle

1. Retrieve literature.
2. Verify paper identity and publication status.
3. Extract assumptions and methods.
4. Compare assumptions with the simulator.
5. Propose one falsifiable hypothesis.
6. Validate the experiment configuration.
7. Execute on approved training/validation seeds.
8. Analyse results with fixed code.
9. Verify raw artifacts and claims.
10. Obtain human review before changing production code or promoting a policy.

## 5. Run manifest

Every run should record at least:

- `run_id`
- `created_at_utc`
- `git_commit`
- `experiment_config_hash`
- `simulator_config`
- `policy_name`
- `policy_config`
- `training_seeds`
- `validation_seeds`
- `test_seeds`
- `python_version`
- `dependency_versions`
- `hardware`
- `command`
- `checkpoint_hash`
- `raw_result_paths`
- `exit_code`
- `completion_status`

## 6. Safety and reliability controls

- No agent can modify the locked test-seed registry.
- No agent can overwrite a completed run.
- No agent can merge a pull request or deploy a model.
- Generated code runs in an isolated worktree or container.
- Network access is disabled for experiment workers unless the experiment requires it.
- Resource budgets are enforced outside the LLM.
- Simulator invariants run before and after every episode.
- A failed verification blocks report promotion.
- Every accepted numerical claim has a machine-readable source.

## 7. Initial implementation order

1. Experiment manifest schema.
2. Deterministic benchmark runner.
3. Raw result and summary artifact writer.
4. Verification checks.
5. Literature registry.
6. LLM-assisted hypothesis and report drafting.
7. Multi-agent orchestration only after the deterministic workflow works.

Do not begin with a large multi-agent framework. A reliable command-line experiment pipeline provides more value and less failure surface.
