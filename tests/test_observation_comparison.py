from training.compare_observation_versions import environment_seed_start_for_run

def test_environment_seed_blocks_are_disjoint():
    episodes = 100
    starts = [environment_seed_start_for_run(seed, episodes) for seed in range(3)]
    assert starts == [0, 100, 200]
    blocks = [set(range(start, start + episodes)) for start in starts]
    assert blocks[0].isdisjoint(blocks[1])
    assert blocks[1].isdisjoint(blocks[2])
    assert blocks[0].isdisjoint(blocks[2])

def test_seed_block_start_handles_custom_episode_count():
    assert environment_seed_start_for_run(4, 25) == 100


def test_paired_bootstrap_ci_is_deterministic_and_contains_constant_effect():
    from training.compare_observation_versions import paired_bootstrap_ci
    values = [2.0] * 20
    first = paired_bootstrap_ci(values, seed=123)
    second = paired_bootstrap_ci(values, seed=123)
    assert first == second
    assert first == [2.0, 2.0]

def test_paired_bootstrap_ci_rejects_empty_data():
    import pytest
    from training.compare_observation_versions import paired_bootstrap_ci
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], seed=1)



def test_evaluation_advances_environment_when_action_mask_is_empty():
    import numpy as np
    from training.compare_observation_versions import evaluate_episode

    class EmptyActionEnv:
        action_space = type("ActionSpace", (), {"n": 1})()

        def __init__(self):
            self.step_calls = 0

        def reset(self, seed=None):
            return {"action_mask": np.asarray([0], dtype=np.int8)}, {}

        def step(self, action):
            assert action == 0
            self.step_calls += 1
            return {"action_mask": np.asarray([0], dtype=np.int8)}, 2.5, True, False, {}

        def get_metrics(self):
            return {"reshuffles": 0, "runtime_seconds": 0.01}

    class UnusedAgent:
        def select_action(self, observation, explore=False):
            raise AssertionError("Agent must not select an action when the mask is empty")

    env = EmptyActionEnv()
    row = evaluate_episode(env, UnusedAgent(), seed=17)

    assert env.step_calls == 1
    assert row["seed"] == 17
    assert row["return"] == 2.5
    assert row["runtime_seconds"] == 0.01



def test_evaluation_does_not_step_an_episode_already_terminal_on_reset():
    import numpy as np
    from training.compare_observation_versions import evaluate_episode

    class AlreadyTerminalEnv:
        def reset(self, seed=None):
            return {"action_mask": np.asarray([0], dtype=np.int8)}, {"terminated": True}

        def step(self, action):
            raise AssertionError("A terminal episode must not be stepped")

        def get_metrics(self):
            return {"retrieved": 0, "runtime_seconds": 0.02}

    class UnusedAgent:
        def select_action(self, observation, explore=False):
            raise AssertionError("Agent must not be called")

    row = evaluate_episode(AlreadyTerminalEnv(), UnusedAgent(), seed=22)
    assert row["seed"] == 22
    assert row["runtime_seconds"] == 0.02
