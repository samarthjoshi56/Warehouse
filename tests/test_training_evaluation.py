from types import SimpleNamespace

import numpy as np
import pytest

from training.evaluate import run_policy


class NoOpThenDecisionEnv:
    def __init__(self, *, active_item=False):
        self.current_item = SimpleNamespace(id="incoming") if active_item else None
        self.calls = 0

    def reset(self, seed):
        self.calls = 0
        return {"action_mask": np.array([False])}, {}

    def step(self, action):
        self.calls += 1
        if self.calls == 1:
            assert action == 0
            return {"action_mask": np.array([True])}, 1.0, False, False, {}
        assert action == 0
        return {"action_mask": np.array([False])}, 2.0, True, False, {}

    def get_metrics(self):
        return {"retrieved": 1}


class FirstLegalAction:
    def select_action(self, observation, action_mask):
        assert bool(action_mask[0])
        return 0


def test_evaluation_advances_no_decision_states_until_episode_ends():
    env = NoOpThenDecisionEnv()

    result = run_policy(env, FirstLegalAction(), seed=7)

    assert env.calls == 2
    assert result["return"] == 3.0
    assert result["completed"] is True
    assert result["truncated"] is False
    assert result["retrieved"] == 1


def test_evaluation_rejects_empty_mask_when_an_item_is_active():
    env = NoOpThenDecisionEnv(active_item=True)

    with pytest.raises(RuntimeError, match="Empty action mask with active item"):
        run_policy(env, FirstLegalAction(), seed=7)
