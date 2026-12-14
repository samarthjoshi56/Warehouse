"""Learned action-cost ranking followed by bounded counterfactual rollouts."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from agents.dqn import flatten_observation
from baselines.strategies import ImprovedGreedy


class HybridScoreRollout:
    """Rank legal actions with learned cost models, then verify the top-k by rollout.

    The learned models are advisory. The selected action is the best measured
    rollout among the shortlisted actions. If the checkpoint cannot score every
    currently legal action, the policy falls back to evaluating every legal
    action so that missing models do not silently remove candidates.
    """

    def __init__(
        self,
        models: Mapping[int, Any],
        *,
        top_k: int = 3,
        rollout_placements: int = 12,
        rollout_agent=None,
        training_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if rollout_placements < 1:
            raise ValueError("rollout_placements must be at least 1")
        self.models = {int(key): value for key, value in models.items()}
        self.top_k = int(top_k)
        self.rollout_placements = int(rollout_placements)
        self.rollout_agent = rollout_agent or ImprovedGreedy()
        self.training_metadata = dict(training_metadata or {})
        self.evaluations = 0
        self.last_fallback_reason: str | None = None
        self.last_ranked_actions: list[tuple[int, float]] = []

        trained_horizon = self.training_metadata.get("rollout_depth")
        if trained_horizon is not None and int(trained_horizon) != self.rollout_placements:
            raise ValueError(
                "Rollout horizon mismatch: score model was trained with "
                f"{trained_horizon}, requested {self.rollout_placements}"
            )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        top_k: int = 3,
        rollout_placements: int = 12,
    ) -> "HybridScoreRollout":
        """Load the per-action regressors saved by the score-regression trainer."""
        with np.load(path, allow_pickle=True) as data:
            stored_models = data["models"]
            models = stored_models[0] if stored_models.ndim else stored_models.item()
            if "metadata" not in data:
                raise ValueError(
                    "Score-model checkpoint has no experiment metadata. "
                    "Rebuild it with the current counterfactual training scripts."
                )
            metadata_value = data["metadata"]
            metadata_text = str(metadata_value.item() if metadata_value.ndim else metadata_value)
            metadata = json.loads(metadata_text)
            if metadata.get("rollout_depth") is None:
                raise ValueError("Score-model checkpoint has no rollout-depth metadata")
            expected_input_dim = int(data["input_dim"])
            expected_action_dim = int(data["action_dim"])

        agent = cls(
            models,
            top_k=top_k,
            rollout_placements=rollout_placements,
            training_metadata=metadata,
        )
        agent.expected_input_dim = expected_input_dim
        agent.expected_action_dim = expected_action_dim
        return agent

    def reset(self) -> None:
        self.evaluations = 0
        self.last_fallback_reason = None
        self.last_ranked_actions = []
        if hasattr(self.rollout_agent, "reset"):
            self.rollout_agent.reset()

    def _rollout_cost(self, env, action: int) -> tuple[float, float, float, int]:
        clone = copy.deepcopy(env)
        observation, _, terminated, truncated, _ = clone.step(int(action))
        placements = 1
        self.rollout_agent.reset()

        while not (terminated or truncated) and placements < self.rollout_placements:
            mask = np.asarray(observation["action_mask"], dtype=bool)
            if not mask.any():
                if clone.current_item is not None:
                    raise RuntimeError(
                        f"Empty action mask with active item {clone.current_item.id}"
                    )
                observation, _, terminated, truncated, _ = clone.step(0)
                continue
            next_action = self.rollout_agent.select_action(observation, mask)
            observation, _, terminated, truncated, _ = clone.step(int(next_action))
            placements += 1

        metrics = clone.get_metrics()
        self.evaluations += 1
        return (
            float(metrics.get("reshuffles", 0)),
            float(metrics.get("failed", 0)),
            float(metrics.get("unplaced", 0)),
            int(action),
        )

    def select_action(self, observation, action_mask, *, env=None) -> int:
        if env is None:
            raise ValueError("HybridScoreRollout requires the live environment instance")
        mask = np.asarray(action_mask, dtype=bool)
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("No valid action is available")

        features = flatten_observation(observation).reshape(1, -1)
        expected_input_dim = getattr(self, "expected_input_dim", features.shape[1])
        expected_action_dim = getattr(self, "expected_action_dim", mask.size)
        if features.shape[1] != expected_input_dim:
            raise ValueError(
                f"Score-model input dimension mismatch: {features.shape[1]} != {expected_input_dim}"
            )
        if mask.size != expected_action_dim:
            raise ValueError(
                f"Score-model action dimension mismatch: {mask.size} != {expected_action_dim}"
            )

        predictions: list[tuple[int, float]] = []
        missing_models: list[int] = []
        for action in valid:
            model = self.models.get(int(action))
            if model is None:
                missing_models.append(int(action))
                continue
            prediction = np.asarray(model.predict(features), dtype=np.float64).reshape(-1)
            if prediction.size != 1 or not np.isfinite(prediction[0]):
                missing_models.append(int(action))
                continue
            predictions.append((int(action), float(prediction[0])))

        if missing_models or len(predictions) != len(valid):
            self.last_fallback_reason = "missing_or_invalid_action_model"
            candidate_actions = [int(action) for action in valid]
            self.last_ranked_actions = []
        else:
            predictions.sort(key=lambda pair: (pair[1], pair[0]))
            self.last_ranked_actions = predictions
            self.last_fallback_reason = None
            candidate_actions = [action for action, _ in predictions[: self.top_k]]

        costs = [self._rollout_cost(env, action) for action in candidate_actions]
        return int(min(costs)[-1])
