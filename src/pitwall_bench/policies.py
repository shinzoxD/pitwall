"""Causal strategy baselines. Policies never receive the hidden Scenario."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .sim import Observation, RaceEnv, Scenario, oracle_plan, wear_penalty


class Policy(Protocol):
    def act(self, observation: Observation) -> int: ...


class ThresholdPolicy:
    """A fixed fraction-of-race baseline, independent of hidden scenario wear."""
    def __init__(self, fraction: float = 0.42):
        self.fraction = fraction

    def act(self, o: Observation) -> int:
        if not o.action_mask[0]:
            return 1
        if not o.action_mask[1]:
            return 0
        return int(o.completed_laps >= round(o.config.n_laps * self.fraction))


class RecedingHorizonPolicy:
    """Enumerate remaining pit laps using causal wear estimates and priors.

    risk_samples>1 integrates over a posterior-like wear distribution. This
    is a simple model-based baseline, not a fitted neural policy.
    """
    def __init__(self, risk_samples: int = 1, risk_weight: float = 0.0):
        self.risk_samples = risk_samples
        self.risk_weight = risk_weight

    def act(self, o: Observation) -> int:
        if not o.action_mask[0]:
            return 1
        if not o.action_mask[1]:
            return 0
        cfg = o.config
        # Fixed quadrature points make repeated calls deterministic and causal.
        z = np.linspace(-1.5, 1.5, self.risk_samples) if self.risk_samples > 1 else np.array([0.])
        med = np.maximum(0.002, o.estimated_medium_wear + z * o.medium_wear_std)
        hard = np.maximum(0.002, cfg.hard_degradation + cfg.hard_wear_correlation *
            (med - cfg.medium_degradation) * cfg.hard_degradation / max(cfg.medium_degradation, 0.005))
        candidates = np.arange(o.completed_laps, cfg.n_laps - cfg.min_stint_laps + 1)
        scores = []
        for k in candidates:
            a = np.arange(o.tyre_age, o.tyre_age + k - o.completed_laps)
            b = np.arange(cfg.n_laps - k)
            mt = cfg.medium_offset * len(a) + med * a.sum() + \
                cfg.medium_quadratic * (a**2).sum() + \
                cfg.cliff_strength * (np.maximum(a - cfg.cliff_age, 0)**2).sum()
            ht = cfg.hard_offset * len(b) + hard * b.sum() + cfg.hard_quadratic * (b**2).sum()
            values = mt + ht + cfg.pit_loss
            scores.append(float(values.mean() + self.risk_weight * values.std()))
        selected = int(candidates[int(np.argmin(scores))])
        return int(selected == o.completed_laps)


def rollout(policy: Policy, scenario: Scenario) -> dict:
    env = RaceEnv(scenario)
    while not env.done:
        observation = env.observation()
        env.step(int(policy.act(observation)))
    result = env.info()
    oracle_lap, oracle_time = oracle_plan(scenario)
    result.update(seed=scenario.seed, regime=scenario.regime,
        oracle_pit_after_lap=oracle_lap, oracle_race_time=oracle_time,
        regret_seconds=float(env.elapsed - oracle_time),
        clairvoyant_reference=True)
    return result


def single_action_costs(o: Observation) -> np.ndarray:
    """Causal receding-horizon teacher costs, with no privileged Scenario."""
    cfg = o.config
    result = np.full(2, np.inf)
    if o.stopped:
        result[0] = 0.
        return result
    candidates = np.arange(max(o.completed_laps, cfg.min_stint_laps),
        cfg.n_laps - cfg.min_stint_laps + 1)
    hard = max(0.002, cfg.hard_degradation + cfg.hard_wear_correlation *
        (o.estimated_medium_wear - cfg.medium_degradation) * cfg.hard_degradation /
        max(cfg.medium_degradation, 0.005))
    scores = []
    for k in candidates:
        a = np.arange(o.tyre_age, o.tyre_age + k - o.completed_laps)
        b = np.arange(cfg.n_laps - k)
        score = (cfg.medium_offset + wear_penalty(a, o.estimated_medium_wear,
            cfg.medium_quadratic, cfg.cliff_age, cfg.cliff_strength)).sum() + \
            (cfg.hard_offset + wear_penalty(b, hard, cfg.hard_quadratic)).sum() + cfg.pit_loss
        scores.append(float(score))
    scores = np.asarray(scores)
    for action in np.flatnonzero(o.action_mask):
        selected = scores[(candidates == o.completed_laps) if action else (candidates > o.completed_laps)]
        if len(selected):
            result[action] = selected.min()
    return result
