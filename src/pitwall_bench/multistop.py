"""Version-two strategy task: one or two stops with medium/hard choices.

This adds a meaningful stop-count/pit-loss trade-off while retaining the
controlled single-car, dry, free-air scope. There are no reacting opponents.
The complete-race oracle enumerates all legal one/two-stop plans; causal search
uses only observed pace and declared nominal priors. Noise paths are paired.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .sim import RaceConfig, Scenario, sample_scenario, wear_penalty


MULTI_OBSERVATION_SIZE = 22
MULTI_ACTION_COUNT = 3
MULTI_INTERFACE_VERSION = "multi_stop_v2_obs22_actions3"
MULTI_FEATURE_NAMES = (
    "race_progress", "race_laps", "tyre_age_fraction", "current_hard",
    "last_observed_pace", "recent_observed_pace", "estimated_medium_wear",
    "medium_wear_uncertainty", "observed_laps_fraction", "observation_age",
    "hard_minus_medium_offset", "nominal_pit_loss", "prior_medium_wear",
    "prior_hard_wear", "nominal_cliff_age", "last_pace_change",
    "nominal_medium_quadratic", "nominal_hard_quadratic",
    "stops_used_fraction", "hard_has_been_used", "estimated_hard_wear",
    "hard_wear_uncertainty",
)


@dataclass(frozen=True)
class MultiStopConfig(RaceConfig):
    n_laps: int = 60
    medium_degradation: float = 0.14
    hard_degradation: float = 0.075
    cliff_age: float = 24.0
    pit_loss: float = 20.0
    max_stops: int = 2

    def __post_init__(self):
        super().__post_init__()
        if self.max_stops not in (1, 2):
            raise ValueError("Only one/two-stop enumeration is implemented")


@dataclass(frozen=True)
class MultiObservation:
    features: np.ndarray
    action_mask: np.ndarray
    completed_laps: int
    tyre_age: int
    current_compound: str
    stops_used: int
    hard_used: bool
    observed_laps: tuple[int, ...]
    observed_ages: tuple[int, ...]
    observed_compounds: tuple[str, ...]
    observed_residuals: tuple[float, ...]
    estimated_medium_wear: float
    medium_wear_std: float
    estimated_hard_wear: float
    hard_wear_std: float
    config: MultiStopConfig


def multi_config_from_mapping(parameters: dict[str, Any] | None = None) -> MultiStopConfig:
    parameters = parameters or {}
    unknown = set(parameters) - set(MultiStopConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown multistop configuration fields: {sorted(unknown)}")
    return MultiStopConfig(**parameters)


def sample_multi_scenario(seed: int, config: MultiStopConfig | None = None,
                          regime: str = "nominal", randomize_config: bool = False,
                          randomization_mode: str = "relative_priors_v2") -> Scenario:
    cfg = config or MultiStopConfig()
    if randomize_config:
        # Separate RNG stream preserves the underlying scenario noise generation.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1729]))
        if randomization_mode != "relative_priors_v2":
            raise ValueError("Multi-stop task requires relative_priors_v2 randomization")
        cfg = replace(cfg,
            n_laps=int(rng.integers(max(2 * cfg.min_stint_laps, round(cfg.n_laps * 0.75)), round(cfg.n_laps * 1.25) + 1)),
            medium_offset=float(cfg.medium_offset * rng.uniform(0.6, 1.5)),
            medium_degradation=float(cfg.medium_degradation * rng.uniform(0.5, 1.6)),
            hard_degradation=float(cfg.hard_degradation * rng.uniform(0.5, 1.6)),
            cliff_age=float(max(8., cfg.cliff_age * rng.uniform(0.75, 1.25))),
            pit_loss=float(cfg.pit_loss * rng.uniform(0.5, 1.5)))
    if regime == "cheap_pit":
        cfg = replace(cfg, pit_loss=cfg.pit_loss * 0.55)
        regime_for_sampling = "nominal"
    elif regime == "expensive_pit":
        cfg = replace(cfg, pit_loss=cfg.pit_loss * 1.5)
        regime_for_sampling = "nominal"
    else:
        regime_for_sampling = regime
    s = sample_scenario(seed, cfg, regime_for_sampling)
    return replace(s, regime=regime)


@lru_cache(maxsize=1024)
def candidate_plans(n_laps: int, completed: int, age: int, current_hard: bool,
                    stops_used: int, hard_used: bool, max_stops: int,
                    minimum: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return arrays t1,c1,t2,c2, with n_laps sentinel for absent stops.

    c is 0=medium,1=hard. Bounds encode legal stint lengths and the requirement
    that both compounds have been used. Every remaining plan is enumerated.
    """
    plans: list[tuple[int, int, int, int]] = []
    if hard_used:
        plans.append((n_laps, int(current_hard), n_laps, int(current_hard)))
    remaining_stops = max_stops - stops_used
    first_min = max(completed, completed + minimum - age)
    if remaining_stops >= 1:
        for t1 in range(first_min, n_laps - minimum + 1):
            for c1 in (0, 1):
                if hard_used or c1 == 1:
                    plans.append((t1, c1, n_laps, c1))
                if remaining_stops >= 2:
                    for t2 in range(t1 + minimum, n_laps - minimum + 1):
                        for c2 in (0, 1):
                            if hard_used or c1 == 1 or c2 == 1:
                                plans.append((t1, c1, t2, c2))
    if not plans:
        empty = tuple(np.array([], dtype=np.int64) for _ in range(4))
        for array in empty:
            array.setflags(write=False)
        return empty
    matrix = np.asarray(plans, dtype=np.int64)
    matrix.setflags(write=False)
    return tuple(matrix[:, i] for i in range(4))


def best_remaining_plan(config: MultiStopConfig, completed: int = 0, age: int = 0,
        current_hard: bool = False, stops_used: int = 0, hard_used: bool = False,
        medium_wear: float | None = None, hard_wear: float | None = None,
        medium_quadratic: float | None = None, hard_quadratic: float | None = None,
        cliff_age: float | None = None, cliff_strength: float | None = None,
        pit_loss: float | None = None) -> tuple[list[tuple[int, str]], float]:
    """Exact enumeration under supplied parameter estimates, no noise/base term."""
    cfg = config
    t1, c1, t2, c2 = candidate_plans(cfg.n_laps, completed, age,
        current_hard, stops_used, hard_used, cfg.max_stops, cfg.min_stint_laps)
    if not len(t1):
        return [], float("inf")
    a = np.arange(cfg.n_laps + age + 1)
    m = cfg.medium_offset + wear_penalty(a,
        cfg.medium_degradation if medium_wear is None else medium_wear,
        cfg.medium_quadratic if medium_quadratic is None else medium_quadratic,
        cfg.cliff_age if cliff_age is None else cliff_age,
        cfg.cliff_strength if cliff_strength is None else cliff_strength)
    h = cfg.hard_offset + wear_penalty(a,
        cfg.hard_degradation if hard_wear is None else hard_wear,
        cfg.hard_quadratic if hard_quadratic is None else hard_quadratic)
    cumulative = np.stack([np.r_[0., np.cumsum(m)], np.r_[0., np.cumsum(h)]])
    first = cumulative[int(current_hard), age + t1 - completed] - cumulative[int(current_hard), age]
    middle = cumulative[c1, t2 - t1]
    last = cumulative[c2, cfg.n_laps - t2]
    count = (t1 < cfg.n_laps).astype(int) + (t2 < cfg.n_laps).astype(int)
    costs = first + middle + last + count * (cfg.pit_loss if pit_loss is None else pit_loss)
    i = int(np.argmin(costs))
    plan = []
    if t1[i] < cfg.n_laps:
        plan.append((int(t1[i]), "HARD" if c1[i] else "MEDIUM"))
    if t2[i] < cfg.n_laps:
        plan.append((int(t2[i]), "HARD" if c2[i] else "MEDIUM"))
    return plan, float(costs[i])


def multi_oracle_plan(scenario: Scenario) -> tuple[list[tuple[int, str]], float]:
    s, cfg = scenario, scenario.config
    plan, residual = best_remaining_plan(cfg,
        medium_wear=s.medium_degradation, hard_wear=s.hard_degradation,
        medium_quadratic=s.medium_quadratic, hard_quadratic=s.hard_quadratic,
        cliff_age=s.cliff_age, cliff_strength=s.cliff_strength,
        pit_loss=s.actual_pit_loss)
    common = cfg.n_laps * cfg.base_lap_time + cfg.fuel_effect_per_lap * \
        np.arange(cfg.n_laps).sum() + s.process_noise.sum()
    return plan, float(common + residual)


class MultiStopEnv:
    def __init__(self, scenario: Scenario):
        if not isinstance(scenario.config, MultiStopConfig):
            raise TypeError("MultiStopEnv requires MultiStopConfig")
        self.scenario = scenario
        self.config = scenario.config
        self.completed_laps = 0
        self.tyre_age = 0
        self.current_hard = False
        self.hard_used = False
        self.stops_used = 0
        self.pit_plan: list[tuple[int, str]] = []
        self.elapsed = 0.0
        self.done = False
        self.invalid_actions = 0
        self._records: list[tuple[int, int, bool, float]] = []

    def action_mask(self) -> np.ndarray:
        if self.done:
            return np.zeros(3, dtype=bool)
        cfg = self.config
        remaining = cfg.n_laps - self.completed_laps
        pit_allowed = self.tyre_age >= cfg.min_stint_laps and \
            remaining >= cfg.min_stint_laps and self.stops_used < cfg.max_stops
        hard_required_now = not self.hard_used and remaining == cfg.min_stint_laps
        stay = not hard_required_now
        medium = pit_allowed and not hard_required_now
        # If the last permitted stop is medium and no hard has been used, it
        # would make legal completion impossible, so mask it immediately.
        if not self.hard_used and self.stops_used == cfg.max_stops - 1:
            medium = False
        if not self.hard_used and remaining < 2 * cfg.min_stint_laps:
            medium = False
        return np.array([stay, medium, pit_allowed])

    def _wear_estimate(self, records, hard: bool, prior: float, prior_std: float):
        cfg = self.config
        selected = [r for r in records if r[2] == hard]
        a = np.array([r[1] for r in selected], dtype=float)
        offset = cfg.hard_offset if hard else cfg.medium_offset
        quadratic = cfg.hard_quadratic if hard else cfg.medium_quadratic
        y = np.array([r[3] - offset - quadratic * r[1]**2 for r in selected])
        variance = max(0.005, cfg.measurement_noise_std**2 + cfg.process_noise_std**2)
        prior_std = max(prior_std, 0.005)
        precision = 1 / prior_std**2 + float(a @ a) / variance
        estimate = (prior / prior_std**2 + float(a @ y) / variance) / precision
        return float(estimate), float(np.sqrt(1 / precision))

    def observation(self) -> MultiObservation:
        cfg = self.config
        records = [r for r in self._records if r[0] <= self.completed_laps - cfg.observation_delay]
        m, ms = self._wear_estimate(records, False, cfg.medium_degradation,
            cfg.medium_degradation * cfg.degradation_relative_std)
        h_prior = max(0.002, cfg.hard_degradation + cfg.hard_wear_correlation *
            (m - cfg.medium_degradation) * cfg.hard_degradation / max(cfg.medium_degradation, 0.005))
        h, hs = self._wear_estimate(records, True, h_prior,
            cfg.hard_degradation * cfg.degradation_relative_std)
        recent = np.array([r[3] for r in records[-5:]])
        last = float(recent[-1]) if len(recent) else cfg.medium_offset
        mean = float(recent.mean()) if len(recent) else cfg.medium_offset
        change = float(recent[-1] - recent[-2]) if len(recent) > 1 else 0.
        last_lap = records[-1][0] if records else 0
        f = np.array([self.completed_laps / cfg.n_laps, cfg.n_laps / 60,
            self.tyre_age / cfg.n_laps, float(self.current_hard), last / 5,
            mean / 5, m / 0.2, ms / 0.05, len(records) / cfg.n_laps,
            (self.completed_laps - last_lap) / 10,
            (cfg.hard_offset - cfg.medium_offset) / 2, cfg.pit_loss / 30,
            cfg.medium_degradation / 0.2, cfg.hard_degradation / 0.12,
            cfg.cliff_age / cfg.n_laps, change / 2,
            cfg.medium_quadratic / 0.002, cfg.hard_quadratic / 0.001,
            self.stops_used / cfg.max_stops, float(self.hard_used), h / 0.12,
            hs / 0.05], dtype=np.float32)
        return MultiObservation(f, self.action_mask(), self.completed_laps,
            self.tyre_age, "HARD" if self.current_hard else "MEDIUM",
            self.stops_used, self.hard_used, tuple(r[0] for r in records),
            tuple(r[1] for r in records), tuple("HARD" if r[2] else "MEDIUM" for r in records),
            tuple(r[3] for r in records), m, ms, h, hs, cfg)

    def potential(self) -> float:
        if self.done:
            return 0.
        if not hasattr(self, "_potential_cache"):
            self._potential_cache = {}
        key = (self.completed_laps, self.tyre_age, self.current_hard,
            self.stops_used, self.hard_used)
        if key not in self._potential_cache:
            _, cost = best_remaining_plan(self.config, *key)
            self._potential_cache[key] = -cost
        return self._potential_cache[key]

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode is terminal")
        cfg, s = self.config, self.scenario
        if action not in (0, 1, 2) or not self.action_mask()[action]:
            self.invalid_actions += 1
            self.done = True
            self.elapsed += cfg.invalid_action_penalty + \
                (cfg.n_laps - self.completed_laps) * cfg.base_lap_time
            return self.observation(), -cfg.invalid_action_penalty, True, self.info()
        extra = 0.
        if action:
            self.current_hard = action == 2
            self.hard_used = self.hard_used or self.current_hard
            self.stops_used += 1
            self.pit_plan.append((self.completed_laps, "HARD" if self.current_hard else "MEDIUM"))
            self.tyre_age = 0
            extra = s.actual_pit_loss
        if self.current_hard:
            penalty = cfg.hard_offset + float(wear_penalty(self.tyre_age,
                s.hard_degradation, s.hard_quadratic))
        else:
            penalty = cfg.medium_offset + float(wear_penalty(self.tyre_age,
                s.medium_degradation, s.medium_quadratic, s.cliff_age, s.cliff_strength))
        i = self.completed_laps
        actual = penalty + float(s.process_noise[i])
        measured = actual + float(s.measurement_noise[i])
        self.elapsed += cfg.base_lap_time + cfg.fuel_effect_per_lap * i + actual + extra
        self._records.append((i + 1, self.tyre_age, self.current_hard, measured))
        self.completed_laps += 1
        self.tyre_age += 1
        self.done = self.completed_laps == cfg.n_laps
        return self.observation(), -(actual + extra), self.done, self.info()

    def info(self) -> dict[str, Any]:
        return {"race_time": self.elapsed, "completed_laps": self.completed_laps,
            "pit_plan": list(self.pit_plan), "stops_used": self.stops_used,
            "hard_used": self.hard_used, "invalid_actions": self.invalid_actions,
            "valid_finish": self.done and self.completed_laps == self.config.n_laps
                and self.hard_used and 1 <= self.stops_used <= self.config.max_stops
                and self.invalid_actions == 0}


class MultiSearchPolicy:
    def act(self, o: MultiObservation) -> int:
        mask = o.action_mask
        if mask.sum() == 1:
            return int(np.flatnonzero(mask)[0])
        plan, _ = best_remaining_plan(o.config, o.completed_laps, o.tyre_age,
            o.current_compound == "HARD", o.stops_used, o.hard_used,
            medium_wear=o.estimated_medium_wear, hard_wear=o.estimated_hard_wear)
        if plan and plan[0][0] == o.completed_laps:
            return 2 if plan[0][1] == "HARD" else 1
        return 0


def multi_action_costs(o: MultiObservation) -> np.ndarray:
    """Causal teacher costs for each immediate action, using estimated wear.

    This exposes the same planning assumptions as MultiSearchPolicy, not the
    clairvoyant scenario. The student learns to approximate this calculation.
    """
    cfg = o.config
    t1, c1, t2, c2 = candidate_plans(cfg.n_laps, o.completed_laps,
        o.tyre_age, o.current_compound == "HARD", o.stops_used, o.hard_used,
        cfg.max_stops, cfg.min_stint_laps)
    a = np.arange(cfg.n_laps + o.tyre_age + 1)
    medium = cfg.medium_offset + wear_penalty(a, o.estimated_medium_wear,
        cfg.medium_quadratic, cfg.cliff_age, cfg.cliff_strength)
    hard = cfg.hard_offset + wear_penalty(a, o.estimated_hard_wear, cfg.hard_quadratic)
    cumulative = np.stack([np.r_[0., np.cumsum(medium)], np.r_[0., np.cumsum(hard)]])
    current = int(o.current_compound == "HARD")
    costs = cumulative[current, o.tyre_age + t1 - o.completed_laps] - cumulative[current, o.tyre_age] + \
        cumulative[c1, t2 - t1] + cumulative[c2, cfg.n_laps - t2] + \
        ((t1 < cfg.n_laps).astype(int) + (t2 < cfg.n_laps).astype(int)) * cfg.pit_loss
    first_actions = np.where(t1 > o.completed_laps, 0, c1 + 1)
    result = np.full(3, np.inf)
    for action in np.flatnonzero(o.action_mask):
        selected = costs[first_actions == action]
        if len(selected):
            result[action] = selected.min()
    return result


class MultiFixedPolicy:
    """An honest one-stop baseline; never privileged scenario parameters."""
    def act(self, o: MultiObservation) -> int:
        if not o.action_mask[0]:
            return 2
        if not o.hard_used and o.completed_laps >= round(o.config.n_laps * 0.42) and o.action_mask[2]:
            return 2
        return 0


def multi_rollout(policy, scenario: Scenario) -> dict:
    env = MultiStopEnv(scenario)
    while not env.done:
        env.step(int(policy.act(env.observation())))
    plan, reference = multi_oracle_plan(scenario)
    return {**env.info(), "seed": scenario.seed, "regime": scenario.regime,
        "oracle_plan": plan, "oracle_race_time": reference,
        "regret_seconds": float(env.elapsed - reference),
        "clairvoyant_reference": True}
