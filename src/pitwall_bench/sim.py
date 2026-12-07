"""A deliberately bounded, partially observable dry-race strategy environment.

One car, free air, one mandatory medium-to-hard stop, no overtaking or safety
cars. A stop after lap k is taken before the racing portion of lap k+1. The
oracle knows latent wear; deployed policies must use only ``Observation``.
All stochastic paths are sampled at reset, independently of policy actions.
Pit loss is an additive constant because every legal plan has one stop; it
cannot affect the oracle's preferred pit lap in this initial scope. The pace
measurement assumes known base/fuel correction, an idealized controlled task.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np


OBSERVATION_SIZE = 18
ACTION_COUNT = 2
FEATURE_NAMES = (
    "race_progress", "remaining_fraction", "tyre_age_fraction", "stopped",
    "last_observed_pace", "recent_observed_pace", "observed_wear_estimate",
    "observed_wear_uncertainty", "observation_count", "observation_age",
    "hard_minus_medium_offset", "pit_loss", "prior_medium_wear",
    "prior_hard_wear", "nominal_cliff_age", "last_pace_change",
    "nominal_medium_quadratic", "nominal_hard_quadratic",
)


@dataclass(frozen=True)
class RaceConfig:
    n_laps: int = 57
    base_lap_time: float = 90.0
    fuel_effect_per_lap: float = -0.035
    medium_offset: float = -0.65
    hard_offset: float = 0.0
    medium_degradation: float = 0.085
    hard_degradation: float = 0.040
    medium_quadratic: float = 0.0007
    hard_quadratic: float = 0.00015
    degradation_relative_std: float = 0.32
    hard_wear_correlation: float = 0.65
    cliff_age: float = 26.0
    cliff_age_std: float = 4.0
    cliff_strength: float = 0.035
    pit_loss: float = 22.0
    pit_loss_std: float = 1.0
    process_noise_std: float = 0.08
    measurement_noise_std: float = 0.25
    observation_delay: int = 0
    min_stint_laps: int = 3
    invalid_action_penalty: float = 180.0

    def __post_init__(self) -> None:
        if self.n_laps < 2 * self.min_stint_laps:
            raise ValueError("Race must fit two minimum-length stints")
        if self.min_stint_laps < 1 or self.observation_delay < 0:
            raise ValueError("Invalid minimum stint or observation delay")
        if min(self.medium_degradation, self.hard_degradation,
               self.process_noise_std, self.measurement_noise_std,
               self.pit_loss_std, self.degradation_relative_std) < 0:
            raise ValueError("Wear and noise scales must be nonnegative")
        if self.pit_loss < 0 or self.base_lap_time <= 0:
            raise ValueError("Lap time must be positive and pit loss nonnegative")
        if not -1 <= self.hard_wear_correlation <= 1:
            raise ValueError("Wear correlation must be between -1 and 1")


@dataclass(frozen=True)
class Scenario:
    config: RaceConfig
    seed: int
    regime: str
    medium_degradation: float
    hard_degradation: float
    medium_quadratic: float
    hard_quadratic: float
    cliff_age: float
    cliff_strength: float
    actual_pit_loss: float
    process_noise: np.ndarray
    measurement_noise: np.ndarray


@dataclass(frozen=True)
class Observation:
    """Policy-facing view. No scenario or future records are attached."""
    features: np.ndarray
    action_mask: np.ndarray
    completed_laps: int
    tyre_age: int
    stopped: bool
    observed_laps: tuple[int, ...]
    observed_ages: tuple[int, ...]
    observed_residuals: tuple[float, ...]
    estimated_medium_wear: float
    medium_wear_std: float
    config: RaceConfig


def config_from_mapping(parameters: dict[str, Any] | None = None) -> RaceConfig:
    """Load known model priors, e.g. effective slopes fitted on real data.

    All values remain priors. Scenario-specific hidden perturbations are drawn
    separately and never written back into the policy-facing config.
    """
    parameters = parameters or {}
    valid = RaceConfig.__dataclass_fields__
    unknown = set(parameters) - set(valid)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return RaceConfig(**parameters)


def sample_scenario(seed: int, config: RaceConfig | None = None,
                    regime: str = "nominal", randomize_config: bool = False,
                    randomization_mode: str = "relative_priors_v2") -> Scenario:
    cfg = config or RaceConfig()
    rng = np.random.default_rng(seed)
    if randomize_config:
        if randomization_mode == "absolute_priors_v1":
            cfg = replace(cfg, n_laps=int(rng.integers(40, 71)),
                medium_offset=float(rng.uniform(-1.0, -0.3)),
                medium_degradation=float(rng.uniform(0.055, 0.13)),
                hard_degradation=float(rng.uniform(0.025, 0.065)),
                cliff_age=float(rng.uniform(21, 32)), pit_loss=float(rng.uniform(17, 28)))
        elif randomization_mode == "relative_priors_v2":
            cfg = replace(cfg,
                n_laps=int(rng.integers(max(2 * cfg.min_stint_laps, round(cfg.n_laps * 0.75)), round(cfg.n_laps * 1.25) + 1)),
                medium_offset=float(cfg.medium_offset * rng.uniform(0.6, 1.5)),
                medium_degradation=float(cfg.medium_degradation * rng.uniform(0.65, 1.5)),
                hard_degradation=float(cfg.hard_degradation * rng.uniform(0.65, 1.5)),
                cliff_age=float(max(8., cfg.cliff_age * rng.uniform(0.75, 1.25))),
                pit_loss=float(cfg.pit_loss * rng.uniform(0.75, 1.25)))
        else:
            raise ValueError(f"Unknown randomization mode {randomization_mode}")
    sigma = cfg.degradation_relative_std
    z_common, z_hard = rng.normal(size=2)
    corr = cfg.hard_wear_correlation
    m = cfg.medium_degradation * np.exp(sigma * z_common - 0.5 * sigma**2)
    h = cfg.hard_degradation * np.exp(sigma * (corr * z_common +
        np.sqrt(max(0.0, 1 - corr**2)) * z_hard) - 0.5 * sigma**2)
    mq = cfg.medium_quadratic * rng.uniform(0.65, 1.35)
    hq = cfg.hard_quadratic * rng.uniform(0.65, 1.35)
    cliff = max(8.0, cfg.cliff_age + rng.normal(0, cfg.cliff_age_std))
    strength = cfg.cliff_strength * rng.uniform(0.65, 1.35)
    if regime == "wear_shift":
        m *= 1.45
        h *= 1.25
        cliff = max(8.0, cliff - 4.0)
    elif regime == "late_cliff":
        m *= 0.75
        cliff += 5.0
    elif regime == "delayed_feed":
        cfg = replace(cfg, observation_delay=max(4, cfg.observation_delay))
    elif regime == "noisy_feed":
        cfg = replace(cfg, measurement_noise_std=cfg.measurement_noise_std * 3)
    elif regime != "nominal":
        raise ValueError(f"Unknown regime {regime}")
    return Scenario(cfg, seed, regime, float(m), float(h), float(mq), float(hq),
        float(cliff), float(strength),
        float(max(0, cfg.pit_loss + rng.normal(0, cfg.pit_loss_std))),
        rng.normal(0, cfg.process_noise_std, cfg.n_laps),
        rng.normal(0, cfg.measurement_noise_std, cfg.n_laps))


def wear_penalty(age: np.ndarray | float, degradation: float,
                 quadratic: float, cliff_age: float = 1e9,
                 cliff_strength: float = 0.0) -> np.ndarray:
    age = np.asarray(age)
    return degradation * age + quadratic * age**2 + \
        cliff_strength * np.maximum(age - cliff_age, 0)**2


def plan_time(scenario: Scenario, pit_after_lap: int) -> float:
    """Clairvoyant fixed-plan time, for oracle diagnostics only."""
    cfg = scenario.config
    if not cfg.min_stint_laps <= pit_after_lap <= cfg.n_laps - cfg.min_stint_laps:
        raise ValueError("Pit plan violates the configured minimum stint length")
    a = np.arange(pit_after_lap)
    b = np.arange(cfg.n_laps - pit_after_lap)
    medium = cfg.medium_offset + wear_penalty(a, scenario.medium_degradation,
        scenario.medium_quadratic, scenario.cliff_age, scenario.cliff_strength)
    hard = cfg.hard_offset + wear_penalty(b, scenario.hard_degradation,
        scenario.hard_quadratic)
    common = cfg.base_lap_time * cfg.n_laps + cfg.fuel_effect_per_lap * \
        np.arange(cfg.n_laps).sum() + scenario.process_noise.sum()
    return float(common + medium.sum() + hard.sum() + scenario.actual_pit_loss)


def oracle_plan(scenario: Scenario) -> tuple[int, float]:
    cfg = scenario.config
    choices = range(cfg.min_stint_laps, cfg.n_laps - cfg.min_stint_laps + 1)
    times = [(k, plan_time(scenario, k)) for k in choices]
    return min(times, key=lambda x: (x[1], x[0]))


class RaceEnv:
    """Lap-wise environment. ``step`` returns observation, reward, done, info."""
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.config = scenario.config
        self.completed_laps = 0
        self.tyre_age = 0
        self.stopped = False
        self.pit_after_lap: int | None = None
        self.elapsed = 0.0
        self.done = False
        self.invalid_actions = 0
        self._records: list[tuple[int, int, bool, float]] = []

    def action_mask(self) -> np.ndarray:
        if self.done:
            return np.array([False, False])
        cfg = self.config
        if self.stopped:
            return np.array([True, False])
        pit_allowed = self.completed_laps >= cfg.min_stint_laps
        stay_allowed = self.completed_laps < cfg.n_laps - cfg.min_stint_laps
        return np.array([stay_allowed, pit_allowed])

    def potential(self) -> float:
        """Negative nominal remaining strategy cost, using known priors only.

        Adding Phi(next)-Phi(now) to an undiscounted reward preserves every
        complete-episode policy ranking because Phi(terminal)=0. This improves
        DQN conditioning without giving it the true scenario wear or oracle.
        """
        if self.done:
            return 0.0
        cfg = self.config
        remaining = cfg.n_laps - self.completed_laps
        if self.stopped:
            a = np.arange(self.tyre_age, self.tyre_age + remaining)
            return -float((cfg.hard_offset + wear_penalty(a,
                cfg.hard_degradation, cfg.hard_quadratic)).sum())
        if not hasattr(self, "_nominal_medium_cumulative"):
            age = np.arange(cfg.n_laps + 1)
            self._nominal_medium_cumulative = np.r_[0., np.cumsum(cfg.medium_offset +
                wear_penalty(age, cfg.medium_degradation, cfg.medium_quadratic,
                    cfg.cliff_age, cfg.cliff_strength))]
            self._nominal_hard_cumulative = np.r_[0., np.cumsum(cfg.hard_offset +
                wear_penalty(age, cfg.hard_degradation, cfg.hard_quadratic))]
        stops = np.arange(max(self.completed_laps, cfg.min_stint_laps),
            cfg.n_laps - cfg.min_stint_laps + 1)
        values = self._nominal_medium_cumulative[stops] - \
            self._nominal_medium_cumulative[self.completed_laps] + \
            self._nominal_hard_cumulative[cfg.n_laps - stops] + cfg.pit_loss
        return -float(values.min())

    def observation(self) -> Observation:
        cfg = self.config
        cutoff = self.completed_laps - cfg.observation_delay
        # A record is visible only once that lap has completed plus configured lag.
        records = [r for r in self._records if r[0] <= cutoff]
        med = [r for r in records if not r[2]]
        ages = np.array([r[1] for r in med], dtype=float)
        residual = np.array([r[3] - cfg.medium_offset -
            cfg.medium_quadratic * r[1]**2 for r in med], dtype=float)
        prior_std = max(0.005, cfg.medium_degradation * cfg.degradation_relative_std)
        variance = max(0.005, cfg.measurement_noise_std**2 + cfg.process_noise_std**2)
        precision = 1 / prior_std**2 + float(ages @ ages) / variance
        estimate = (cfg.medium_degradation / prior_std**2 +
                    float(ages @ residual) / variance) / precision
        std = np.sqrt(1 / precision)
        visible = np.array([r[3] for r in records[-5:]])
        last = float(visible[-1]) if len(visible) else cfg.medium_offset
        recent = float(visible.mean()) if len(visible) else cfg.medium_offset
        change = float(visible[-1] - visible[-2]) if len(visible) > 1 else 0.0
        last_lap = records[-1][0] if records else 0
        f = np.array([
            self.completed_laps / cfg.n_laps,
            (cfg.n_laps - self.completed_laps) / cfg.n_laps,
            self.tyre_age / cfg.n_laps, float(self.stopped),
            last / 5, recent / 5, estimate / 0.15, std / 0.05,
            len(records) / cfg.n_laps,
            (self.completed_laps - last_lap) / 10,
            (cfg.hard_offset - cfg.medium_offset) / 2,
            cfg.pit_loss / 30, cfg.medium_degradation / 0.15,
            cfg.hard_degradation / 0.08, cfg.cliff_age / cfg.n_laps,
            change / 2, cfg.medium_quadratic / 0.002,
            cfg.hard_quadratic / 0.001,
        ], dtype=np.float32)
        return Observation(f, self.action_mask(), self.completed_laps,
            self.tyre_age, self.stopped,
            tuple(r[0] for r in records), tuple(r[1] for r in records),
            tuple(r[3] for r in records), float(estimate), float(std), cfg)

    def step(self, action: int) -> tuple[Observation, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode is terminal")
        cfg, s = self.config, self.scenario
        if action not in (0, 1) or not self.action_mask()[action]:
            self.invalid_actions += 1
            self.done = True
            self.elapsed += cfg.invalid_action_penalty + \
                (cfg.n_laps - self.completed_laps) * cfg.base_lap_time
            return self.observation(), -cfg.invalid_action_penalty, True, self.info()
        pit = action == 1
        extra = 0.0
        if pit:
            self.stopped = True
            self.pit_after_lap = self.completed_laps
            self.tyre_age = 0
            extra = s.actual_pit_loss
        if self.stopped:
            penalty = cfg.hard_offset + float(wear_penalty(self.tyre_age,
                s.hard_degradation, s.hard_quadratic))
        else:
            penalty = cfg.medium_offset + float(wear_penalty(self.tyre_age,
                s.medium_degradation, s.medium_quadratic, s.cliff_age, s.cliff_strength))
        i = self.completed_laps
        actual_residual = penalty + float(s.process_noise[i])
        measured = actual_residual + float(s.measurement_noise[i])
        lap_time = cfg.base_lap_time + cfg.fuel_effect_per_lap * i + actual_residual + extra
        self.elapsed += lap_time
        self._records.append((i + 1, self.tyre_age, self.stopped, measured))
        self.completed_laps += 1
        self.tyre_age += 1
        self.done = self.completed_laps == cfg.n_laps
        # Remove policy-independent base/fuel cost; retain every strategy effect.
        reward = -(actual_residual + extra)
        return self.observation(), float(reward), self.done, self.info()

    def info(self) -> dict[str, Any]:
        return {"race_time": self.elapsed, "completed_laps": self.completed_laps,
            "pit_after_lap": self.pit_after_lap,
            "invalid_actions": self.invalid_actions,
            "valid_finish": self.done and self.completed_laps == self.config.n_laps
                and self.stopped and self.invalid_actions == 0}


def config_dict(config: RaceConfig) -> dict[str, Any]:
    return asdict(config)
