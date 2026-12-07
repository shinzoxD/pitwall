"""Controlled three-car strategy stress task with causal, reacting rivals.

This is an ORIGINAL, intentionally approximate lap-wise model. Pit loss is
applied to time phase before a rejoin, then catch/dirty-air/blocking/passing
delays are calculated. It is not a track-position simulator or validated F1
digital twin. All three cars complete a shared lap index; lapping, safety cars,
weather, tyre inventory and within-lap pit-entry geometry are omitted.

Rivals decide simultaneously from the public state through the previous lap.
They may cover an observed ego stop on the next lap, never the same decision.
Each ego-policy branch recomputes all rival responses. Exogenous lap/car noise
paths are precomputed and action-independent. Timing gaps/tyre status are
assumed current; observation_delay applies to the noisy pace channel only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from .multistop import (MultiObservation, MultiSearchPolicy, MultiStopConfig,
    MultiStopEnv, best_remaining_plan, candidate_plans, multi_action_costs,
    sample_multi_scenario)
from .sim import Scenario


TRAFFIC_OBSERVATION_SIZE = 66
TRAFFIC_ACTION_COUNT = 3
TRAFFIC_INTERFACE_VERSION = "traffic_v2_obs66_actions3"
TRAFFIC_REGIMES = ("nominal", "wear_shift", "noisy_feed", "delayed_feed",
    "cheap_pit", "expensive_pit", "difficult_passing", "nonreactive_rivals")


@dataclass(frozen=True)
class TrafficConfig(MultiStopConfig):
    rival_initial_gaps: tuple[float, float] = (-2.0, 8.0)
    initial_gap_std: float = 1.0
    rival_pace_offsets: tuple[float, float] = (-0.05, 0.30)
    rival_wear_factors: tuple[float, float] = (1.0, 1.1)
    hidden_pace_bias_std: float = 0.10
    traffic_enabled: bool = True
    traffic_window: float = 1.5
    dirty_air_loss: float = 0.30
    pass_pace_advantage: float = 0.70
    passing_loss: float = 0.35
    minimum_headway: float = 0.10
    reactive_rivals: bool = True
    cover_window: float = 6.0
    cover_min_age: int = 8
    undercut_lookahead: int = 2
    final_position_penalty: float = 8.0
    search_horizon: int = 6

    def __post_init__(self):
        super().__post_init__()
        if len(self.rival_initial_gaps) != 2 or len(self.rival_pace_offsets) != 2 or len(self.rival_wear_factors) != 2:
            raise ValueError("The controlled task has exactly two rivals")
        if min(self.initial_gap_std, self.hidden_pace_bias_std,
               self.dirty_air_loss, self.pass_pace_advantage, self.passing_loss,
               self.minimum_headway, self.final_position_penalty) < 0:
            raise ValueError("Traffic costs, noise and position weight must be nonnegative")
        if self.traffic_window <= 0 or self.search_horizon < 1 or self.cover_window <= 0:
            raise ValueError("Traffic window, search horizon and cover window must be positive")
        if self.cover_min_age < self.min_stint_laps or self.undercut_lookahead < 0:
            raise ValueError("Invalid rival reaction settings")


@dataclass(frozen=True)
class TrafficScenario:
    config: TrafficConfig
    seed: int
    regime: str
    cars: tuple[Scenario, Scenario, Scenario]
    initial_elapsed: np.ndarray
    rival_reaction_factors: np.ndarray


@dataclass(frozen=True)
class PublicSnapshot:
    completed_laps: int
    elapsed: tuple[float, float, float]
    pitted: tuple[bool, bool, bool]


@dataclass(frozen=True)
class TrafficObservation:
    """Entire policy information boundary; no environment/scenario references."""
    features: np.ndarray
    action_mask: np.ndarray
    completed_laps: int
    ego: MultiObservation
    rivals: tuple[MultiObservation, MultiObservation]
    rival_gaps: tuple[float, float]
    previous_rival_gaps: tuple[float, float]
    pitted_last_lap: tuple[bool, bool, bool]
    elapsed_time: float
    config: TrafficConfig


def traffic_config_from_mapping(parameters: dict[str, Any] | None = None) -> TrafficConfig:
    values = dict(parameters or {})
    unknown = set(values) - set(TrafficConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown traffic configuration fields: {sorted(unknown)}")
    for name in ("rival_initial_gaps", "rival_pace_offsets", "rival_wear_factors"):
        if name in values:
            values[name] = tuple(values[name])
    return TrafficConfig(**values)


def _car_config(config: TrafficConfig, index: int) -> TrafficConfig:
    if index == 0:
        return config
    return replace(config,
        base_lap_time=config.base_lap_time + config.rival_pace_offsets[index - 1],
        medium_degradation=config.medium_degradation * config.rival_wear_factors[index - 1],
        hard_degradation=config.hard_degradation * config.rival_wear_factors[index - 1])


def sample_traffic_scenario(seed: int, config: TrafficConfig | None = None,
        regime: str = "nominal", randomize_config: bool = False,
        randomization_mode: str = "relative_priors_v2") -> TrafficScenario:
    cfg = config or TrafficConfig()
    # Reuse the declared relative-prior family but keep an independent random
    # stream for initial gaps, rival biases and reaction factors.
    cfg = sample_multi_scenario(seed, cfg, "nominal", randomize_config,
        randomization_mode).config
    if regime == "difficult_passing":
        cfg = replace(cfg, pass_pace_advantage=cfg.pass_pace_advantage * 2,
            dirty_air_loss=cfg.dirty_air_loss * 1.5)
        sampling_regime = "nominal"
    elif regime == "nonreactive_rivals":
        cfg = replace(cfg, reactive_rivals=False)
        sampling_regime = "nominal"
    elif regime == "clear_air":
        cfg = replace(cfg, traffic_enabled=False)
        sampling_regime = "nominal"
    elif regime in ("cheap_pit", "expensive_pit"):
        factor = .55 if regime == "cheap_pit" else 1.5
        cfg = replace(cfg, pit_loss=cfg.pit_loss * factor)
        sampling_regime = "nominal"
    else:
        sampling_regime = regime
    rng = np.random.default_rng(np.random.SeedSequence([seed, 86243]))
    elapsed = np.r_[0., np.asarray(cfg.rival_initial_gaps) + rng.normal(0, cfg.initial_gap_std, 2)]
    reaction = rng.uniform(.8, 1.2, 2)
    cars = []
    for i in range(3):
        car_seed = int(np.random.SeedSequence([seed, i, 7949]).generate_state(1)[0])
        s = sample_multi_scenario(car_seed, _car_config(cfg, i), sampling_regime)
        bias = float(rng.normal(0, cfg.hidden_pace_bias_std))
        # A hidden constant pace deviation is part of the precomputed exogenous
        # path, never written into the policy-facing nominal configuration.
        s = replace(s, process_noise=s.process_noise + bias)
        cars.append(s)
    # Pace-channel delay/noise may be modified by the regime; all cars share
    # the declared known observation settings of the ego configuration.
    cfg = cars[0].config
    return TrafficScenario(cfg, seed, regime, tuple(cars), elapsed, reaction)


def apply_traffic(start_times: np.ndarray, free_lap_times: np.ndarray,
        pit_costs: np.ndarray, config: TrafficConfig) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Pure lapwise rejoin/catch model; each crossed car incurs a pass cost.

    Pit loss is charged exactly once by shifting phase before rejoin. For a
    caught car, insufficient pace advantage blocks the follower at a minimum
    finishing headway. A successful pass must overcome its explicit time cost.
    Cars are processed in initial phase order; every potentially crossed
    preceding car is considered, preventing cost-free multiple passes.
    """
    start = np.asarray(start_times, dtype=float) + np.asarray(pit_costs, dtype=float)
    free = np.asarray(free_lap_times, dtype=float)
    finish = start + free
    delay = np.zeros(3)
    passes: list[tuple[int, int]] = []
    if not config.traffic_enabled:
        return finish, delay, passes
    order = np.argsort(start, kind="stable")
    processed: list[int] = []
    for index in order:
        candidate = float(start[index] + free[index])
        # Nearest final-time obstacle first; a block also prevents jumping cars
        # in front of it. Each successful crossing pays a separate pass cost.
        for ahead in sorted(processed, key=lambda j: finish[j], reverse=True):
            start_gap = max(0., float(start[index] - start[ahead]))
            end_gap = candidate - finish[ahead]
            proximity = max(0., 1. - max(0., min(start_gap, end_gap)) / config.traffic_window)
            if proximity:
                candidate += config.dirty_air_loss * proximity
            if candidate < finish[ahead] + config.minimum_headway:
                advantage = free[ahead] - free[index]
                passing_finish = candidate + config.passing_loss
                if advantage >= config.pass_pace_advantage and passing_finish <= finish[ahead] - config.minimum_headway:
                    candidate = passing_finish
                    passes.append((int(index), int(ahead)))
                else:
                    candidate = max(candidate, float(finish[ahead] + config.minimum_headway))
                    break
        # A later encounter can consume enough time to undo an earlier pass.
        # Resolve the final headways front-to-rear and count only crossings
        # actually completed at this lap boundary. Spent attempt time remains
        # a delay; it can never improve the unobstructed lap time.
        for ahead in sorted(processed, key=lambda j: finish[j]):
            if abs(candidate - finish[ahead]) < config.minimum_headway - 1e-12:
                candidate = float(finish[ahead] + config.minimum_headway)
        passes = [(a, b) for a, b in passes if a != index or
            candidate <= finish[b] - config.minimum_headway + 1e-12]
        finish[index] = candidate
        delay[index] = max(0., candidate - start[index] - free[index])
        processed.append(int(index))
    return finish, delay, passes


class TrafficEnv:
    def __init__(self, scenario: TrafficScenario):
        self.scenario = scenario
        self.config = scenario.config
        self.cars = [MultiStopEnv(s) for s in scenario.cars]
        for i, car in enumerate(self.cars):
            car.elapsed = float(scenario.initial_elapsed[i])
        self.completed_laps = 0
        self.done = False
        self.trace: list[dict] = []
        self.traffic_loss = np.zeros(3)
        self.cover_responses = np.zeros(2, dtype=int)
        self.undercut_responses = np.zeros(2, dtype=int)
        self.snapshots = [self._snapshot((False, False, False))]

    def _snapshot(self, pitted) -> PublicSnapshot:
        return PublicSnapshot(self.completed_laps,
            tuple(float(c.elapsed) for c in self.cars), tuple(bool(v) for v in pitted))

    def action_mask(self):
        return self.cars[0].action_mask()

    def observation(self) -> TrafficObservation:
        cfg = self.config
        ego = self.cars[0].observation()
        rivals = tuple(car.observation() for car in self.cars[1:])
        gaps = tuple(float(c.elapsed - self.cars[0].elapsed) for c in self.cars[1:])
        previous = self.snapshots[-2] if len(self.snapshots) > 1 else self.snapshots[-1]
        previous_gaps = tuple(float(previous.elapsed[i] - previous.elapsed[0]) for i in (1, 2))
        f = list(ego.features.copy())
        # Two redundant v2 statistics become declared known physics/reaction
        # inputs in this NEW interface; v2 saved checkpoints remain untouched.
        f[8] = cfg.passing_loss if cfg.traffic_enabled else 0.
        f[15] = cfg.cover_window / 10 if cfg.reactive_rivals else 0.
        for i, rival in enumerate(rivals):
            absolute_residual = float(rival.features[4] * 5 + cfg.rival_pace_offsets[i])
            f.extend([gaps[i] / 30, float(rival.current_compound == "HARD"),
                rival.tyre_age / cfg.n_laps, rival.stops_used / cfg.max_stops,
                float(rival.hard_used), absolute_residual / 5,
                rival.estimated_medium_wear / .2, rival.estimated_hard_wear / .12,
                rival.medium_wear_std / .05, rival.hard_wear_std / .05])
        f.extend([cfg.traffic_window / 3 if cfg.traffic_enabled else 0.,
            cfg.dirty_air_loss if cfg.traffic_enabled else 0.,
            cfg.pass_pace_advantage / 2 if cfg.traffic_enabled else 0.,
            cfg.final_position_penalty / 20])
        # Version2 explicitly includes public reaction history and all known
        # policy-relevant parameters that were previously implicit constants.
        # This avoids giving the search teacher information absent from the
        # learner's representation when crossing scenario families.
        f.extend([previous_gaps[0] / 30, previous_gaps[1] / 30,
            *[float(v) for v in self.snapshots[-1].pitted],
            cfg.minimum_headway, cfg.cover_min_age / cfg.n_laps,
            cfg.undercut_lookahead / cfg.n_laps,
            cfg.rival_pace_offsets[0] / 2, cfg.rival_pace_offsets[1] / 2,
            cfg.rival_wear_factors[0], cfg.rival_wear_factors[1],
            cfg.measurement_noise_std, cfg.process_noise_std,
            cfg.degradation_relative_std, cfg.hard_wear_correlation,
            cfg.cliff_strength, cfg.search_horizon / cfg.n_laps,
            cfg.min_stint_laps / cfg.n_laps, cfg.max_stops / 2])
        return TrafficObservation(np.asarray(f, dtype=np.float32), ego.action_mask,
            self.completed_laps, ego, rivals, gaps, previous_gaps,
            self.snapshots[-1].pitted, float(self.cars[0].elapsed), cfg)

    def _rival_action(self, index: int) -> tuple[int, str]:
        """Uses only observed own pace and public past/current race state."""
        cfg = self.config
        observation = self.cars[index].observation()
        normal = MultiSearchPolicy().act(observation)
        if not cfg.reactive_rivals or not observation.action_mask[1:].any():
            return normal, "nominal_plan"
        current = self.snapshots[-1]
        previous = self.snapshots[-2] if len(self.snapshots) > 1 else current
        # The cover test uses a publicly observed stop from the COMPLETED lap
        # and the pre-stop gap. Ego's current action is not in this snapshot.
        old_gap = previous.elapsed[index] - previous.elapsed[0]
        reaction_window = cfg.cover_window * self.scenario.rival_reaction_factors[index - 1]
        cover = current.pitted[0] and abs(old_gap) <= reaction_window and \
            observation.tyre_age >= cfg.cover_min_age
        if cover:
            costs = multi_action_costs(observation)
            costs[0] = np.inf
            return int(np.argmin(costs)), "cover_ego_stop"
        if index == 2 and observation.tyre_age >= cfg.cover_min_age:
            gap = current.elapsed[index] - current.elapsed[0]
            plan, _ = best_remaining_plan(observation.config,
                observation.completed_laps, observation.tyre_age,
                observation.current_compound == "HARD", observation.stops_used,
                observation.hard_used, medium_wear=observation.estimated_medium_wear,
                hard_wear=observation.estimated_hard_wear)
            if 0 < gap <= reaction_window and plan and \
                    0 <= plan[0][0] - self.completed_laps <= cfg.undercut_lookahead:
                costs = multi_action_costs(observation)
                costs[0] = np.inf
                return int(np.argmin(costs)), "undercut_ego"
        return normal, "nominal_plan"

    def potential(self) -> float:
        # Nominal free-air potential is a conditioning baseline only; terminal
        # zero makes its episode sum telescope even with traffic/rank rewards.
        return 0. if self.done else self.cars[0].potential()

    def step(self, ego_action: int):
        if self.done:
            raise RuntimeError("Episode is terminal")
        if ego_action not in (0, 1, 2) or not self.action_mask()[ego_action]:
            _, reward, _, _ = self.cars[0].step(ego_action)
            self.done = True
            return self.observation(), reward, True, self.info()
        # ALL rival actions are computed before applying the ego action.
        rival_choices = [self._rival_action(i) for i in (1, 2)]
        actions = [ego_action] + [choice[0] for choice in rival_choices]
        before = np.array([car.elapsed for car in self.cars])
        free_laps, pit_costs = np.zeros(3), np.zeros(3)
        ego_reward = 0.
        for i, (car, action) in enumerate(zip(self.cars, actions)):
            _, reward, _, _ = car.step(int(action))
            pit_costs[i] = car.scenario.actual_pit_loss if action else 0.
            free_laps[i] = car.elapsed - before[i] - pit_costs[i]
            if i == 0:
                ego_reward = reward
        finish, delay, passes = apply_traffic(before, free_laps, pit_costs, self.config)
        for i, car in enumerate(self.cars):
            car.elapsed = float(finish[i])
            lap, age, hard, measured = car._records[-1]
            car._records[-1] = (lap, age, hard, measured + float(delay[i]))
        self.traffic_loss += delay
        for i, (_, reason) in enumerate(rival_choices):
            self.cover_responses[i] += reason == "cover_ego_stop"
            self.undercut_responses[i] += reason == "undercut_ego"
        self.completed_laps += 1
        self.done = self.completed_laps == self.config.n_laps
        self.snapshots.append(self._snapshot(tuple(action != 0 for action in actions)))
        self.trace.append({"lap": self.completed_laps,
            "actions": list(map(int, actions)), "rival_reasons": [c[1] for c in rival_choices],
            "start_elapsed": before.tolist(), "pit_costs": pit_costs.tolist(),
            "free_lap_times": free_laps.tolist(), "traffic_delays": delay.tolist(),
            "finish_elapsed": finish.tolist(), "passes": passes})
        reward = ego_reward - float(delay[0])
        if self.done:
            reward -= self.config.final_position_penalty * (self.ego_position() - 1)
        return self.observation(), float(reward), self.done, self.info()

    def ego_position(self) -> int:
        # Stable index order breaks exact time ties reproducibly.
        order = np.argsort(np.array([c.elapsed for c in self.cars]), kind="stable")
        return int(np.flatnonzero(order == 0)[0]) + 1

    def info(self) -> dict:
        ego = self.cars[0]
        position = self.ego_position()
        penalty = self.config.final_position_penalty * (position - 1)
        return {"race_time": ego.elapsed, "finish_position": position,
            "position_penalty_seconds": penalty,
            "objective_seconds": ego.elapsed + penalty,
            "objective_definition": "ego race time plus declared final-position penalty",
            "pit_plan": list(ego.pit_plan), "stops_used": ego.stops_used,
            "ego_traffic_loss_seconds": float(self.traffic_loss[0]),
            "cover_response_count": int(self.cover_responses.sum()),
            "undercut_response_count": int(self.undercut_responses.sum()),
            "rival_pit_plans": [list(c.pit_plan) for c in self.cars[1:]],
            "rival_race_times": [c.elapsed for c in self.cars[1:]],
            "completed_laps": self.completed_laps,
            "invalid_actions": ego.invalid_actions,
            "valid_finish": self.done and all(c.info()["valid_finish"] for c in self.cars)}


def belief_env(observation: TrafficObservation) -> TrafficEnv:
    """Build a forecast world solely from public observation and known priors.

    No actual scenario, seed, future noise or latent reaction factor is read.
    Hidden wear is replaced by causal posterior estimates; future noise is zero
    (a conditional-mean forecast), cliff parameters and reaction factors use
    nominal priors. Missing delayed pace observations stay missing.
    """
    cfg = observation.config
    public = (observation.ego,) + observation.rivals
    scenarios = []
    for i, car in enumerate(public):
        known = _car_config(cfg, i)
        scenarios.append(Scenario(known, -1, "public_belief",
            car.estimated_medium_wear, car.estimated_hard_wear,
            known.medium_quadratic, known.hard_quadratic,
            known.cliff_age, known.cliff_strength, known.pit_loss,
            np.zeros(cfg.n_laps), np.zeros(cfg.n_laps)))
    elapsed = np.r_[observation.elapsed_time,
        observation.elapsed_time + np.asarray(observation.rival_gaps)]
    forecast = TrafficScenario(cfg, -1, "public_belief", tuple(scenarios),
        elapsed, np.ones(2))
    env = TrafficEnv(forecast)
    env.completed_laps = observation.completed_laps
    for i, (car, state) in enumerate(zip(env.cars, public)):
        car.completed_laps = observation.completed_laps
        car.tyre_age = state.tyre_age
        car.current_hard = state.current_compound == "HARD"
        car.stops_used = state.stops_used
        car.hard_used = state.hard_used
        # Earlier stop timing is irrelevant to future dynamics; public count,
        # current compound/age and current pitted flags remain available.
        car.pit_plan = []
        car.elapsed = float(elapsed[i])
        car.done = observation.completed_laps == cfg.n_laps
        car._records = list(zip(state.observed_laps, state.observed_ages,
            (c == "HARD" for c in state.observed_compounds), state.observed_residuals))
    previous = PublicSnapshot(max(0, observation.completed_laps - 1),
        tuple(np.r_[observation.elapsed_time,
            observation.elapsed_time + np.asarray(observation.previous_rival_gaps)]),
        (False, False, False))
    current = PublicSnapshot(observation.completed_laps, tuple(elapsed), observation.pitted_last_lap)
    env.snapshots = [previous, current]
    env.done = observation.completed_laps == cfg.n_laps
    return env


def projected_objective(env: TrafficEnv) -> float:
    """Short rollout terminal estimate: nominal free-air tails for all cars."""
    if env.done:
        return env.info()["objective_seconds"]
    finishes = []
    for car in env.cars:
        o = car.observation()
        _, residual = best_remaining_plan(o.config, o.completed_laps, o.tyre_age,
            o.current_compound == "HARD", o.stops_used, o.hard_used,
            medium_wear=o.estimated_medium_wear, hard_wear=o.estimated_hard_wear)
        remaining = o.config.n_laps - o.completed_laps
        base = remaining * o.config.base_lap_time + o.config.fuel_effect_per_lap * \
            np.arange(o.completed_laps, o.config.n_laps).sum()
        finishes.append(car.elapsed + base + residual)
    order = np.argsort(finishes, kind="stable")
    rank = int(np.flatnonzero(order == 0)[0]) + 1
    return float(finishes[0] + env.config.final_position_penalty * (rank - 1))


def traffic_action_costs(o: TrafficObservation) -> np.ndarray:
    """Causal short-branch search teacher; not an oracle or realized future."""
    values = np.full(3, np.inf)
    for action in np.flatnonzero(o.action_mask):
        branch = belief_env(o)
        branch.step(int(action))
        horizon = min(o.config.search_horizon, o.config.n_laps - o.completed_laps)
        for _ in range(max(0, horizon - 1)):
            if branch.done:
                break
            # Fixed causal continuation avoids recursive/exponential search.
            next_action = MultiSearchPolicy().act(branch.cars[0].observation())
            branch.step(next_action)
        values[action] = projected_objective(branch)
    return values


class TrafficSearchPolicy:
    def act(self, observation: TrafficObservation) -> int:
        if observation.action_mask.sum() == 1:
            return int(np.flatnonzero(observation.action_mask)[0])
        return int(np.argmin(traffic_action_costs(observation)))


def conservative_traffic_costs(observation: TrafficObservation,
        minimum_predicted_gain_s: float = 1.0) -> np.ndarray:
    """A declared regularizer against small, model-sensitive deviations.

    Retain the strong free-air action unless branch search predicts at least
    the chosen gain. This is a policy design parameter, not physical race cost.
    """
    if minimum_predicted_gain_s < 0:
        raise ValueError("Conservative margin cannot be negative")
    values = traffic_action_costs(observation)
    baseline = MultiSearchPolicy().act(observation.ego)
    adjusted = values.copy()
    for action in np.flatnonzero(observation.action_mask):
        if action != baseline:
            adjusted[action] += minimum_predicted_gain_s
    return adjusted


class TrafficConservativePolicy:
    def __init__(self, minimum_predicted_gain_s: float = 1.0):
        self.minimum_predicted_gain_s = minimum_predicted_gain_s

    def act(self, observation: TrafficObservation) -> int:
        if observation.action_mask.sum() == 1:
            return int(np.flatnonzero(observation.action_mask)[0])
        return int(np.argmin(conservative_traffic_costs(observation,
            self.minimum_predicted_gain_s)))


class TrafficFreeAirPolicy:
    """Strong causal free-air planner, deliberately ignoring rival interactions."""
    def act(self, observation: TrafficObservation) -> int:
        return MultiSearchPolicy().act(observation.ego)


class TrafficFixedPolicy:
    def act(self, observation: TrafficObservation) -> int:
        o = observation.ego
        if not o.action_mask[0]:
            return 2
        if not o.hard_used and o.completed_laps >= round(o.config.n_laps * .42) and o.action_mask[2]:
            return 2
        return 0


def traffic_rollout(policy, scenario: TrafficScenario) -> dict:
    env = TrafficEnv(scenario)
    while not env.done:
        env.step(int(policy.act(env.observation())))
    return {**env.info(), "seed": scenario.seed, "regime": scenario.regime,
        "reference_type": "none; raw objective components, no oracle regret"}


def traffic_toy_oracle(scenario: TrafficScenario) -> tuple[list[tuple[int, str]], float]:
    """Exact privileged enumeration for <=14-lap verification cases ONLY."""
    cfg = scenario.config
    if cfg.n_laps > 14:
        raise ValueError("Exhaustive traffic reference is restricted to <=14-lap toy tests")
    arrays = candidate_plans(cfg.n_laps, 0, 0, False, 0, False,
        cfg.max_stops, cfg.min_stint_laps)
    best_plan, best_score = None, float("inf")
    for t1, c1, t2, c2 in zip(*arrays):
        plan = [(int(t1), "HARD" if c1 else "MEDIUM")]
        if t2 < cfg.n_laps:
            plan.append((int(t2), "HARD" if c2 else "MEDIUM"))
        env = TrafficEnv(scenario)
        schedule = dict(plan)
        while not env.done:
            compound = schedule.get(env.completed_laps)
            env.step(0 if compound is None else 2 if compound == "HARD" else 1)
        score = env.info()["objective_seconds"]
        if score < best_score:
            best_plan, best_score = plan, score
    return best_plan, float(best_score)
