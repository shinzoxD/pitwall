"""Experimental public-belief particle search; never the actual future.

The joint Gaussian pace posterior is an approximation: intercept, medium wear
and hard wear are fitted from public noisy pace, with nominal curvature/cliff
subtracted. Traffic/model mismatch can bias it. Particles draw only from that
public posterior and declared priors, not from a true Scenario or its seed.
Every action branch reuses the same forecast exogenous paths per particle.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .multistop import MultiSearchPolicy
from .sim import wear_penalty
from .traffic import (TrafficObservation, TrafficEnv, belief_env,
    projected_objective)


def linear_pace_posterior(public_car) -> tuple[np.ndarray, np.ndarray]:
    """Approximate posterior over [constant pace bias, medium wear, hard wear].

    Input is solely a public MultiObservation. The prior is declared in its
    known config. Correlated wear priors and observation noise are explicit.
    This is not claimed to identify physical tyre condition from F1 telemetry.
    """
    cfg = public_car.config
    sigma = np.array([max(.001, cfg.hidden_pace_bias_std),
        max(.002, cfg.medium_degradation * cfg.degradation_relative_std),
        max(.002, cfg.hard_degradation * cfg.degradation_relative_std)])
    prior_cov = np.diag(sigma**2)
    prior_cov[1, 2] = prior_cov[2, 1] = cfg.hard_wear_correlation * sigma[1] * sigma[2]
    prior_cov += np.eye(3) * 1e-10
    prior_mean = np.array([0., cfg.medium_degradation, cfg.hard_degradation])
    precision = np.linalg.inv(prior_cov)
    information = precision @ prior_mean
    if public_car.observed_laps:
        age = np.asarray(public_car.observed_ages, dtype=float)
        hard = np.asarray([c == "HARD" for c in public_car.observed_compounds])
        x = np.column_stack([np.ones(len(age)), age * ~hard, age * hard])
        offset = np.where(hard, cfg.hard_offset, cfg.medium_offset)
        quadratic = np.where(hard, cfg.hard_quadratic, cfg.medium_quadratic) * age**2
        nominal_cliff = np.where(hard, 0., cfg.cliff_strength * np.maximum(age - cfg.cliff_age, 0)**2)
        y = np.asarray(public_car.observed_residuals) - offset - quadratic - nominal_cliff
        variance = max(1e-5, cfg.measurement_noise_std**2 + cfg.process_noise_std**2)
        precision += x.T @ x / variance
        information += x.T @ y / variance
    covariance = np.linalg.inv(precision)
    covariance = (covariance + covariance.T) / 2
    mean = covariance @ information
    return mean, covariance


def _paired_normal(rng, count, shape):
    if count == 1:
        return np.zeros((1, *shape))
    half = rng.normal(size=(count // 2, *shape))
    return np.concatenate([half, -half], axis=0)


def _paired_uniform(rng, count, shape):
    if count == 1:
        return np.full((1, *shape), .5)
    half = rng.uniform(size=(count // 2, *shape))
    return np.concatenate([half, 1. - half], axis=0)


def public_particle_worlds(observation: TrafficObservation, count: int = 4,
        seed: int = 2718) -> list[TrafficEnv]:
    """Forecast-only worlds; no true scenario argument or private access."""
    if count != 1 and (count < 2 or count % 2):
        raise ValueError("Use one point forecast or a positive even particle count")
    rng = np.random.default_rng(seed)
    cfg = observation.config
    gaussian = _paired_normal(rng, count, (3, 6))
    uniforms = _paired_uniform(rng, count, (3, 3))
    process = _paired_normal(rng, count, (3, cfg.n_laps))
    measurement = _paired_normal(rng, count, (3, cfg.n_laps))
    reactions = _paired_uniform(rng, count, (2,))
    posterior = [linear_pace_posterior(o) for o in (observation.ego,) + observation.rivals]
    worlds = []
    for p in range(count):
        world = belief_env(observation)
        replacements = []
        for i, car in enumerate(world.cars):
            known = car.config
            mean, covariance = posterior[i]
            pace_bias, medium, hard = mean + np.linalg.cholesky(covariance + np.eye(3) * 1e-12) @ gaussian[p, i, :3]
            cliff_age = max(8., known.cliff_age + known.cliff_age_std * gaussian[p, i, 3])
            actual_pit_loss = max(0., known.pit_loss + known.pit_loss_std * gaussian[p, i, 4])
            s = replace(car.scenario,
                medium_degradation=float(max(.002, medium)),
                hard_degradation=float(max(.002, hard)),
                medium_quadratic=float(known.medium_quadratic * (.65 + .7 * uniforms[p, i, 0])),
                hard_quadratic=float(known.hard_quadratic * (.65 + .7 * uniforms[p, i, 1])),
                cliff_age=float(cliff_age),
                cliff_strength=float(known.cliff_strength * (.65 + .7 * uniforms[p, i, 2])),
                actual_pit_loss=float(actual_pit_loss),
                process_noise=process[p, i] * known.process_noise_std + float(pace_bias),
                measurement_noise=measurement[p, i] * known.measurement_noise_std)
            replacements.append(s)
            car.scenario = s
        world.scenario = replace(world.scenario, cars=tuple(replacements),
            regime="public_joint_posterior_particles",
            rival_reaction_factors=.8 + .4 * reactions[p])
        worlds.append(world)
    return worlds


def particle_action_costs(observation: TrafficObservation, count: int = 4,
        seed: int = 2718, minimum_predicted_gain_s: float = 4.) -> np.ndarray:
    """Average common-world branch objectives, optionally regularized to baseline.

    Count1 is a joint-posterior point-forecast control. It differs from the old
    zero-intercept mean model, enabling a study to separate posterior modelling
    changes from the effect of Monte Carlo averaging.
    """
    if minimum_predicted_gain_s < 0:
        raise ValueError("Conservative margin must be nonnegative")
    worlds = public_particle_worlds(observation, count, seed)
    values = np.full(3, np.inf)
    for action in np.flatnonzero(observation.action_mask):
        outcomes = []
        for public_world in worlds:
            # Only FORECAST worlds built above from public information are
            # copied. Actual environments/scenario arrays are never available.
            branch = copy.deepcopy(public_world)
            branch.step(int(action))
            horizon = min(observation.config.search_horizon,
                observation.config.n_laps - observation.completed_laps)
            for _ in range(max(0, horizon - 1)):
                if branch.done:
                    break
                branch.step(MultiSearchPolicy().act(branch.cars[0].observation()))
            outcomes.append(projected_objective(branch))
        values[action] = np.mean(outcomes)
    baseline = MultiSearchPolicy().act(observation.ego)
    for action in np.flatnonzero(observation.action_mask):
        if action != baseline:
            values[action] += minimum_predicted_gain_s
    return values


class ParticleTrafficPolicy:
    def __init__(self, count: int = 4, seed: int = 2718,
            minimum_predicted_gain_s: float = 4.):
        self.count = count
        self.seed = seed
        self.minimum_predicted_gain_s = minimum_predicted_gain_s

    def act(self, observation: TrafficObservation) -> int:
        if observation.action_mask.sum() == 1:
            return int(np.flatnonzero(observation.action_mask)[0])
        return int(np.argmin(particle_action_costs(observation, self.count,
            self.seed, self.minimum_predicted_gain_s)))
