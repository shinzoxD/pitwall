"""Paired controlled-traffic evaluation, with raw score components and no oracle."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .rl import (DEVELOPMENT_SEED_MIN, FINAL_SEED_MIN, DQNPolicy,
    evaluate_policy)
from .traffic import (TRAFFIC_REGIMES, TRAFFIC_OBSERVATION_SIZE, TrafficConfig,
    TrafficConservativePolicy, TrafficEnv, TrafficFixedPolicy, TrafficFreeAirPolicy, TrafficSearchPolicy,
    sample_traffic_scenario, traffic_config_from_mapping, traffic_rollout)


def scenario_fingerprint(scenario) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(scenario.initial_elapsed, dtype=np.float64).tobytes())
    h.update(np.asarray(scenario.rival_reaction_factors, dtype=np.float64).tobytes())
    for car in scenario.cars:
        h.update(car.process_noise.tobytes())
        h.update(car.measurement_noise.tobytes())
        h.update(np.asarray([car.medium_degradation, car.hard_degradation,
            car.medium_quadratic, car.hard_quadratic, car.cliff_age,
            car.cliff_strength, car.actual_pit_loss], dtype=np.float64).tobytes())
    return h.hexdigest()


def evaluate_traffic(checkpoints, output_dir, config=None, count=128,
        seed_start=DEVELOPMENT_SEED_MIN, device="cpu", regimes=None,
        final=False, selection_lock=None, latency_repetitions=200,
        baseline_names=None):
    from .strategy_benchmark import paired_mean_interval, verify_selection_lock
    cfg = config or TrafficConfig()
    if not isinstance(cfg, TrafficConfig):
        cfg = traffic_config_from_mapping(asdict(cfg))
    regimes = tuple(regimes or TRAFFIC_REGIMES)
    if count < 1 or seed_start < DEVELOPMENT_SEED_MIN:
        raise ValueError("Traffic evaluation requires positive count and development/final seeds")
    if final:
        if seed_start < FINAL_SEED_MIN or not selection_lock:
            raise ValueError("Final traffic evaluation requires reserved seeds and frozen selection lock")
        verify_selection_lock(checkpoints, selection_lock, cfg, "traffic", count, regimes, seed_start)
    elif seed_start + count > FINAL_SEED_MIN:
        raise ValueError("Reserved final seeds require --final and a frozen selection lock")
    if final and baseline_names is not None:
        raise ValueError("Final traffic protocol uses the fixed full baseline set")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    baselines = {"fixed_42pct": TrafficFixedPolicy(),
        "free_air_search": TrafficFreeAirPolicy(), "reactive_traffic_search": TrafficSearchPolicy(),
        "conservative_traffic_search_4s": TrafficConservativePolicy(4.)}
    if baseline_names is not None:
        if not baseline_names or len(set(baseline_names)) != len(baseline_names) or set(baseline_names) - set(baselines):
            raise ValueError("Requested baseline names must be nonempty, unique and supported")
        baselines = {name: baselines[name] for name in baseline_names}
    learned = {}
    provenance = {}
    for index, path in enumerate(checkpoints):
        path = Path(path)
        policy = DQNPolicy.load(path, device)
        if policy.model.observation_size != TRAFFIC_OBSERVATION_SIZE:
            raise ValueError("Traffic evaluation requires an explicit66-feature traffic checkpoint")
        method = policy.metadata.get("training_method", "")
        prefix = "distilled" if "distillation" in method else "ppo" if "ppo" in method.lower() else "dqn"
        name = f"{prefix}_{path.parent.name}"
        if name in learned:
            name += f"_{index}"
        learned[name] = policy
        provenance[name] = {"checkpoint": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "training_provenance": policy.metadata}
    cases, runtimes = [], {}
    for regime in regimes:
        scenarios = [sample_traffic_scenario(seed_start + i, cfg, regime) for i in range(count)]
        fingerprints = {s.seed: scenario_fingerprint(s) for s in scenarios}
        for name, policy in baselines.items():
            started = time.perf_counter()
            rows = [traffic_rollout(policy, s) for s in scenarios]
            runtimes[f"{regime}/{name}"] = time.perf_counter() - started
            cases.extend({**row, "policy": name,
                "scenario_sha256": fingerprints[row["seed"]]} for row in rows)
        for name, policy in learned.items():
            started = time.perf_counter()
            rows = evaluate_policy(policy, cfg, count, seed_start, regime)
            runtimes[f"{regime}/{name}"] = time.perf_counter() - started
            cases.extend({**row, "policy": name,
                "scenario_sha256": fingerprints[row["seed"]]} for row in rows)
    with (out / "traffic_cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    summaries, comparisons = [], []
    for regime in regimes:
        grouped = {name: sorted([r for r in cases if r["regime"] == regime and r["policy"] == name],
            key=lambda r: r["seed"]) for name in list(baselines) + list(learned)}
        for name, rows in grouped.items():
            objective = np.array([r["objective_seconds"] for r in rows])
            summaries.append({"regime": regime, "policy": name, "n": len(rows),
                "mean_objective_s": float(objective.mean()),
                "p95_objective_s": float(np.quantile(objective, .95)),
                "mean_race_time_s": float(np.mean([r["race_time"] for r in rows])),
                "mean_finish_position": float(np.mean([r["finish_position"] for r in rows])),
                "mean_position_penalty_s": float(np.mean([r["position_penalty_seconds"] for r in rows])),
                "mean_traffic_loss_s": float(np.mean([r["ego_traffic_loss_seconds"] for r in rows])),
                "mean_stop_count": float(np.mean([r["stops_used"] for r in rows])),
                "mean_cover_responses": float(np.mean([r["cover_response_count"] for r in rows])),
                "mean_undercut_responses": float(np.mean([r["undercut_response_count"] for r in rows])),
                "invalid_finish_rate": float(np.mean([not r["valid_finish"] for r in rows])),
                "evaluation_wall_seconds": runtimes[f"{regime}/{name}"]})
            if name in learned:
                for baseline in baselines:
                    other = grouped[baseline]
                    assert [r["scenario_sha256"] for r in other] == [r["scenario_sha256"] for r in rows]
                    diff = np.array([a["objective_seconds"] - b["objective_seconds"] for a, b in zip(other, rows)])
                    comparisons.append({"regime": regime, "agent": name, "baseline": baseline,
                        "comparison_metric": "race time plus configured final-position penalty, seconds",
                        "positive_means_agent_better_objective": True,
                        **paired_mean_interval(diff),
                        "mean_race_time_improvement_s": float(np.mean([a["race_time"] - b["race_time"] for a, b in zip(other, rows)])),
                        "mean_position_improvement": float(np.mean([a["finish_position"] - b["finish_position"] for a, b in zip(other, rows)]))})
    report = {"scope": "controlled three-car dry lapwise rejoin/traffic and causal reacting rivals; one/two medium-hard stops",
        "classification": "assumption-driven strategy stress test, not validated real-F1 counterfactuals",
        "evaluation_role": "final_frozen" if final else "development_iterative",
        "race_config": asdict(cfg), "count_per_regime": count,
        "seed_start": seed_start, "regimes": list(regimes),
        "final_selection_lock": str(selection_lock) if final else None,
        "reference": "No normal-task oracle; raw race time, finish rank and weighted objective reported separately",
        "objective": "ego race time + final_position_penalty * (finish_position - 1)",
        "baseline_configuration": {"policy_names": list(baselines), "search_horizon": cfg.search_horizon,
            "conservative_minimum_predicted_gain_s": 4.,
            "conservative_selection_evidence": "validation-only grid selected4s; fresh development did not establish objective superiority; retain free-air fallback"},
        "paired_protocol": "same hidden scenario and exogenous lap/car noise arrays; every policy branch recomputes rival reactions causally",
        "limitations": ["Pit cost shifts phase before rejoin; within-lap geometry, lapping, safety cars and weather are omitted",
            "Noisy pace is delayed by observation_delay; public timing/tyre status is assumed current",
            "Search teacher uses raw public pace history; learned policy uses66features with pace moments, current/previous gaps, pit flags and known reaction/physics parameters",
            "Short conditional-mean branch rollout uses nominal free-air tails, not the actual future",
            "Position improvements and race-time improvements are different; weighted score is a declared training objective"],
        "checkpoints": provenance, "summaries": summaries, "paired_comparisons": comparisons}
    if latency_repetitions > 0:
        from .distill import decision_latency
        observations = []
        env = TrafficEnv(sample_traffic_scenario(2_010_000, cfg))
        driver = TrafficFreeAirPolicy()
        while not env.done:
            o = env.observation()
            if o.action_mask.sum() > 1:
                observations.append(o)
            env.step(driver.act(o))
        report["decision_latency"] = {name: decision_latency(p, observations, latency_repetitions)
            for name, p in {**baselines, **learned}.items()}
        if device != "cpu":
            for name, meta in provenance.items():
                report["decision_latency"][f"{name}/cpu"] = decision_latency(
                    DQNPolicy.load(meta["checkpoint"], "cpu"), observations, latency_repetitions)
        report["latency_protocol"] = "identical validation-partition observations; warm single-observation act calls; excludes environment, oracle, model loading; machine load affects timings"
    (out / "traffic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Controlled traffic benchmark", "", report["classification"], "",
        "| Regime | Policy | Race time (s) | Finish rank | Position penalty (s) | Objective (s) | Traffic loss (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in summaries:
        lines.append(f"| {r['regime']} | {r['policy']} | {r['mean_race_time_s']:.3f} | {r['mean_finish_position']:.2f} | {r['mean_position_penalty_s']:.3f} | {r['mean_objective_s']:.3f} | {r['mean_traffic_loss_s']:.3f} |")
    lines += ["", "Every result is conditional on the simplified declared physics and rival rules.",
        "There is no normal-task oracle regret claim. Paired objective differences and component differences are in JSON."]
    (out / "traffic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
