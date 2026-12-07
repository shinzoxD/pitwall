"""Paired, held-out strategy evaluation. No training/checkpoint selection here."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .policies import RecedingHorizonPolicy, ThresholdPolicy, rollout
from .rl import DQNPolicy, DEVELOPMENT_SEED_MIN, FINAL_SEED_MIN, evaluate_policy
from .sim import RaceConfig, RaceEnv, config_from_mapping, sample_scenario
from .multistop import (MultiStopConfig, MultiFixedPolicy, MultiSearchPolicy,
    MultiStopEnv, multi_config_from_mapping, multi_rollout, sample_multi_scenario)
from .traffic import TrafficConfig, TRAFFIC_REGIMES, traffic_config_from_mapping


REGIMES = ("nominal", "wear_shift", "late_cliff", "delayed_feed", "noisy_feed")
MULTI_REGIMES = REGIMES + ("cheap_pit", "expensive_pit")


def source_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parent
    paths = list(package.glob("*.py"))
    root = package.parents[1]
    paths.extend(p for p in (root / "pyproject.toml", root / "requirements-lock.txt") if p.exists())
    return {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def freeze_selection(checkpoints, path, config, task="single_stop", count=256,
                     regimes=REGIMES, seed_start=FINAL_SEED_MIN):
    if seed_start < FINAL_SEED_MIN:
        raise ValueError("Frozen final protocol must use reserved seeds >= 9000000")
    lock_path = Path(path)
    if lock_path.exists():
        raise FileExistsError("Selection lock already exists; preserve the frozen record")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    locked = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "task": task, "race_config": json.loads(json.dumps(asdict(config))), "count": count,
        "regimes": list(regimes), "seed_start": seed_start,
        "checkpoint_sha256": sorted(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in checkpoints),
        "source_sha256": source_hashes(),
        "protocol": "Final seeds reserved until checkpoint and source selection frozen; no tuning from final results"}
    lock_path.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    return locked


def verify_selection_lock(checkpoints, path, config, task, count, regimes, seed_start):
    locked = json.loads(Path(path).read_text(encoding="utf-8"))
    current = {"task": task, "race_config": json.loads(json.dumps(asdict(config))), "count": count,
        "regimes": list(regimes), "seed_start": seed_start,
        "checkpoint_sha256": sorted(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in checkpoints),
        "source_sha256": source_hashes()}
    differences = [key for key, value in current.items() if locked.get(key) != value]
    if differences:
        raise ValueError(f"Frozen final selection no longer matches: {differences}")
    return locked


def paired_mean_interval(differences: np.ndarray, seed: int = 571,
                         resamples: int = 2000) -> dict:
    differences = np.asarray(differences, dtype=float)
    if not len(differences):
        raise ValueError("Cannot bootstrap an empty comparison")
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(len(differences), size=(resamples, len(differences)))].mean(axis=1)
    return {"mean_seconds": float(differences.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "bootstrap_resamples": resamples,
        "n_paired_scenarios": len(differences)}


def evaluate(checkpoints: list[str | Path], output_dir: str | Path,
             config: RaceConfig | None = None, count: int = 256,
             seed_start: int = DEVELOPMENT_SEED_MIN, device: str = "cpu",
             regimes: tuple[str, ...] | None = None, task: str = "single_stop",
             final: bool = False, selection_lock: str | Path | None = None,
             latency_repetitions: int = 200) -> dict:
    if task == "traffic":
        from .traffic_benchmark import evaluate_traffic
        return evaluate_traffic(checkpoints, output_dir, config, count, seed_start,
            device, regimes, final, selection_lock, latency_repetitions)
    cfg = config or (MultiStopConfig() if task == "multi_stop" else RaceConfig())
    if task == "multi_stop" and not isinstance(cfg, MultiStopConfig):
        cfg = multi_config_from_mapping(asdict(cfg))
    regimes = regimes or (MULTI_REGIMES if task == "multi_stop" else REGIMES)
    if count < 1 or seed_start < DEVELOPMENT_SEED_MIN:
        raise ValueError("Benchmark requires positive count and development/final seed partition")
    if final:
        if seed_start < FINAL_SEED_MIN or not selection_lock:
            raise ValueError("Final benchmark requires reserved seeds >=9000000 and a frozen selection lock")
        verify_selection_lock(checkpoints, selection_lock, cfg, task, count, regimes, seed_start)
    elif seed_start + count > FINAL_SEED_MIN:
        raise ValueError("Reserved final seeds require --final and --selection-lock")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    policies = {"fixed_42pct": MultiFixedPolicy(), "causal_search": MultiSearchPolicy()} if task == "multi_stop" else {
        "fixed_42pct": ThresholdPolicy(0.42),
        "causal_search": RecedingHorizonPolicy(),
        "risk_aware_search": RecedingHorizonPolicy(9, 0.3),
    }
    rows: list[dict] = []
    runtimes: dict[str, float] = {}
    policy_metadata: dict[str, dict] = {}
    for regime in regimes:
        # Common random numbers: every policy sees exactly these latent/noise paths.
        scenario_builder = sample_multi_scenario if task == "multi_stop" else sample_scenario
        rollout_fn = multi_rollout if task == "multi_stop" else rollout
        scenarios = [scenario_builder(seed_start + i, cfg, regime) for i in range(count)]
        for name, policy in policies.items():
            started = time.perf_counter()
            results = [rollout_fn(policy, s) for s in scenarios]
            runtimes[f"{regime}/{name}"] = time.perf_counter() - started
            rows.extend({**r, "policy": name} for r in results)
        for index, checkpoint in enumerate(checkpoints):
            checkpoint = Path(checkpoint)
            policy = DQNPolicy.load(checkpoint, device)
            method = policy.metadata.get("training_method", "")
            prefix = "distilled" if "distillation" in method else "ppo" if "ppo" in method.lower() else "dqn"
            name = f"{prefix}_{checkpoint.parent.name}"
            if name in policy_metadata and policy_metadata[name]["checkpoint"] != str(checkpoint.resolve()):
                name = f"{name}_{index}"
            if name not in policy_metadata:
                policy_metadata[name] = {"checkpoint": str(checkpoint.resolve()),
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "training_provenance": policy.metadata}
            expected_actions = 3 if task == "multi_stop" else 2
            if policy.model.action_count != expected_actions:
                raise ValueError("Checkpoint task/interface does not match benchmark task")
            started = time.perf_counter()
            results = evaluate_policy(policy, cfg, count, seed_start, regime)
            runtimes[f"{regime}/{name}"] = time.perf_counter() - started
            rows.extend({**r, "policy": name} for r in results)
    columns = list(rows[0])
    with (out / "strategy_cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summaries, comparisons = [], []
    policy_names = sorted({r["policy"] for r in rows})
    for regime in regimes:
        by_policy = {name: sorted([r for r in rows if r["policy"] == name and r["regime"] == regime],
            key=lambda r: r["seed"]) for name in policy_names}
        for name, cases in by_policy.items():
            regret = np.array([r["regret_seconds"] for r in cases])
            summary = {"regime": regime, "policy": name, "n": len(cases),
                "mean_regret_s": float(regret.mean()),
                "median_regret_s": float(np.median(regret)),
                "p90_regret_s": float(np.quantile(regret, 0.9)),
                "p95_regret_s": float(np.quantile(regret, 0.95)),
                "max_regret_s": float(regret.max()),
                "invalid_finish_rate": float(np.mean([not r["valid_finish"] for r in cases])),
                "mean_first_pit_after_lap": float(np.mean([
                    r["pit_plan"][0][0] if task == "multi_stop" else r["pit_after_lap"]
                    for r in cases if (r.get("pit_plan") if task == "multi_stop" else r.get("pit_after_lap") is not None)])),
                "mean_stop_count": float(np.mean([r.get("stops_used", 1) for r in cases])),
                "evaluation_wall_seconds": runtimes[f"{regime}/{name}"]}
            summaries.append(summary)
            if name in policy_metadata:
                for baseline in policies:
                    differences = np.array([a["regret_seconds"] - b["regret_seconds"]
                        for a, b in zip(by_policy[baseline], cases)])
                    assert [r["seed"] for r in by_policy[baseline]] == [r["seed"] for r in cases]
                    comparisons.append({"regime": regime, "agent": name, "baseline": baseline,
                        "positive_means_agent_faster": True, **paired_mean_interval(differences),
                        "agent_win_fraction": float(np.mean(differences > 1e-8)),
                        "tie_fraction": float(np.mean(np.abs(differences) <= 1e-8))})
    report = {"scope": "one-car dry free-air race; one or two stops with medium/hard compound choice; fresh sets available" if task == "multi_stop" else "one-car dry free-air race; exactly one medium-to-hard stop; minimum stint constraint",
        "evaluation_role": "final_frozen" if final else "development_iterative",
        "final_selection_lock": str(selection_lock) if final else None,
        "reference": "clairvoyant optimal fixed pit lap in this simulator, with true wear/cliff knowledge",
        "counterfactual_validity": "model-dependent simulated outcomes; not proof of beating real F1 team decisions",
        "limitations": ([] if task == "multi_stop" else ["Exactly one stop makes pit loss additive and irrelevant to optimal timing; pit-loss robustness is not evaluated"]) + [
            "Known base/fuel correction is assumed for noisy pace observations",
            "Latent wear/cliff distributions are assumptions; root forecast calibration supplies priors only"],
        "common_random_numbers": "same latent scenario, process-noise and measurement-noise arrays for every policy, independent of action sequence",
        "race_config": asdict(cfg), "seed_start": seed_start,
        "count_per_regime": count, "regimes": list(regimes),
        "checkpoints": policy_metadata,
        "checkpoint_selection": "Final report requires frozen source/config/checkpoint selection; iterative development reports may guide further experiments",
        "summaries": summaries, "paired_comparisons": comparisons}
    if latency_repetitions > 0:
        from .distill import decision_latency
        teacher = MultiSearchPolicy() if task == "multi_stop" else RecedingHorizonPolicy()
        observations = []
        for i in range(4):
            scenario = (sample_multi_scenario if task == "multi_stop" else sample_scenario)(2_010_000 + i, cfg)
            env = MultiStopEnv(scenario) if task == "multi_stop" else RaceEnv(scenario)
            while not env.done:
                observation = env.observation()
                if observation.action_mask.sum() > 1 and env.completed_laps % 2 == 0:
                    observations.append(observation)
                env.step(teacher.act(observation))
        latency = {name: decision_latency(policy, observations, latency_repetitions)
            for name, policy in policies.items()}
        for checkpoint in checkpoints:
            checkpoint = Path(checkpoint)
            p = DQNPolicy.load(checkpoint, device)
            method = p.metadata.get("training_method", "")
            prefix = "distilled" if "distillation" in method else "ppo" if "ppo" in method.lower() else "dqn"
            name = f"{prefix}_{checkpoint.parent.name}"
            latency[f"{name}/{device}"] = decision_latency(
                p, observations, latency_repetitions)
            if device != "cpu":
                latency[f"{name}/cpu"] = decision_latency(
                    DQNPolicy.load(checkpoint, "cpu"), observations, latency_repetitions)
        report["decision_latency"] = latency
        report["latency_protocol"] = "Identical causal decision observations from validation-partition scenarios; warm single-observation act calls; baseline CPU and model requested device, plus CPU when different; shared machine load may affect timings"
    (out / "strategy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Strategy benchmark", "", report["scope"], "", "Results are conditional on the simulator; the oracle is clairvoyant.", "",
        "| Regime | Policy | Mean regret (s) | P95 regret (s) | Invalid finishes |",
        "| --- | --- | ---: | ---: | ---: |"]
    for r in summaries:
        lines.append(f"| {r['regime']} | {r['policy']} | {r['mean_regret_s']:.3f} | {r['p95_regret_s']:.3f} | {r['invalid_finish_rate']:.1%} |")
    lines += ["", "Regret is race time above the scenario's clairvoyant best fixed pit plan.",
        "Paired confidence intervals and every scenario result are in the JSON and CSV files.",
        "Training, validation, development, and reserved final seed ranges are disjoint. Stress regimes perturb wear, cliffs, delay, measurement noise, or (multi-stop only) pit loss.",
        "Evaluation role: " + report["evaluation_role"]]
    (out / "strategy_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
        for i, metric in enumerate(["mean_regret_s", "p95_regret_s"]):
            x = np.arange(len(regimes))
            width = 0.8 / len(policy_names)
            for j, name in enumerate(policy_names):
                values = [next(r[metric] for r in summaries if r["regime"] == regime and r["policy"] == name) for regime in regimes]
                axes[i].bar(x - 0.4 + width * (j + 0.5), values, width, label=name)
            axes[i].set_xticks(x, [r.replace("_", "\n") for r in regimes])
            axes[i].set_ylabel("Seconds above clairvoyant simulator reference")
            axes[i].set_title("Mean regret" if i == 0 else "95th-percentile regret")
        axes[0].legend(fontsize=8)
        fig.suptitle("Strategy robustness — simulated, " + ("one/two-stop" if task == "multi_stop" else "one-stop") + " scope")
        fig.savefig(out / "strategy_benchmark.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--output", default="artifacts/strategy/benchmark")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--race-config")
    parser.add_argument("--regime", action="append")
    parser.add_argument("--task", choices=["single_stop", "multi_stop", "traffic"], default="single_stop")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--selection-lock")
    parser.add_argument("--freeze-selection", help="Create the immutable final protocol lock and exit without evaluating")
    parser.add_argument("--latency-repetitions", type=int, default=200)
    args = parser.parse_args()
    parameters = json.loads(Path(args.race_config).read_text()) if args.race_config else None
    cfg = traffic_config_from_mapping(parameters) if args.task == "traffic" else multi_config_from_mapping(parameters) if args.task == "multi_stop" else config_from_mapping(parameters)
    regimes = tuple(args.regime) if args.regime else (TRAFFIC_REGIMES if args.task == "traffic" else MULTI_REGIMES if args.task == "multi_stop" else REGIMES)
    seed_start = args.seed_start if args.seed_start is not None else FINAL_SEED_MIN if args.final or args.freeze_selection else DEVELOPMENT_SEED_MIN
    if args.freeze_selection:
        print(json.dumps(freeze_selection(args.checkpoint, args.freeze_selection, cfg,
            args.task, args.count, regimes, seed_start), indent=2))
        return
    report = evaluate(args.checkpoint, args.output, cfg, args.count,
        seed_start, args.device, regimes, args.task, args.final, args.selection_lock,
        args.latency_repetitions)
    print(json.dumps({"summaries": report["summaries"], "paired_comparisons": report["paired_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
