"""Train a fast policy by distilling a CAUSAL search teacher, not an oracle.

Labels are generated only from training-partition scenarios and noisy causal
observations. This is supervised planner compression. Optional later DQN
fine-tuning is a separate RL experiment and must preserve the initial candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .multistop import (MULTI_ACTION_COUNT, MULTI_OBSERVATION_SIZE, MultiStopConfig,
    multi_action_costs, multi_config_from_mapping)
from .policies import single_action_costs
from .rl import (ACTION_COUNT, OBSERVATION_SIZE, DQNPolicy, QNetwork,
    TRAIN_SEED_MAX, VALIDATION_SEED_MIN, _atomic_torch_save, _device, _make_env,
    evaluate_policy, validation_values, validation_definition)
from .sim import RaceConfig, config_from_mapping
from .traffic import (TRAFFIC_OBSERVATION_SIZE, TRAFFIC_ACTION_COUNT,
    TRAFFIC_INTERFACE_VERSION, TrafficConfig, traffic_action_costs,
    traffic_config_from_mapping, conservative_traffic_costs)


@dataclass
class DistillConfig:
    task: str = "multi_stop"
    seed: int = 17
    examples: int = 40_000
    hidden: int = 256
    epochs: int = 60
    batch_size: int = 1024
    learning_rate: float = 0.001
    teacher_action_probability: float = 0.65
    single_action_sampling: float = 0.1
    validation_count: int = 96
    patience: int = 12
    device: str = "auto"
    max_seconds: float | None = None
    cpu_threads: int = 3
    teacher_profile: str = "search"
    minimum_predicted_gain_s: float = 1.0


def generate_teacher_data(output: Path, cfg: DistillConfig, race: RaceConfig,
                           deadline: float | None = None) -> dict:
    rng = np.random.default_rng(cfg.seed)
    multi = cfg.task == "multi_stop"
    if cfg.task == "traffic":
        if cfg.teacher_profile == "free_air":
            teacher_costs = lambda o: multi_action_costs(o.ego)
        elif cfg.teacher_profile == "conservative":
            teacher_costs = lambda o: conservative_traffic_costs(o, cfg.minimum_predicted_gain_s)
        elif cfg.teacher_profile == "search":
            teacher_costs = traffic_action_costs
        else:
            raise ValueError("Unknown traffic teacher profile")
    else:
        if cfg.teacher_profile != "search":
            raise ValueError("Teacher profiles are configured only for the traffic task")
        teacher_costs = multi_action_costs if multi else single_action_costs
    observations, targets, masks, seeds = [], [], [], []
    used_seeds = []
    while len(observations) < cfg.examples:
        if deadline is not None and time.perf_counter() >= deadline and len(observations) >= min(100, cfg.examples):
            break
        seed = int(rng.integers(0, TRAIN_SEED_MAX))
        used_seeds.append(seed)
        env = _make_env(seed, race, cfg.task, randomize_config=True)
        while not env.done and len(observations) < cfg.examples:
            o = env.observation()
            legal = np.flatnonzero(o.action_mask)
            if len(legal) > 1:
                costs = teacher_costs(o)
                if not np.isfinite(costs[legal]).all():
                    raise RuntimeError("Causal teacher has no finite legal-action plan")
                best = int(np.argmin(costs))
                advantages = np.zeros_like(costs)
                advantages[legal] = -np.minimum(costs[legal] - costs[best], 100.) * 0.1
                keep = True
            else:
                best = int(legal[0])
                advantages = np.zeros(len(o.action_mask), dtype=float)
                keep = rng.random() < cfg.single_action_sampling
            if keep:
                observations.append(o.features.copy())
                targets.append(advantages.astype(np.float32))
                masks.append(o.action_mask.copy())
                seeds.append(seed)
            action = best if rng.random() < cfg.teacher_action_probability else int(rng.choice(legal))
            env.step(action)
        if len(used_seeds) % 200 == 0:
            print(json.dumps({"phase": "teacher_data", "episodes": len(used_seeds),
                "examples": len(observations), "target": cfg.examples}), flush=True)
    path = output / "training_data.npz"
    np.savez_compressed(path, features=np.stack(observations), targets=np.stack(targets),
        masks=np.stack(masks), scenario_seeds=np.asarray(seeds, dtype=np.int64))
    labels = np.stack(targets).copy()
    labels[~np.stack(masks)] = -np.inf
    counts = np.bincount(labels.argmax(1), minlength=labels.shape[1])
    metadata = {"source": "synthetic, causal-search teacher under declared simulator assumptions",
        "teacher": "estimated noisy-history wear + nominal priors; no hidden Scenario or oracle",
        "teacher_profile": cfg.teacher_profile,
        "minimum_predicted_gain_s": cfg.minimum_predicted_gain_s if cfg.teacher_profile == "conservative" else None,
        "task": cfg.task, "seed": cfg.seed, "examples": len(observations),
        "requested_examples": cfg.examples, "generation_complete": len(observations) == cfg.examples,
        "training_episode_count": len(used_seeds), "unique_training_scenarios": len(set(used_seeds)),
        "scenario_seed_min": int(min(seeds)), "scenario_seed_max": int(max(seeds)),
        "teacher_action_counts": counts.tolist(), "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "race_config": asdict(race), "generator_config": asdict(cfg),
        "target": "negative causal-planner action-cost gap in seconds, scaled0.1, capped100seconds"}
    (output / "training_data_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def decision_latency(policy, observations, repetitions=300, warmup=30) -> dict:
    """Warm, single-observation end-to-end act latency on this process/hardware.

    Does not include environment stepping, oracle evaluation, or model loading.
    DQN .act() synchronizes GPU output by copying the selected action to CPU.
    """
    if not observations:
        raise ValueError("Latency benchmark needs observations")
    for i in range(warmup):
        policy.act(observations[i % len(observations)])
    samples = []
    for i in range(repetitions):
        started = time.perf_counter_ns()
        policy.act(observations[i % len(observations)])
        samples.append((time.perf_counter_ns() - started) / 1e6)
    return {"n": repetitions, "warmup": warmup,
        "p50_ms": float(np.median(samples)), "p95_ms": float(np.quantile(samples, .95)),
        "mean_ms": float(np.mean(samples)),
        "scope": "warm single-observation act() latency; excludes model loading, environment and oracle"}


def train_distillation(output_dir, config: DistillConfig | None = None,
                       race_config: RaceConfig | None = None, resume=None) -> dict:
    cfg = config or DistillConfig()
    if min(cfg.examples, cfg.epochs, cfg.hidden, cfg.batch_size, cfg.validation_count) < 1:
        raise ValueError("Distillation sizes must be positive")
    if not 0 <= cfg.teacher_action_probability <= 1:
        raise ValueError("Teacher action probability outside0..1")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    race = race_config or (TrafficConfig() if cfg.task == "traffic" else MultiStopConfig() if cfg.task == "multi_stop" else RaceConfig())
    if cfg.task == "traffic" and not isinstance(race, TrafficConfig):
        race = traffic_config_from_mapping(asdict(race))
    if cfg.task == "multi_stop" and not isinstance(race, MultiStopConfig):
        race = multi_config_from_mapping(asdict(race))
    started = time.perf_counter()
    torch.set_num_threads(cfg.cpu_threads)
    device = _device(cfg.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(cfg.seed + 941)
    obs_size = TRAFFIC_OBSERVATION_SIZE if cfg.task == "traffic" else MULTI_OBSERVATION_SIZE if cfg.task == "multi_stop" else OBSERVATION_SIZE
    actions = TRAFFIC_ACTION_COUNT if cfg.task == "traffic" else MULTI_ACTION_COUNT if cfg.task == "multi_stop" else ACTION_COUNT
    interface = TRAFFIC_INTERFACE_VERSION if cfg.task == "traffic" else "multi_stop_v2_obs22_actions3" if cfg.task == "multi_stop" else "single_stop_v1_obs18_actions2"
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        legacy = {"teacher_profile": "search", "minimum_predicted_gain_s": 1.0}
        changed = [key for key, value in asdict(cfg).items()
            if key not in {"epochs", "max_seconds", "device", "cpu_threads"} and saved["distill_config"].get(key, legacy.get(key)) != value]
        if changed or saved["race_config"] != asdict(race):
            raise ValueError(f"Distillation resume semantics changed: {changed}")
        original_data = Path(saved["dataset_path"])
        data_path = out / "training_data.npz"
        if original_data.resolve() != data_path.resolve():
            import shutil
            shutil.copyfile(original_data, data_path)
            shutil.copyfile(original_data.with_name("training_data_manifest.json"), out / "training_data_manifest.json")
    elif not (out / "training_data.npz").exists():
        # Reserve a small part of the invocation budget for one validation and
        # checkpoint even if generation has to stop early near a campaign end.
        deadline = started + max(0., cfg.max_seconds - 15.) if cfg.max_seconds is not None else None
        generate_teacher_data(out, cfg, race, deadline)
    data_path = out / "training_data.npz"
    manifest = json.loads((out / "training_data_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest["data_sha256"]:
        raise ValueError("Teacher dataset checksum mismatch")
    generation_fields = ("seed", "teacher_action_probability", "single_action_sampling",
        "teacher_profile", "minimum_predicted_gain_s")
    legacy = {"teacher_profile": "search", "minimum_predicted_gain_s": 1.0}
    if manifest["task"] != cfg.task or manifest["race_config"] != json.loads(json.dumps(asdict(race))) or \
            manifest.get("requested_examples", manifest["examples"]) != cfg.examples or \
            any(manifest["generator_config"].get(k, legacy.get(k)) != asdict(cfg)[k] for k in generation_fields):
        raise ValueError("Existing teacher dataset does not match requested task/config/examples")
    data = np.load(data_path)
    x = torch.as_tensor(data["features"], device=device)
    y = torch.as_tensor(data["targets"], device=device)
    masks = torch.as_tensor(data["masks"], device=device)
    model = QNetwork(cfg.hidden, obs_size, actions).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-5)
    best, history, first_epoch = float("inf"), [], 0
    best_state, best_epoch = None, 0
    if resume:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        best, history, first_epoch = saved.get("best_validation_score", saved.get("best_validation_regret_s")), saved["history"], saved["epoch"]
        best_state, best_epoch = saved["best_model"], saved["best_epoch"]
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])

    def checkpoint(epoch):
        metadata = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "train_config": {"hidden": cfg.hidden, "task": cfg.task},
            "distill_config": asdict(cfg), "race_config": asdict(race),
            "observation_size": obs_size, "action_count": actions,
            "policy_interface_version": interface,
            "training_method": "supervised causal-search action-advantage distillation",
            "teacher_privileged": False, "epoch": epoch, "history": history,
            "best_validation_score": best, "best_model": best_state,
            **({"best_validation_regret_s": best} if cfg.task != "traffic" else {}),
            "best_epoch": best_epoch, "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(), "dataset_path": str(data_path.resolve()),
            "dataset_sha256": manifest["data_sha256"]}
        _atomic_torch_save(metadata, out / "latest.pt")
        if best_state is not None:
            _atomic_torch_save({"model": best_state, "train_config": {"hidden": cfg.hidden, "task": cfg.task},
                "distill_config": asdict(cfg), "race_config": asdict(race),
                "observation_size": obs_size, "action_count": actions,
                "policy_interface_version": interface,
                "training_method": metadata["training_method"], "teacher_privileged": False,
                "validation_mean_score": best, "epoch": best_epoch,
                **({"validation_mean_regret_s": best} if cfg.task != "traffic" else {}),
                "dataset_sha256": manifest["data_sha256"]}, out / "best.pt")

    stop_reason = "epoch_target"
    for epoch in range(first_epoch, cfg.epochs):
        if cfg.max_seconds is not None and time.perf_counter() - started >= cfg.max_seconds and history:
            stop_reason = "wall_time_budget"
            break
        model.train()
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), cfg.batch_size):
            idx = torch.as_tensor(order[start:start + cfg.batch_size], device=device)
            pred = model(x[idx])
            mask = masks[idx]
            pred = pred - pred.masked_fill(~mask, -torch.inf).max(1, keepdim=True).values
            # Give decision boundaries more weight than already-obvious bad stops.
            targets = y[idx]
            sorted_costs = targets.masked_fill(~mask, -torch.inf).sort(descending=True).values
            gap = -sorted_costs[:, 1] if actions > 1 else torch.zeros(len(idx), device=device)
            weight = 1. + 4. * (gap < .2)
            element_loss = nn.functional.smooth_l1_loss(pred, targets, reduction="none")
            per_state = (element_loss * mask).sum(1) / mask.sum(1)
            loss = (per_state * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        rows = evaluate_policy(DQNPolicy(model, device), race, cfg.validation_count,
            seed_start=VALIDATION_SEED_MIN)
        regrets = validation_values(rows, cfg.task)
        value = float(regrets.mean())
        if value < best:
            best, best_epoch = value, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        record = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
            "validation_mean_score": value, "validation_p95_score": float(np.quantile(regrets, .95)),
            "validation_score_definition": validation_definition(cfg.task),
            **({"validation_mean_regret_s": value, "validation_p95_regret_s": float(np.quantile(regrets, .95))} if cfg.task != "traffic" else
                {"validation_mean_race_time_s": float(np.mean([r["race_time"] for r in rows])),
                 "validation_mean_position": float(np.mean([r["finish_position"] for r in rows])),
                 "validation_mean_position_penalty_s": float(np.mean([r["position_penalty_seconds"] for r in rows]))}),
            "validation_invalid_rate": float(np.mean([not r["valid_finish"] for r in rows])),
            "elapsed_seconds": time.perf_counter() - started}
        history.append(record)
        (out / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        checkpoint(epoch + 1)
        print(json.dumps(record), flush=True)
        if cfg.patience > 0 and epoch + 1 - best_epoch >= cfg.patience:
            stop_reason = "validation_plateau"
            break
    if not history:
        raise RuntimeError("No distillation epoch completed")
    summary = {"training_method": "supervised causal-search action-advantage distillation",
        "teacher_privileged": False, "distill_config": asdict(cfg), "race_config": asdict(race),
        "best_validation_score": best, "best_epoch": best_epoch,
        "validation_score_definition": validation_definition(cfg.task),
        **({"best_validation_regret_s": best} if cfg.task != "traffic" else {}),
        "epochs_completed": history[-1]["epoch"], "stop_reason": stop_reason,
        "elapsed_seconds": time.perf_counter() - started,
        "best_checkpoint": str((out / "best.pt").resolve()),
        "dataset_sha256": manifest["data_sha256"], "validation_seed_start": VALIDATION_SEED_MIN,
        "training_examples": manifest["examples"],
        "requested_training_examples": cfg.examples,
        "teacher_generation_complete": manifest.get("generation_complete", True),
        "final_scenarios_used": False}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/strategy/distilled-multi-seed17")
    parser.add_argument("--task", choices=["single_stop", "multi_stop", "traffic"], default="multi_stop")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples", type=int, default=40000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--validation-count", type=int, default=96)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--race-config")
    parser.add_argument("--resume")
    parser.add_argument("--teacher-profile", choices=["search", "free_air", "conservative"], default="search")
    parser.add_argument("--minimum-predicted-gain", type=float, default=1.0)
    args = parser.parse_args()
    params = json.loads(Path(args.race_config).read_text()) if args.race_config else None
    race = traffic_config_from_mapping(params) if args.task == "traffic" else multi_config_from_mapping(params) if args.task == "multi_stop" else config_from_mapping(params)
    cfg = DistillConfig(task=args.task, seed=args.seed, examples=args.examples,
        epochs=args.epochs, hidden=args.hidden, batch_size=args.batch_size,
        learning_rate=args.learning_rate, validation_count=args.validation_count,
        patience=args.patience, device=args.device, max_seconds=args.max_seconds,
        teacher_profile=args.teacher_profile, minimum_predicted_gain_s=args.minimum_predicted_gain)
    print(json.dumps(train_distillation(args.output, cfg, race, args.resume), indent=2), flush=True)


if __name__ == "__main__":
    main()
