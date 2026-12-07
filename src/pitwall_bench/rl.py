"""Reproducible Double-DQN training on the bounded strategy simulator.

The agent learns from simulated interactions, not historical team decisions.
Checkpoints include optimizer, replay, RNG and live environment states so a
resume continues the same run. Validation scenarios choose the best policy;
the test seeds are used only by the separate benchmark command.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .sim import ACTION_COUNT, OBSERVATION_SIZE, Observation, RaceConfig, RaceEnv, config_from_mapping, oracle_plan, sample_scenario
from .multistop import (MULTI_ACTION_COUNT, MULTI_OBSERVATION_SIZE, MULTI_INTERFACE_VERSION,
    MultiStopConfig, MultiStopEnv, multi_config_from_mapping, multi_oracle_plan,
    sample_multi_scenario)
from .traffic import (TRAFFIC_OBSERVATION_SIZE, TRAFFIC_ACTION_COUNT,
    TRAFFIC_INTERFACE_VERSION, TrafficConfig, TrafficEnv,
    traffic_config_from_mapping, sample_traffic_scenario)


TRAIN_SEED_MIN = 0
TRAIN_SEED_MAX = 1_000_000
VALIDATION_SEED_MIN = 2_000_000
TEST_SEED_MIN = 3_000_000
DEVELOPMENT_SEED_MIN = TEST_SEED_MIN
FINAL_SEED_MIN = 9_000_000


@dataclass
class TrainConfig:
    total_steps: int = 600_000
    seed: int = 42
    n_envs: int = 32
    hidden: int = 128
    batch_size: int = 512
    replay_capacity: int = 150_000
    learning_starts: int = 5_000
    learning_rate: float = 0.0003
    reward_scale: float = 0.1
    n_step: int = 5
    update_every: int = 32
    target_every: int = 4_096
    validation_every: int = 25_000
    validation_count: int = 96
    epsilon_start: float = 1.0
    epsilon_end: float = 0.03
    epsilon_decay_steps: int = 300_000
    device: str = "auto"
    randomize_config: bool = True
    cpu_threads: int = 3
    max_seconds: float | None = None
    early_stop_patience: int = 8
    min_training_steps: int = 300_000
    potential_shaping: bool = True
    task: str = "single_stop"
    randomization_mode: str = "relative_priors_v2"
    initial_checkpoint: str | None = None

    def __post_init__(self):
        if min(self.n_envs, self.hidden, self.batch_size, self.replay_capacity,
               self.n_step, self.update_every, self.target_every,
               self.validation_every, self.validation_count, self.cpu_threads) < 1:
            raise ValueError("Network, buffer, update, and validation sizes must be positive")
        if self.total_steps < 0 or self.learning_rate <= 0 or self.reward_scale <= 0:
            raise ValueError("Invalid step target, learning rate or reward scale")
        if self.max_seconds is not None and self.max_seconds < 0:
            raise ValueError("Wall-time budget cannot be negative")
        if self.task not in ("single_stop", "multi_stop", "traffic"):
            raise ValueError("Unknown strategy task")


class QNetwork(nn.Module):
    def __init__(self, hidden: int = 128, observation_size: int = OBSERVATION_SIZE,
                 action_count: int = ACTION_COUNT):
        super().__init__()
        self.observation_size = observation_size
        self.action_count = action_count
        self.net = nn.Sequential(nn.Linear(observation_size, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, action_count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNPolicy:
    def __init__(self, model: QNetwork, device: str | torch.device = "cpu"):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.metadata: dict[str, Any] = {}

    @classmethod
    def load(cls, checkpoint: str | Path, device: str = "cpu") -> "DQNPolicy":
        # Only load local checkpoints produced by this project.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        dimensions = (state.get("observation_size", OBSERVATION_SIZE), state.get("action_count", ACTION_COUNT))
        interfaces = {(OBSERVATION_SIZE, ACTION_COUNT): "single_stop_v1_obs18_actions2",
            (MULTI_OBSERVATION_SIZE, MULTI_ACTION_COUNT): MULTI_INTERFACE_VERSION,
            (TRAFFIC_OBSERVATION_SIZE, TRAFFIC_ACTION_COUNT): TRAFFIC_INTERFACE_VERSION}
        if dimensions not in interfaces:
            raise ValueError(f"Unsupported policy interface dimensions: {dimensions}")
        declared = state.get("policy_interface_version")
        if declared is not None and declared != interfaces[dimensions]:
            raise ValueError("Checkpoint policy interface version does not match its dimensions")
        if dimensions[0] == TRAFFIC_OBSERVATION_SIZE and declared != TRAFFIC_INTERFACE_VERSION:
            raise ValueError("Traffic checkpoint requires explicit policy interface version")
        model = QNetwork(state["train_config"]["hidden"],
            state.get("observation_size", OBSERVATION_SIZE),
            state.get("action_count", ACTION_COUNT))
        model.load_state_dict(state["model"])
        policy = cls(model, device)
        policy.metadata = {key: state.get(key) for key in (
            "training_method", "teacher_privileged", "steps", "updates",
            "epoch", "validation_mean_regret_s", "initial_checkpoint")}
        if not policy.metadata["training_method"]:
            policy.metadata["training_method"] = "Double DQN reinforcement learning"
        return policy

    def act_many(self, observations: list[Observation]) -> np.ndarray:
        with torch.inference_mode():
            x = torch.as_tensor(np.stack([o.features for o in observations]), device=self.device)
            mask = torch.as_tensor(np.stack([o.action_mask for o in observations]), device=self.device)
            if not bool(mask.any(dim=1).all()):
                raise ValueError("Every policy row requires a legal action")
            raw = self.model(x)
            if not bool(torch.isfinite(raw[mask]).all()):
                raise FloatingPointError("Legal policy values must be finite")
            q = raw.masked_fill(~mask, -torch.inf)
            return q.argmax(dim=1).cpu().numpy()

    def act(self, observation: Observation) -> int:
        return int(self.act_many([observation])[0])


class ReplayBuffer:
    def __init__(self, capacity: int, observation_size: int = OBSERVATION_SIZE,
                 action_count: int = ACTION_COUNT):
        self.capacity = capacity
        self.size = 0
        self.index = 0
        self.obs = np.zeros((capacity, observation_size), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, action_count), dtype=bool)

    def add(self, obs, action, reward, next_obs, discount, mask):
        i = self.index
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.discounts[i], self.next_masks[i] = next_obs, discount, mask
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(self.size, size=batch_size)
        return tuple(torch.as_tensor(x[idx], device=device) for x in (
            self.obs, self.actions, self.rewards, self.next_obs,
            self.discounts, self.next_masks))


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but not available")
    return torch.device(name)


def evaluate_policy(policy: DQNPolicy, config: RaceConfig, count: int = 96,
                    seed_start: int = VALIDATION_SEED_MIN,
                    regime: str = "nominal", randomize_config: bool = False) -> list[dict]:
    task = "traffic" if policy.model.observation_size == TRAFFIC_OBSERVATION_SIZE else \
        "multi_stop" if policy.model.action_count == MULTI_ACTION_COUNT else "single_stop"
    if task == "traffic" and not isinstance(config, TrafficConfig):
        config = traffic_config_from_mapping(asdict(config))
    if task == "multi_stop" and not isinstance(config, MultiStopConfig):
        config = multi_config_from_mapping(asdict(config))
    envs = [_make_env(seed_start + i, config, task, regime,
        randomize_config=randomize_config) for i in range(count)]
    active = list(range(count))
    while active:
        observations = [envs[i].observation() for i in active]
        actions = policy.act_many(observations)
        for i, action in zip(active, actions):
            envs[i].step(int(action))
        active = [i for i in active if not envs[i].done]
    results = []
    for e in envs:
        if task == "traffic":
            results.append({**e.info(), "seed": e.scenario.seed, "regime": regime,
                "reference_type": "none; raw objective components, no oracle regret"})
            continue
        k, t = multi_oracle_plan(e.scenario) if task == "multi_stop" else oracle_plan(e.scenario)
        result = e.info()
        result.update(seed=e.scenario.seed, regime=regime,
            **({"oracle_plan": k} if task == "multi_stop" else {"oracle_pit_after_lap": k}), oracle_race_time=t,
            regret_seconds=float(e.elapsed - t), clairvoyant_reference=True)
        results.append(result)
    return results


def validation_values(rows: list[dict], task: str) -> np.ndarray:
    key = "objective_seconds" if task == "traffic" else "regret_seconds"
    return np.asarray([r[key] for r in rows], dtype=float)


def validation_definition(task: str) -> str:
    return "ego race time plus declared final-position penalty, seconds" if task == "traffic" else \
        "race time above clairvoyant simulator fixed-plan reference, seconds"


def _make_env(seed: int, config: RaceConfig, task: str, regime: str = "nominal",
              randomize_config: bool = False, randomization_mode: str = "relative_priors_v2"):
    if task == "single_stop":
        return RaceEnv(sample_scenario(seed, config, regime, randomize_config, randomization_mode))
    if task == "multi_stop":
        return MultiStopEnv(sample_multi_scenario(seed, config, regime, randomize_config, randomization_mode))
    if task == "traffic":
        return TrafficEnv(sample_traffic_scenario(seed, config, regime, randomize_config, randomization_mode))
    raise ValueError(f"Unknown task {task}")


def _atomic_torch_save(state: dict, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train(output_dir: str | Path, train_config: TrainConfig | None = None,
          race_config: RaceConfig | None = None, resume: str | Path | None = None) -> dict:
    cfg = train_config or TrainConfig()
    race = race_config or (TrafficConfig() if cfg.task == "traffic" else MultiStopConfig() if cfg.task == "multi_stop" else RaceConfig())
    if cfg.task == "traffic" and not isinstance(race, TrafficConfig):
        race = traffic_config_from_mapping(asdict(race))
    if cfg.task == "multi_stop" and not isinstance(race, MultiStopConfig):
        race = multi_config_from_mapping(asdict(race))
    observation_size = TRAFFIC_OBSERVATION_SIZE if cfg.task == "traffic" else MULTI_OBSERVATION_SIZE if cfg.task == "multi_stop" else OBSERVATION_SIZE
    action_count = TRAFFIC_ACTION_COUNT if cfg.task == "traffic" else MULTI_ACTION_COUNT if cfg.task == "multi_stop" else ACTION_COUNT
    interface_version = TRAFFIC_INTERFACE_VERSION if cfg.task == "traffic" else MULTI_INTERFACE_VERSION if cfg.task == "multi_stop" else "single_stop_v1_obs18_actions2"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.cpu_threads)
    device = _device(cfg.device)
    np_rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    # CPU and CUDA kernels may differ slightly across platforms; persist versions.
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    model, target = QNetwork(cfg.hidden, observation_size, action_count).to(device), QNetwork(cfg.hidden, observation_size, action_count).to(device)
    if cfg.initial_checkpoint and not resume:
        initial = DQNPolicy.load(cfg.initial_checkpoint, "cpu")
        if (initial.model.observation_size, initial.model.action_count) != (observation_size, action_count):
            raise ValueError("Initial checkpoint task/interface does not match RL task")
        model.load_state_dict(initial.model.state_dict())
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-5)
    replay = ReplayBuffer(cfg.replay_capacity, observation_size, action_count)
    envs = [_make_env(int(np_rng.integers(TRAIN_SEED_MIN, TRAIN_SEED_MAX)),
        race, cfg.task, randomize_config=cfg.randomize_config,
        randomization_mode=cfg.randomization_mode) for _ in range(cfg.n_envs)]
    queues = [deque() for _ in envs]
    steps, updates, episodes, best_regret = 0, 0, 0, float("inf")
    last_target, last_validation, next_update = 0, 0, cfg.learning_starts
    history: list[dict] = []
    best_model_state: dict[str, torch.Tensor] | None = None
    best_metadata: dict[str, Any] | None = None
    started = time.perf_counter()
    elapsed_before = 0.0
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        old_cfg = saved["train_config"]
        portable_fields = {"total_steps", "device", "cpu_threads", "max_seconds",
            "early_stop_patience", "min_training_steps"}
        legacy_defaults = {"potential_shaping": False, "task": "single_stop",
            "randomization_mode": "absolute_priors_v1", "initial_checkpoint": None}
        incompatible = [key for key, value in asdict(cfg).items()
            if key not in portable_fields and old_cfg.get(key, legacy_defaults.get(key)) != value]
        if incompatible:
            raise ValueError(f"Resume requires unchanged training semantics: {incompatible}")
        if saved["race_config"] != asdict(race):
            raise ValueError("Resume requires unchanged race priors")
        if cfg.task == "traffic" and saved.get("policy_interface_version") != interface_version:
            raise ValueError("Resume requires unchanged traffic interface version")
        model.load_state_dict(saved["model"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        for item in optimizer.state.values():
            for key, value in item.items():
                if isinstance(value, torch.Tensor):
                    item[key] = value.to(device)
        replay = saved["replay"]
        envs, queues = saved["envs"], saved["queues"]
        np_rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        steps, updates, episodes = saved["steps"], saved["updates"], saved["episodes"]
        best_regret, history = saved.get("best_validation_score", saved.get("best_validation_regret")), saved["history"]
        best_model_state = saved.get("best_model_state")
        best_metadata = saved.get("best_metadata")
        last_target, last_validation, next_update = saved["last_target"], saved["last_validation"], saved["next_update"]
        elapsed_before = saved.get("elapsed_seconds", 0.)

    metadata = {"train_config": asdict(cfg), "race_config": asdict(race),
        "policy_interface_version": interface_version,
        "observation_size": observation_size, "action_count": action_count,
        "domain_randomization": {"mode": cfg.randomization_mode,
            "relative_ranges": {"lap_count": [0.75, 1.25], "medium_offset": [0.6, 1.5],
                "wear_priors": [0.5, 1.6] if cfg.task in ("multi_stop", "traffic") else [0.65, 1.5],
                "cliff_age": [0.75, 1.25],
                "pit_loss": [0.5, 1.5] if cfg.task in ("multi_stop", "traffic") else [0.75, 1.25]}},
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "device": str(device), "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed_partitions": {"train": [TRAIN_SEED_MIN, TRAIN_SEED_MAX - 1],
            "validation": [VALIDATION_SEED_MIN, VALIDATION_SEED_MIN + cfg.validation_count - 1],
            "development": [DEVELOPMENT_SEED_MIN, FINAL_SEED_MIN - 1],
            "final": "9000000 onward; frozen selection lock required by benchmark"},
        "scope": "controlled three-car lapwise traffic/rejoin and causal reacting rivals, one/two stops; no safety cars or real-world counterfactual validation" if cfg.task == "traffic" else "one car, dry/free-air, one or two stops with medium/hard choice; latent wear and cliffs; no rivals or safety cars" if cfg.task == "multi_stop" else "one car, dry/free-air, exactly one medium-to-hard stop; latent wear and cliffs; no rivals or safety cars",
        "limitations": (["Pit loss is additive across mandatory one-stop plans and cannot affect the oracle pit timing"] if cfg.task == "single_stop" else []) + [
            "Observed residual pace assumes exact known base/fuel correction",
            "Randomized wear/cliff distributions are modelling assumptions, not identified physical tyre states"],
        "objective": validation_definition(cfg.task),
        "reward_observation_note": "Training rewards use realized simulator race-time costs; inference uses only causal noisy pace history",
        "potential_shaping": "Known nominal-prior remaining-cost potential; terminal potential zero; preserves undiscounted episode ranking" if cfg.potential_shaping else "disabled",
        "selection": "minimum mean declared score on fixed validation scenarios; final data never select checkpoints"}
    (out / "training_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if best_model_state is not None and not (out / "best.pt").exists():
        _atomic_torch_save({"model": best_model_state, "train_config": asdict(cfg),
            "observation_size": observation_size, "action_count": action_count,
            "policy_interface_version": interface_version,
            "race_config": asdict(race), **(best_metadata or {}),
            "selection": metadata["selection"]}, out / "best.pt")

    def save_checkpoint(path: Path):
        state = {"model": model.state_dict(), "target": target.state_dict(),
            "observation_size": observation_size, "action_count": action_count,
            "policy_interface_version": interface_version,
            "optimizer": optimizer.state_dict(), "train_config": asdict(cfg),
            "race_config": asdict(race), "steps": steps, "updates": updates,
            "episodes": episodes, "best_validation_score": best_regret,
            **({"best_validation_regret": best_regret} if cfg.task != "traffic" else {}),
            "best_model_state": best_model_state, "best_metadata": best_metadata,
            "history": history, "replay": replay, "envs": envs, "queues": queues,
            "numpy_rng": np_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "last_target": last_target, "last_validation": last_validation,
            "next_update": next_update,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started}
        _atomic_torch_save(state, path)

    def validate(loss: float | None):
        nonlocal best_regret, last_validation, best_model_state, best_metadata
        policy = DQNPolicy(model, device)
        rows = evaluate_policy(policy, race, cfg.validation_count)
        regrets = validation_values(rows, cfg.task)
        current = float(regrets.mean())
        record = {"steps": steps, "updates": updates, "episodes": episodes,
            "validation_mean_score": current,
            "validation_p90_score": float(np.quantile(regrets, 0.9)),
            "validation_score_definition": validation_definition(cfg.task),
            **({"validation_mean_regret_s": current, "validation_p90_regret_s": float(np.quantile(regrets, .9))} if cfg.task != "traffic" else
                {"validation_mean_race_time_s": float(np.mean([r["race_time"] for r in rows])),
                 "validation_mean_position": float(np.mean([r["finish_position"] for r in rows])),
                 "validation_mean_position_penalty_s": float(np.mean([r["position_penalty_seconds"] for r in rows]))}),
            "validation_invalid_rate": float(np.mean([not r["valid_finish"] for r in rows])),
            "last_loss": loss,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started}
        improved = current < best_regret
        if improved:
            best_regret = current
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metadata = {"steps": steps, "updates": updates,
                "validation_mean_score": current,
                **({"validation_mean_regret_s": current} if cfg.task != "traffic" else {})}
        history.append(record)
        last_validation = steps
        (out / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_checkpoint(out / "latest.pt")
        if improved:
            # Deployment checkpoint omits the replay to keep it small and portable.
            _atomic_torch_save({"model": model.state_dict(), "train_config": asdict(cfg),
                "observation_size": observation_size, "action_count": action_count,
                "policy_interface_version": interface_version,
                "race_config": asdict(race), "steps": steps,
                "updates": updates, "initial_checkpoint": cfg.initial_checkpoint,
                "training_method": "Double DQN with validation selection including initial candidate" if cfg.initial_checkpoint else "Double DQN reinforcement learning",
                "validation_mean_score": current,
                **({"validation_mean_regret_s": current} if cfg.task != "traffic" else {}),
                "selection": metadata["selection"]}, out / "best.pt")
        print(json.dumps(record), flush=True)
        model.train()

    if not history:
        validate(None)
    last_loss = None
    stop_reason = "step_target"
    while steps < cfg.total_steps:
        if cfg.max_seconds is not None and time.perf_counter() - started >= cfg.max_seconds:
            stop_reason = "wall_time_budget"
            break
        if cfg.early_stop_patience > 0 and steps >= cfg.min_training_steps and history:
            best_index = int(np.argmin([r.get("validation_mean_score", r.get("validation_mean_regret_s")) for r in history]))
            if len(history) - best_index - 1 >= cfg.early_stop_patience:
                stop_reason = "validation_plateau"
                break
        observations = [e.observation() for e in envs]
        with torch.no_grad():
            inputs = torch.as_tensor(np.stack([o.features for o in observations]), device=device)
            masks = np.stack([o.action_mask for o in observations])
            q = model(inputs).masked_fill(~torch.as_tensor(masks, device=device), -torch.inf)
            actions = q.argmax(1).cpu().numpy()
        epsilon = cfg.epsilon_end + (cfg.epsilon_start - cfg.epsilon_end) * \
            max(0., 1. - steps / max(1, cfg.epsilon_decay_steps))
        explore = np_rng.random(cfg.n_envs) < epsilon
        for i in np.flatnonzero(explore):
            actions[i] = np_rng.choice(np.flatnonzero(masks[i]))
        for i, (env, o, action) in enumerate(zip(envs, observations, actions)):
            potential_before = env.potential() if cfg.potential_shaping else 0.0
            next_o, reward, done, _ = env.step(int(action))
            if cfg.potential_shaping:
                reward += env.potential() - potential_before
            queues[i].append((o.features.copy(), int(action), reward * cfg.reward_scale,
                next_o.features.copy(), done, next_o.action_mask.copy()))
            if len(queues[i]) >= cfg.n_step or done:
                while queues[i] and (len(queues[i]) >= cfg.n_step or done):
                    length = min(cfg.n_step, len(queues[i]))
                    selected = list(queues[i])[:length]
                    first, final = selected[0], selected[-1]
                    replay.add(first[0], first[1], sum(t[2] for t in selected),
                        final[3], 0. if final[4] else 1., final[5])
                    queues[i].popleft()
            if done:
                episodes += 1
                envs[i] = _make_env(int(np_rng.integers(TRAIN_SEED_MIN, TRAIN_SEED_MAX)),
                    race, cfg.task, randomize_config=cfg.randomize_config,
                    randomization_mode=cfg.randomization_mode)
        steps += cfg.n_envs
        while steps >= next_update and replay.size >= cfg.batch_size:
            x, a, r, nx, discount, mask = replay.sample(cfg.batch_size, np_rng, device)
            with torch.no_grad():
                # Terminal rows have no legal action; their selected index is
                # arbitrary and the continuation is masked by discount0.
                next_action = model(nx).masked_fill(~mask, -torch.inf).argmax(1)
                next_value = target(nx).gather(1, next_action[:, None]).squeeze(1)
                expected = r + discount * next_value
            predicted = model(x).gather(1, a[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(predicted, expected)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            updates += 1
            next_update += cfg.update_every
            last_loss = float(loss.detach().cpu())
        if steps - last_target >= cfg.target_every:
            target.load_state_dict(model.state_dict())
            last_target = steps
        if steps - last_validation >= cfg.validation_every:
            validate(last_loss)
    if steps != last_validation:
        validate(last_loss)
    summary = {**metadata, "steps": steps, "episodes": episodes,
        "updates": updates, "best_validation_score": best_regret,
        "validation_score_definition": validation_definition(cfg.task),
        **({"best_validation_regret_s": best_regret} if cfg.task != "traffic" else {}),
        "elapsed_seconds": elapsed_before + time.perf_counter() - started,
        "stop_reason": stop_reason,
        "best_checkpoint": str((out / "best.pt").resolve()),
        "resume_checkpoint": str((out / "latest.pt").resolve())}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/strategy/dqn-seed42")
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume")
    parser.add_argument("--race-config", help="JSON dictionary of RaceConfig prior overrides")
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--epsilon-decay", type=int, default=300_000)
    parser.add_argument("--validation-every", type=int, default=25_000)
    parser.add_argument("--validation-count", type=int, default=96)
    parser.add_argument("--max-seconds", type=float, help="Checkpoint and exit after this invocation's wall-time budget")
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--min-training-steps", type=int, default=300_000)
    parser.add_argument("--no-potential-shaping", action="store_true")
    parser.add_argument("--task", choices=["single_stop", "multi_stop", "traffic"], default="single_stop")
    parser.add_argument("--randomization-mode", choices=["absolute_priors_v1", "relative_priors_v2"], default="relative_priors_v2")
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--update-every", type=int, default=32)
    parser.add_argument("--target-every", type=int, default=4096)
    parser.add_argument("--no-domain-randomization", action="store_true")
    parser.add_argument("--initial-checkpoint", help="Warm-start from a compatible policy; initial validation candidate is retained")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=.03)
    args = parser.parse_args()
    parameters = json.loads(Path(args.race_config).read_text()) if args.race_config else None
    race = traffic_config_from_mapping(parameters) if args.task == "traffic" else multi_config_from_mapping(parameters) if args.task == "multi_stop" else config_from_mapping(parameters)
    cfg = TrainConfig(total_steps=args.steps, seed=args.seed, device=args.device,
        n_envs=args.envs, hidden=args.hidden, batch_size=args.batch_size,
        learning_rate=args.learning_rate, epsilon_decay_steps=args.epsilon_decay,
        validation_every=args.validation_every, validation_count=args.validation_count,
        max_seconds=args.max_seconds, early_stop_patience=args.early_stop_patience,
        min_training_steps=args.min_training_steps,
        potential_shaping=not args.no_potential_shaping, task=args.task,
        randomization_mode=args.randomization_mode, n_step=args.n_step,
        update_every=args.update_every, target_every=args.target_every,
        randomize_config=not args.no_domain_randomization,
        initial_checkpoint=args.initial_checkpoint,
        epsilon_start=args.epsilon_start, epsilon_end=args.epsilon_end)
    print(json.dumps(train(args.output, cfg, race, args.resume), indent=2), flush=True)


if __name__ == "__main__":
    main()
