"""Original masked PPO actor-critic for controlled strategy tasks.

Finite-horizon gamma1 preserves the simulator objective. Done masks prevent
bootstrapping/GAE across auto-reset boundaries. A transient budget interruption
saves an unfinished rollout exactly; it is continued before the next update.
Optimizer minibatch blocks finish before checking the invocation budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .multistop import (MULTI_ACTION_COUNT, MULTI_OBSERVATION_SIZE,
    MULTI_INTERFACE_VERSION, MultiStopConfig, multi_config_from_mapping)
from .rl import (DQNPolicy, QNetwork, TRAIN_SEED_MAX, VALIDATION_SEED_MIN,
    _atomic_torch_save, _device, _make_env, evaluate_policy,
    validation_definition, validation_values)
from .traffic import (TRAFFIC_ACTION_COUNT, TRAFFIC_OBSERVATION_SIZE,
    TRAFFIC_INTERFACE_VERSION, TrafficConfig, traffic_config_from_mapping)

PPO_IMPLEMENTATION_VERSION = "ppo_v2_strict_mask_source_closure"


@dataclass
class PPOConfig:
    task: str = "multi_stop"
    total_steps: int = 300_000
    seed: int = 17
    n_envs: int = 32
    rollout_steps: int = 128
    hidden: int = 128
    epochs: int = 4
    minibatch_size: int = 512
    learning_rate: float = .0003
    gamma: float = 1.0
    gae_lambda: float = .95
    policy_clip: float = .2
    value_clip: float = .5
    entropy_coef: float = .01
    value_coef: float = .5
    max_grad_norm: float = .5
    target_kl: float | None = .03
    reward_scale: float = .1
    actor_logit_scale: float = 1.0
    potential_shaping: bool = True
    randomize_config: bool = True
    randomization_mode: str = "relative_priors_v2"
    validation_every: int = 25_000
    validation_count: int = 96
    early_stop_patience: int = 8
    min_training_steps: int = 100_000
    device: str = "auto"
    cpu_threads: int = 2
    max_seconds: float | None = None
    max_steps_this_call: int | None = None
    initial_checkpoint: str | None = None

    def __post_init__(self):
        if self.task not in {"multi_stop", "traffic"}:
            raise ValueError("PPO task must be multi_stop or traffic")
        if self.gamma != 1.0:
            raise ValueError("This finite-horizon strategy objective requires gamma1")
        if not 0 <= self.gae_lambda <= 1:
            raise ValueError("GAE lambda must lie in0..1")
        if min(self.n_envs, self.rollout_steps, self.hidden, self.epochs,
               self.minibatch_size, self.validation_every, self.validation_count,
               self.cpu_threads) < 1:
            raise ValueError("PPO rollout/network/update sizes must be positive")
        if min(self.learning_rate, self.policy_clip, self.value_clip,
               self.reward_scale, self.actor_logit_scale, self.max_grad_norm) <= 0:
            raise ValueError("PPO scales/clips/rate must be positive")
        if self.entropy_coef < 0 or self.value_coef < 0 or self.total_steps < 0:
            raise ValueError("PPO coefficients/step target must be nonnegative")
        if self.max_seconds is not None and self.max_seconds < 0:
            raise ValueError("Wall-time budget cannot be negative")
        if self.max_steps_this_call is not None and self.max_steps_this_call < 0:
            raise ValueError("Invocation step budget cannot be negative")


class ValueNetwork(nn.Module):
    def __init__(self, observation_size: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(observation_size, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def masked_distribution(logits: torch.Tensor, masks: torch.Tensor):
    """Exactlyzero invalid mass even when every legal logit is very negative.

    Invalid returned log values are finite zero sentinels for bookkeeping,
    never selected actions. Underflowed legal log values are clipped to the
    dtype floor, keeping entropy/gradients finite without changing probabilities.
    """
    masks = masks.bool()
    if logits.shape != masks.shape or not bool(masks.any(dim=-1).all()):
        raise ValueError("Every policy row requires at least one legal action")
    if not bool(torch.isfinite(logits[masks]).all()):
        raise ValueError("Legal policy logits must be finite")
    masked = logits.masked_fill(~masks, -torch.inf)
    raw_log_probabilities = nn.functional.log_softmax(masked, dim=-1)
    probabilities = raw_log_probabilities.exp()
    safe_logs = raw_log_probabilities.clamp_min(torch.finfo(logits.dtype).min).masked_fill(~masks, 0.)
    entropy = -(probabilities * safe_logs).sum(-1)
    return probabilities, safe_logs, entropy


def compute_gae(rewards, values, dones, last_values,
                gamma: float = 1., gae_lambda: float = .95):
    """GAE over[T,N] transitions; done_t masks BOTH bootstrap and recursion.

    values[t+1] can belong to a reset episode. It never leaks across a done
    transition because both terms are masked. last_values is the critic at the
    actual rollout-end state (reset states are likewise masked if terminal).
    """
    rewards, values = np.asarray(rewards, dtype=np.float64), np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    last_values = np.asarray(last_values, dtype=np.float64)
    if rewards.ndim != 2 or values.shape != rewards.shape or dones.shape != rewards.shape or last_values.shape != rewards.shape[1:]:
        raise ValueError("GAE expects matching[T,N] arrays and[N] bootstrap values")
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=np.float64)
    for t in range(len(rewards) - 1, -1, -1):
        nonterminal = (~dones[t]).astype(float)
        next_value = last_values if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * nonterminal * next_value - values[t]
        carry = delta + gamma * gae_lambda * nonterminal * carry
        advantages[t] = carry
    return advantages, advantages + values


class RolloutBuffer:
    def __init__(self, horizon, n_envs, observation_size, action_count):
        self.position = 0
        self.observations = np.zeros((horizon, n_envs, observation_size), np.float32)
        self.masks = np.zeros((horizon, n_envs, action_count), bool)
        self.actions = np.zeros((horizon, n_envs), np.int64)
        self.log_probs = np.zeros((horizon, n_envs), np.float32)
        self.values = np.zeros((horizon, n_envs), np.float32)
        self.rewards = np.zeros((horizon, n_envs), np.float32)
        self.dones = np.zeros((horizon, n_envs), bool)


def source_identity(task: str):
    package = Path(__file__).resolve().parent
    # rl's routing/loader reads traffic constants even for multi-stop. Include
    # the transitive policy/physics and process-identity logging closure too.
    names = ["ppo.py", "rl.py", "sim.py", "multistop.py", "traffic.py",
        "policies.py", "campaign.py"]
    return {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in names}


def runtime_identity():
    return {"python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__}


def train_ppo(output_dir, config: PPOConfig | None = None,
              race_config=None, resume=None):
    started = time.perf_counter()
    cfg = config or PPOConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    race = race_config or (TrafficConfig() if cfg.task == "traffic" else MultiStopConfig())
    if cfg.task == "traffic" and not isinstance(race, TrafficConfig):
        race = traffic_config_from_mapping(asdict(race))
    if cfg.task == "multi_stop" and not isinstance(race, MultiStopConfig):
        race = multi_config_from_mapping(asdict(race))
    size = TRAFFIC_OBSERVATION_SIZE if cfg.task == "traffic" else MULTI_OBSERVATION_SIZE
    action_count = TRAFFIC_ACTION_COUNT if cfg.task == "traffic" else MULTI_ACTION_COUNT
    interface = TRAFFIC_INTERFACE_VERSION if cfg.task == "traffic" else MULTI_INTERFACE_VERSION
    source = source_identity(cfg.task)
    runtime = runtime_identity()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg.cpu_threads)
    device = _device(cfg.device)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    action_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 1009)
    actor = QNetwork(cfg.hidden, size, action_count).to(device)
    initial_hash = None
    if cfg.initial_checkpoint and not resume:
        initial_path = Path(cfg.initial_checkpoint)
        initial_hash = hashlib.sha256(initial_path.read_bytes()).hexdigest()
        # Preserve CPU initialization RNG so a warm-start comparison does not
        # inadvertently change the paired critic initialization.
        with torch.random.fork_rng(devices=[]):
            initial = DQNPolicy.load(initial_path, "cpu")
        if (initial.model.observation_size, initial.model.action_count) != (size, action_count):
            raise ValueError("PPO initial actor task/interface mismatch")
        actor.load_state_dict(initial.model.state_dict())
    critic = ValueNetwork(size, cfg.hidden).to(device)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=1e-5)
    envs = [_make_env(int(rng.integers(TRAIN_SEED_MAX)), race, cfg.task,
        randomize_config=cfg.randomize_config, randomization_mode=cfg.randomization_mode)
        for _ in range(cfg.n_envs)]
    buffer = RolloutBuffer(cfg.rollout_steps, cfg.n_envs, size, action_count)
    steps = episodes = iterations = updates = last_validation = actor_updated_at = 0
    best = float("inf")
    history = []
    update_history = []
    best_actor, best_metadata = None, None
    previous_elapsed = 0.
    resume_changes = {"device_changed": False, "cpu_threads_changed": False,
        "bit_exact_resume_expected": True}
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        portable = {"total_steps", "device", "cpu_threads", "max_seconds",
            "max_steps_this_call", "early_stop_patience", "min_training_steps"}
        changed = [key for key, value in asdict(cfg).items()
            if key not in portable and saved["ppo_config"].get(key) != value]
        if changed:
            raise ValueError(f"PPO resume training semantics changed: {changed}")
        if saved["race_config"] != asdict(race) or saved["policy_interface_version"] != interface:
            raise ValueError("PPO resume scenario/interface changed")
        if saved["source_identity"] != source:
            raise ValueError("PPO resume source identity changed; use the immutable run snapshot")
        if saved["runtime_identity"] != runtime:
            raise ValueError("PPO resume software versions changed")
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        rng.bit_generator.state = saved["numpy_rng"]
        action_rng.set_state(saved["action_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        envs = saved["envs"]
        for key, value in saved["rollout"].items():
            setattr(buffer, key, value)
        steps, episodes, iterations, updates = (saved[k] for k in ("steps", "episodes", "iterations", "updates"))
        actor_updated_at, last_validation = saved["actor_updated_at"], saved["last_validation"]
        best, history = saved["best_validation_score"], saved["history"]
        best_actor, best_metadata = saved["best_actor"], saved["best_metadata"]
        update_history = saved["update_history"]
        initial_hash = saved.get("initial_checkpoint_sha256")
        if cfg.initial_checkpoint and Path(cfg.initial_checkpoint).exists() and \
                hashlib.sha256(Path(cfg.initial_checkpoint).read_bytes()).hexdigest() != initial_hash:
            raise ValueError("PPO initial actor checkpoint fingerprint changed")
        previous_elapsed = saved["elapsed_seconds"]
        resume_changes = {"device_changed": saved["device"] != str(device),
            "cpu_threads_changed": saved["ppo_config"]["cpu_threads"] != cfg.cpu_threads}
        resume_changes["bit_exact_resume_expected"] = not any(resume_changes.values())
    invocation_start_steps = steps
    portable = {"total_steps", "device", "cpu_threads", "max_seconds",
        "max_steps_this_call", "early_stop_patience", "min_training_steps"}
    configuration_sha256 = hashlib.sha256(json.dumps({
        "learning_config": {k: v for k, v in asdict(cfg).items() if k not in portable},
        "race_config": asdict(race), "policy_interface": interface,
        "initial_checkpoint_sha256": initial_hash}, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    if resume and saved.get("configuration_sha256") != configuration_sha256:
        raise ValueError("PPO resume configuration identity changed")
    metadata = {"training_method": "PPO actor-critic",
        "implementation_version": PPO_IMPLEMENTATION_VERSION, "ppo_config": asdict(cfg),
        "race_config": asdict(race), "policy_interface_version": interface,
        "observation_size": size, "action_count": action_count,
        "source_identity": source, "runtime_identity": runtime,
        "configuration_sha256": configuration_sha256,
        "device": str(device), "resume_changes": resume_changes,
        "initial_checkpoint_sha256": initial_hash,
        "seed_partitions": {"train": [0, TRAIN_SEED_MAX - 1],
            "validation_start": VALIDATION_SEED_MIN, "final_seeds_used": False},
        "objective": validation_definition(cfg.task),
        "scope": "assumption-driven controlled simulator; no real-F1 performance claim",
        "step_target_semantics": "lower bound; finish the full PPO rollout/update unless an invocation budget checkpoints its exact partial prefix",
        "sampling": "masked categorical; CPU action-generator state is portable; device/thread changes are explicitly non-bit-exact",
        "selection": "greedy validation-only actor selection including the initial warm candidate"}
    from .campaign import process_identity
    process_metadata = {"pid": os.getpid(), "python_executable": sys.executable,
        "process_creation_identity": process_identity(os.getpid()),
        "invocation_id": uuid.uuid4().hex,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "running", "terminal_report": "training_summary.json"}
    (out / "run_state.json").write_text(json.dumps(process_metadata, indent=2), encoding="utf-8")
    (out / "training_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "source_identity.json").write_text(json.dumps({"source": source,
        "runtime": runtime, "policy_interface": interface,
        "configuration_sha256": configuration_sha256}, indent=2), encoding="utf-8")

    def save_best():
        if best_actor is not None:
            _atomic_torch_save({"model": best_actor,
                "train_config": {"hidden": cfg.hidden, "task": cfg.task},
                "ppo_config": asdict(cfg), "race_config": asdict(race),
                "training_method": "PPO actor-critic", "policy_interface_version": interface,
                "implementation_version": PPO_IMPLEMENTATION_VERSION,
                "observation_size": size, "action_count": action_count,
                "source_identity": source, "runtime_identity": runtime,
                "configuration_sha256": configuration_sha256,
                "initial_checkpoint_sha256": initial_hash,
                **(best_metadata or {})}, out / "best.pt")

    def checkpoint():
        _atomic_torch_save({"actor": actor.state_dict(), "critic": critic.state_dict(),
            "implementation_version": PPO_IMPLEMENTATION_VERSION,
            "optimizer": optimizer.state_dict(), "ppo_config": asdict(cfg),
            "race_config": asdict(race), "policy_interface_version": interface,
            "source_identity": source, "runtime_identity": runtime,
            "configuration_sha256": configuration_sha256,
            "steps": steps, "episodes": episodes, "iterations": iterations,
            "updates": updates, "actor_updated_at": actor_updated_at,
            "last_validation": last_validation, "best_validation_score": best,
            "best_actor": best_actor, "best_metadata": best_metadata,
            "history": history, "update_history": update_history,
            # Plain buffer state avoids pickling a __main__.RolloutBuffer
            # when launched through python-m, so API/CLI resumes interoperate.
            "envs": envs, "rollout": dict(vars(buffer)),
            "numpy_rng": rng.bit_generator.state, "action_rng": action_rng.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "device": str(device), "initial_checkpoint_sha256": initial_hash,
            "elapsed_seconds": previous_elapsed + time.perf_counter() - started}, out / "latest.pt")

    def validate():
        nonlocal best, best_actor, best_metadata, last_validation
        rows = evaluate_policy(DQNPolicy(actor, device), race, cfg.validation_count)
        scores = validation_values(rows, cfg.task)
        current = float(scores.mean())
        record = {"steps": steps, "actor_updated_at_step": actor_updated_at,
            "iterations": iterations, "updates": updates,
            "validation_mean_score": current,
            "validation_p95_score": float(np.quantile(scores, .95)),
            "validation_score_definition": validation_definition(cfg.task),
            "invalid_finish_rate": float(np.mean([not r["valid_finish"] for r in rows])),
            "elapsed_seconds": previous_elapsed + time.perf_counter() - started}
        if cfg.task != "traffic":
            record["validation_mean_regret_s"] = current
        else:
            record.update(validation_mean_race_time_s=float(np.mean([r["race_time"] for r in rows])),
                validation_mean_finish_position=float(np.mean([r["finish_position"] for r in rows])),
                validation_mean_position_penalty_s=float(np.mean([r["position_penalty_seconds"] for r in rows])))
        if current < best:
            best = current
            best_actor = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
            best_metadata = {"steps": steps, "actor_updated_at_step": actor_updated_at,
                "updates": updates, "validation_mean_score": current,
                "initial_checkpoint": cfg.initial_checkpoint}
            if cfg.task != "traffic":
                best_metadata["validation_mean_regret_s"] = current
            save_best()
        last_validation = steps
        history.append(record)
        (out / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        actor.train()
        print(json.dumps({"phase": "validation", **record}), flush=True)

    if not history:
        validate()
    else:
        save_best()
    checkpoint()

    def budget_reason():
        if cfg.max_seconds is not None and time.perf_counter() - started >= cfg.max_seconds:
            return "wall_time_budget"
        if cfg.max_steps_this_call is not None and steps - invocation_start_steps >= cfg.max_steps_this_call:
            return "invocation_step_budget"
        return None

    stop_reason = "step_target"
    interrupted = False
    while steps < cfg.total_steps or buffer.position:
        if budget_reason():
            stop_reason, interrupted = budget_reason(), True
            break
        if cfg.early_stop_patience > 0 and steps >= cfg.min_training_steps and history:
            best_index = int(np.argmin([r["validation_mean_score"] for r in history]))
            if len(history) - best_index - 1 >= cfg.early_stop_patience:
                stop_reason = "validation_plateau"
                break
        while buffer.position < cfg.rollout_steps:
            reason = budget_reason()
            if reason:
                stop_reason, interrupted = reason, True
                break
            observations = [e.observation() for e in envs]
            x = np.stack([o.features for o in observations])
            masks = np.stack([o.action_mask for o in observations])
            with torch.no_grad():
                tx = torch.as_tensor(x, device=device)
                probabilities, logp, _ = masked_distribution(actor(tx) * cfg.actor_logit_scale,
                    torch.as_tensor(masks, device=device))
                # CPU generator avoids incompatible CPU/CUDA RNG state formats.
                actions = torch.multinomial(probabilities.cpu(), 1, generator=action_rng).squeeze(1).numpy()
                log_probs = logp.gather(1, torch.as_tensor(actions[:, None], device=device)).squeeze(1).cpu().numpy()
                values = critic(tx).cpu().numpy()
            i = buffer.position
            buffer.observations[i], buffer.masks[i] = x, masks
            buffer.actions[i], buffer.log_probs[i], buffer.values[i] = actions, log_probs, values
            for j, (env, action) in enumerate(zip(envs, actions)):
                potential = env.potential() if cfg.potential_shaping else 0.
                _, reward, done, _ = env.step(int(action))
                if cfg.potential_shaping:
                    reward += env.potential() - potential
                buffer.rewards[i, j] = reward * cfg.reward_scale
                buffer.dones[i, j] = done
                if done:
                    episodes += 1
                    envs[j] = _make_env(int(rng.integers(TRAIN_SEED_MAX)), race,
                        cfg.task, randomize_config=cfg.randomize_config,
                        randomization_mode=cfg.randomization_mode)
            buffer.position += 1
            steps += cfg.n_envs
        if interrupted:
            break
        # The entire optimizer block is an atomic native-budget boundary. It
        # is short and deterministic; unfinished rollout prefixes never update.
        with torch.no_grad():
            last_x = torch.as_tensor(np.stack([e.observation().features for e in envs]), device=device)
            last_values = critic(last_x).cpu().numpy()
        advantage, returns = compute_gae(buffer.rewards, buffer.values,
            buffer.dones, last_values, cfg.gamma, cfg.gae_lambda)
        flat_x = torch.as_tensor(buffer.observations.reshape(-1, size), device=device)
        flat_masks = torch.as_tensor(buffer.masks.reshape(-1, action_count), device=device)
        flat_actions = torch.as_tensor(buffer.actions.reshape(-1), device=device)
        old_logp = torch.as_tensor(buffer.log_probs.reshape(-1), device=device)
        old_values = torch.as_tensor(buffer.values.reshape(-1), device=device)
        target_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
        adv = torch.as_tensor(advantage.reshape(-1), dtype=torch.float32, device=device)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        metrics = []
        kl_stopped = False
        for epoch in range(cfg.epochs):
            order = rng.permutation(len(flat_x))
            for begin in range(0, len(order), cfg.minibatch_size):
                index = torch.as_tensor(order[begin:begin + cfg.minibatch_size], device=device)
                _, logp, entropy = masked_distribution(actor(flat_x[index]) * cfg.actor_logit_scale,
                    flat_masks[index])
                selected = logp.gather(1, flat_actions[index, None]).squeeze(1)
                log_ratio = selected - old_logp[index]
                ratio = log_ratio.exp()
                approximate_kl = ((ratio - 1) - log_ratio).mean()
                if cfg.target_kl is not None and float(approximate_kl.detach().cpu()) > 1.5 * cfg.target_kl:
                    kl_stopped = True
                    break
                surrogate = torch.minimum(ratio * adv[index],
                    ratio.clamp(1 - cfg.policy_clip, 1 + cfg.policy_clip) * adv[index])
                policy_loss = -surrogate.mean()
                predicted = critic(flat_x[index])
                clipped_value = old_values[index] + (predicted - old_values[index]).clamp(-cfg.value_clip, cfg.value_clip)
                value_loss = .5 * torch.maximum((predicted - target_returns[index])**2,
                    (clipped_value - target_returns[index])**2).mean()
                entropy_mean = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("PPO loss became nonfinite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
                optimizer.step()
                updates += 1
                metrics.append([float(v.detach().cpu()) for v in
                    (policy_loss, value_loss, entropy_mean, approximate_kl,
                     ((ratio - 1).abs() > cfg.policy_clip).float().mean(), norm)])
            if kl_stopped:
                break
        iterations += 1
        actor_updated_at = steps
        buffer.position = 0
        means = np.mean(metrics, axis=0) if metrics else np.zeros(6)
        update_history.append({"iteration": iterations, "steps": steps, "updates": updates,
            "policy_loss": float(means[0]), "value_loss": float(means[1]),
            "entropy": float(means[2]), "approximate_kl": float(means[3]),
            "clip_fraction": float(means[4]), "gradient_norm": float(means[5]),
            "kl_early_stop": kl_stopped, "episodes": episodes})
        if steps - last_validation >= cfg.validation_every:
            validate()
        checkpoint()
        (out / "optimizer_history.json").write_text(json.dumps(update_history, indent=2), encoding="utf-8")
    if not interrupted and steps != last_validation:
        validate()
    checkpoint()
    save_best()
    terminal_state = {**process_metadata, "phase": "terminal",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "stop_reason": stop_reason, "steps": steps}
    summary = {**metadata, "steps": steps, "episodes": episodes,
        "iterations": iterations, "updates": updates,
        "actor_updated_at_step": actor_updated_at,
        "pending_rollout_steps": buffer.position,
        "best_validation_score": best,
        **({"best_validation_regret_s": best} if cfg.task != "traffic" else {}),
        "validation_score_definition": validation_definition(cfg.task),
        "stop_reason": stop_reason,
        "elapsed_seconds": previous_elapsed + time.perf_counter() - started,
        "last_validation_step": last_validation,
        "best_checkpoint": str((out / "best.pt").resolve()),
        "resume_checkpoint": str((out / "latest.pt").resolve()),
        "process_metadata": terminal_state,
        "artifact_sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ("best.pt", "latest.pt")}}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "run_state.json").write_text(json.dumps(terminal_state, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["multi_stop", "traffic"], default="multi_stop")
    parser.add_argument("--output", default="artifacts/strategy/ppo-multi-seed17")
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--entropy-coef", type=float, default=.01)
    parser.add_argument("--actor-logit-scale", type=float, default=1.)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--validation-count", type=int, default=96)
    parser.add_argument("--validation-every", type=int, default=25000)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--min-training-steps", type=int, default=100000)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-steps-this-call", type=int)
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--race-config")
    parser.add_argument("--resume")
    parser.add_argument("--no-domain-randomization", action="store_true")
    parser.add_argument("--no-potential-shaping", action="store_true")
    args = parser.parse_args()
    params = json.loads(Path(args.race_config).read_text()) if args.race_config else None
    race = traffic_config_from_mapping(params) if args.task == "traffic" else multi_config_from_mapping(params)
    cfg = PPOConfig(task=args.task, total_steps=args.steps, seed=args.seed,
        n_envs=args.envs, rollout_steps=args.rollout_steps, hidden=args.hidden,
        epochs=args.epochs, minibatch_size=args.minibatch_size,
        learning_rate=args.learning_rate, entropy_coef=args.entropy_coef,
        actor_logit_scale=args.actor_logit_scale, device=args.device,
        cpu_threads=args.cpu_threads, validation_count=args.validation_count,
        validation_every=args.validation_every, early_stop_patience=args.early_stop_patience,
        min_training_steps=args.min_training_steps, max_seconds=args.max_seconds,
        max_steps_this_call=args.max_steps_this_call, initial_checkpoint=args.initial_checkpoint,
        randomize_config=not args.no_domain_randomization,
        potential_shaping=not args.no_potential_shaping)
    print(json.dumps(train_ppo(args.output, cfg, race, args.resume), indent=2), flush=True)


if __name__ == "__main__":
    main()
