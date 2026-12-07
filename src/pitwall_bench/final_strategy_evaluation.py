"""Frozen controlled-simulator final study, with no implicit reserved-seed access.

Preparation reads metadata/source bytes only. ``execute_final`` additionally
requires an explicit authorization flag and an independently retained plan hash.
This is a simulator diagnostic, not evidence of real-race counterfactual benefit.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import difflib
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import multistop, rl, sb3_reference
from .strategy_benchmark import MULTI_REGIMES, paired_mean_interval

CONTROLLED_CONFIG_SHA = (
    "be7dc746d0fe5fdb013390ba009a80feeec052f401fab402627005fffe6d61e3"
)
CONFIG_PATH = "artifacts/strategy/ppo-controlled-v2/controlled_multistop_v1.json"
PROVENANCE_PATH = "artifacts/strategy/ppo-controlled-v2/selected_actor_provenance.json"
FINAL_COUNT = 256
FAILED_DIRECTORY = "artifacts/strategy/final-controlled-v2"
FAILED_PROTOCOL_SHA = "2751a486defbab4d0fd8ec252a933cfde00f2560602aa6c7eaac69b2f292d147"
ZERO_AUDIT_PATH = "artifacts/reports/final_strategy_v2_failure_independent_audit.json"
ZERO_AUDIT_SHA = "ba3205a684e8768db397b57471fbf5b64201e19e0bc0dd3cb5bb5012f059fa24"
REMAINING_FINAL_SECONDS = 1793.70
GLOBAL_DEADLINE_UTC = "2026-11-15T04:51:02.639588+00:00"
PREFLIGHT_SEED_START = 2_000_090
PREFLIGHT_COUNT = 4
SOURCE_NAMES = (
    "__init__.py",
    "sim.py",
    "multistop.py",
    "policies.py",
    "rl.py",
    "traffic.py",
    "ppo.py",
    "newgym_env.py",
    "sb3_reference.py",
    "strategy_benchmark.py",
    "final_strategy_evaluation.py",
)
REGIME_DEFINITIONS = {
    "nominal": "Unchanged controlled priors and latent sampling",
    "wear_shift": "True medium wear x1.45, hard wear x1.25, cliff age minus4 floored8",
    "late_cliff": "True medium wear x0.75 and cliff age plus5",
    "delayed_feed": "Known observation_delay=max(4,prior); other physics unchanged",
    "noisy_feed": "Measurement noise standard deviation x3",
    "cheap_pit": "Known pit_loss prior x0.55 followed by nominal latent sampling",
    "expensive_pit": "Known pit_loss prior x1.5 followed by nominal latent sampling",
}
RULES = {
    "dqn": "Frozen legacy finite -1e9 masked greedy Q rule; no legal repair",
    "student": "Frozen legacy finite -1e9 masked greedy score rule; no legal repair",
    "custom_ppo": "Canonical current strict -infinity masked greedy actor logits",
    "sb3_ppo": "Raw upstream deterministic MaskablePPO predict, finite -1e8 mask floor; no legal repair",
}
SCORE_SCOPE = (
    "Lower penalized simulator objective is better. Reference differences use the "
    "clairvoyant valid-race reference; invalid finite episodes retain their raw "
    "penalized objective and can have negative differences. They are not faster valid races."
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def _path(root, relative):
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Protocol paths must be root-relative")
    result = (root / relative).resolve()
    if not result.is_relative_to(root) or result == root:
        raise ValueError("Protocol path leaves its root")
    return result


def _bind(root, bindings, path):
    path = Path(path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Only existing root-contained files may be bound")
    relative = path.relative_to(root).as_posix()
    bindings[relative] = _sha(path)
    return relative


def _runtime():
    # Includes every framework Python source file and compiled-library versions.
    return sb3_reference.runtime_identity()


def default_actor_specs():
    actors = []
    campaign = "artifacts/campaign/main/runs"
    names = (
        "multi-controlled-screen-h128-lr1e-05-s17",
        "multi-controlled-selected-replicate-s42",
        "multi-controlled-selected-replicate-s73",
    )
    for seed, name in zip((17, 42, 73), names, strict=True):
        actors.append(
            dict(
                name=f"dqn_s{seed}",
                family="dqn",
                seed=seed,
                checkpoint=f"{campaign}/{name}/best.pt",
                summary=f"{campaign}/{name}/training_summary.json",
                run_spec=f"{campaign}/{name}/run_spec.json",
            )
        )
    for seed in (17, 42):
        name = f"multi-controlled-distill-s{seed}"
        actors.append(
            dict(
                name=f"student_s{seed}",
                family="student",
                seed=seed,
                checkpoint=f"{campaign}/{name}/best.pt",
                summary=f"{campaign}/{name}/training_summary.json",
                run_spec=f"{campaign}/{name}/run_spec.json",
            )
        )
    for seed in (17, 42, 73):
        folder = f"artifacts/strategy/ppo-controlled-v2-s{seed}"
        actors.append(
            dict(
                name=f"custom_ppo_s{seed}",
                family="custom_ppo",
                seed=seed,
                checkpoint=f"{folder}/best.pt",
                summary=f"{folder}/training_summary.json",
            )
        )
    for seed in (17, 42, 73):
        folder = f"artifacts/sb3_reference/controlled-multistop-v1/runs/seed{seed}"
        actors.append(
            dict(
                name=f"sb3_ppo_s{seed}",
                family="sb3_ppo",
                seed=seed,
                checkpoint=f"{folder}/best.zip",
                summary=f"{folder}/training_summary.json",
            )
        )
    return actors


def cache_only_physics_proof(old_directory: Path, current_directory: Path):
    """Reject every physics difference except the declared cache retention size."""
    if _sha(old_directory / "sim.py") != _sha(current_directory / "sim.py"):
        raise ValueError("Legacy simulator physics differs")
    old = (old_directory / "multistop.py").read_text(encoding="utf-8")
    new = (current_directory / "multistop.py").read_text(encoding="utf-8")
    if old == new:
        method = "byte_identical"
    elif (
        old.replace("@lru_cache(maxsize=4096)", "@lru_cache(maxsize=1024)") == new
        and old.count("@lru_cache(maxsize=4096)") == 1
    ):
        method = "only_exact_candidate_cache_4096_to_1024"
    else:
        raise ValueError(
            "Legacy multi-stop differs beyond the declared LRU cache change"
        )
    old_rl = ast.parse((old_directory / "rl.py").read_text(encoding="utf-8"))
    current_rl = ast.parse((current_directory / "rl.py").read_text(encoding="utf-8"))
    architecture = lambda tree: ast.dump(
        next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "QNetwork"
        ),
        include_attributes=False,
    )
    if architecture(old_rl) != architecture(current_rl):
        raise ValueError("Legacy QNetwork architecture differs")
    old_policy = next(
        node
        for node in old_rl.body
        if isinstance(node, ast.ClassDef) and node.name == "DQNPolicy"
    )
    old_act = next(
        node
        for node in old_policy.body
        if isinstance(node, ast.FunctionDef) and node.name == "act_many"
    )
    expected_act = ast.parse("""def act_many(self, observations: list[Observation]) -> np.ndarray:
    with torch.inference_mode():
        x = torch.as_tensor(np.stack([o.features for o in observations]), device=self.device)
        mask = torch.as_tensor(np.stack([o.action_mask for o in observations]), device=self.device)
        q = self.model(x).masked_fill(~mask, -1e9)
        return q.argmax(dim=1).cpu().numpy()
""").body[0]
    if ast.dump(old_act, include_attributes=False) != ast.dump(
        expected_act, include_attributes=False
    ):
        raise ValueError("Legacy greedy rule requires a separately reviewed adapter")
    return {
        "physics_method": method,
        "sim_sha256": _sha(old_directory / "sim.py"),
        "legacy_multistop_sha256": _sha(old_directory / "multistop.py"),
        "current_multistop_sha256": _sha(current_directory / "multistop.py"),
        "qnetwork_architecture_ast_equal": True,
        "legacy_rule_exact_ast": "finite_-1e9_argmax",
        "multistop_unified_diff": "".join(
            difflib.unified_diff(
                old.splitlines(True),
                new.splitlines(True),
                fromfile="legacy/multistop.py",
                tofile="current/multistop.py",
            )
        ),
    }


class LegacyGreedyPolicy:
    """Original finite-floor greedy math, with no clipping or legal repair."""

    def __init__(self, strict_policy):
        self.model, self.device = strict_policy.model, strict_policy.device

    def act_many(self, observations):
        with torch.inference_mode():
            x = torch.as_tensor(
                np.stack([o.features for o in observations]), device=self.device
            )
            mask = torch.as_tensor(
                np.stack([o.action_mask for o in observations]), device=self.device
            )
            raw = self.model(x)
            if not bool(torch.isfinite(raw).all()):
                raise FloatingPointError("Nonfinite legacy policy scores")
            return raw.masked_fill(~mask, -1e9).argmax(dim=1).cpu().numpy()


class NativeGreedyPolicy:
    """Verified native library math; illegal finite choices reach simulator penalties."""

    def __init__(self, verified_adapter):
        self.model, self.algorithm = verified_adapter.model, verified_adapter.algorithm

    def act_many(self, observations):
        features = np.stack([o.features for o in observations]).astype(np.float32)
        masks = np.stack([o.action_mask for o in observations]).astype(bool)
        if not np.isfinite(features).all() or not masks.any(axis=1).all():
            raise ValueError("Native active observations violate the public contract")
        actions, _ = self.algorithm.predict(
            features, deterministic=True, action_masks=masks
        )
        actions = np.asarray(actions).reshape(-1)
        if len(actions) != len(observations) or not np.isin(actions, [0, 1, 2]).all():
            raise ValueError("Native policy returned malformed actions")
        return actions.astype(np.int64)


class BaselineBatchPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.model = SimpleNamespace(observation_size=22, action_count=3)

    def act_many(self, observations):
        return np.asarray([self.policy.act(o) for o in observations], dtype=np.int64)


def _legacy_snapshot(root, actor):
    spec = _read(_path(root, actor["run_spec"]))
    run = _path(root, actor["run_spec"]).parent
    return run.parents[1] / spec["source_snapshot"]["path"] / "pitwall_bench", spec


def _load_old_physics(directory):
    alias = "_pitwall_legacy_" + _sha(directory / "multistop.py")[:16]
    if alias not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            alias,
            directory / "__init__.py",
            submodule_search_locations=[str(directory)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    return importlib.import_module(alias + ".multistop")


def prepare_legacy_compatibility(root, output_dir, actor_specs=None):
    """Known 2M validation trajectories only; never constructs a reserved case."""
    root, output = Path(root).resolve(), Path(output_dir).resolve()
    if not output.is_relative_to(root) or output.exists():
        raise FileExistsError("Use a new root-contained compatibility directory")
    cfg = multistop.multi_config_from_mapping(_read(root / CONFIG_PATH))
    if _sha(root / CONFIG_PATH) != CONTROLLED_CONFIG_SHA:
        raise ValueError("Controlled configuration changed")
    current = root / "src/pitwall_bench"
    actors = [
        a
        for a in (actor_specs or default_actor_specs())
        if a["family"] in {"dqn", "student"}
    ]
    bindings, evidence = {}, {}
    _bind(root, bindings, root / CONFIG_PATH)
    for name in SOURCE_NAMES:
        _bind(root, bindings, current / name)
    torch.set_num_threads(2)
    seeds = (2_000_000, 2_000_091)
    with threadpool_limits(limits=2):
        for actor in actors:
            old_dir, spec = _legacy_snapshot(root, actor)
            proof = cache_only_physics_proof(old_dir, current)
            for name, digest in spec["source_snapshot"]["files"].items():
                path = old_dir / name
                if _sha(path) != digest:
                    raise ValueError("Legacy fitted source copy changed")
                _bind(root, bindings, path)
            for key in ("checkpoint", "summary", "run_spec"):
                _bind(root, bindings, _path(root, actor[key]))
            old_module = _load_old_physics(old_dir)
            old_cfg = old_module.multi_config_from_mapping(asdict(cfg))
            strict = rl.DQNPolicy.load(_path(root, actor["checkpoint"]), "cpu")
            legacy = LegacyGreedyPolicy(strict)
            states = 0
            min_legal_score = float("inf")
            action_differences = 0
            for regime in MULTI_REGIMES:
                for seed in seeds:
                    a = multistop.sample_multi_scenario(seed, cfg, regime)
                    b = old_module.sample_multi_scenario(seed, old_cfg, regime)
                    for name in vars(a):
                        if name != "config":
                            np.testing.assert_equal(getattr(a, name), getattr(b, name))
                    env, old_env = multistop.MultiStopEnv(a), old_module.MultiStopEnv(b)
                    while not env.done:
                        one, two = env.observation(), old_env.observation()
                        np.testing.assert_array_equal(one.features, two.features)
                        np.testing.assert_array_equal(one.action_mask, two.action_mask)
                        actions = legacy.act_many([one, two])
                        if actions[0] != actions[1]:
                            raise ValueError(
                                "Legacy/live physics produce different greedy actions"
                            )
                        raw = (
                            strict.model(
                                torch.as_tensor(one.features[None], dtype=torch.float32)
                            )
                            .detach()
                            .numpy()[0]
                        )
                        min_legal_score = min(
                            min_legal_score, float(raw[one.action_mask].min())
                        )
                        action_differences += int(actions[0] != strict.act(one))
                        env.step(int(actions[0]))
                        old_env.step(int(actions[1]))
                        states += 1
                    if env.info() != old_env.info():
                        raise ValueError("Legacy/live terminal trajectories differ")
                    np.testing.assert_equal(
                        multistop.multi_oracle_plan(a), old_module.multi_oracle_plan(b)
                    )
            evidence[actor["name"]] = {
                **proof,
                "checkpoint_sha256": _sha(_path(root, actor["checkpoint"])),
                "validation_cases": len(seeds) * len(MULTI_REGIMES),
                "visited_states": states,
                "strict_vs_legacy_action_differences": action_differences,
                "minimum_visited_legal_score": min_legal_score,
                "limit": "Visited validation states only; exact original finite-floor rule is retained for final evaluation",
            }
    for relative, digest in bindings.items():
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Compatibility inputs changed")
    output.mkdir(parents=True)
    report = {
        "role": "pre-final validation compatibility, no reserved scenarios",
        "validation_seeds": list(seeds),
        "regimes": list(MULTI_REGIMES),
        "reserved_cases_constructed": False,
        "bindings": bindings,
        "actors": evidence,
    }
    _write_new(output / "compatibility.json", report)
    return report


@dataclass(frozen=True)
class ProtocolHandle:
    root: Path
    directory: str
    expected_sha256: str


def _actor_metadata(root, spec, config, bindings, compatibility, runtime=None):
    actor = dict(spec)
    family = actor["family"]
    if family not in RULES:
        raise ValueError("Unsupported actor family")
    checkpoint, summary_path = (
        _path(root, actor[key]) for key in ("checkpoint", "summary")
    )
    summary = _read(summary_path)
    expected_filename = "best.zip" if family == "sb3_ppo" else "best.pt"
    if checkpoint.parent != summary_path.parent or checkpoint.name != expected_filename:
        raise ValueError("Use the paired producer summary and selected best artifact")
    if summary["race_config"] != config:
        raise ValueError("Actor race priors differ from the controlled recipe")
    config_key = {
        "dqn": "train_config",
        "student": "distill_config",
        "custom_ppo": "ppo_config",
        "sb3_ppo": "config",
    }[family]
    if (
        summary[config_key]["seed"] != actor["seed"]
        or summary[config_key]["task"] != "multi_stop"
    ):
        raise ValueError("Actor training seed/task differs")
    if summary[config_key]["hidden"] != (256 if family == "student" else 128):
        raise ValueError("Actor architecture differs from the declared selected recipe")
    if family == "student" and summary.get("teacher_privileged") is not False:
        raise ValueError("Student teacher must be explicitly causal")
    for key in ("checkpoint", "summary"):
        _bind(root, bindings, _path(root, actor[key]))
    digest = _sha(checkpoint)
    if family in {"dqn", "student"}:
        provenance = _read(root / PROVENANCE_PATH)
        match = [r for r in provenance["records"] if r["checkpoint_sha256"] == digest]
        if len(match) != 1 or match[0]["producer_summary_sha256"] != _sha(summary_path):
            raise ValueError("Legacy actor differs from preserved selected provenance")
        _bind(root, bindings, root / PROVENANCE_PATH)
        proof = compatibility["actors"].get(actor["name"])
        if not proof or proof["checkpoint_sha256"] != digest:
            raise ValueError("Missing pre-final legacy compatibility proof")
        actor["compatibility"] = proof
    elif family == "custom_ppo":
        if (
            summary["policy_interface_version"] != multistop.MULTI_INTERFACE_VERSION
            or summary["observation_size"] != 22
            or summary["action_count"] != 3
            or summary["artifact_sha256"][checkpoint.name] != digest
        ):
            raise ValueError("Custom PPO checkpoint/interface differs")
        runtime = runtime if runtime is not None else _runtime()
        if summary["runtime_identity"] != {
            "python": runtime["python"],
            "torch": runtime["versions"]["torch"],
            "numpy": runtime["versions"]["numpy"],
        }:
            raise ValueError("Custom PPO producer runtime differs")
        for name in (
            "ppo.py",
            "rl.py",
            "sim.py",
            "multistop.py",
            "traffic.py",
            "policies.py",
        ):
            if summary["source_identity"][name] != _sha(
                root / "src/pitwall_bench" / name
            ):
                raise ValueError("Custom PPO source identity differs")
    else:
        protocol = summary_path.with_name("experiment_protocol.json")
        if (
            _sha(protocol) != summary["experiment_protocol_sha256"]
            or summary["source_identity"] != sb3_reference.source_identity()
            or summary["runtime_identity"]
            != (runtime if runtime is not None else _runtime())
            or summary["checkpoints"][checkpoint.name]["sha256"] != digest
            or summary["audit"]["invalid_actions"]
            or summary["audit"]["nontraining_scenarios"]
        ):
            raise ValueError("Native actor provenance/runtime/audit differs")
        declared = _read(protocol)
        if any(summary.get(key) != value for key, value in declared.items()):
            raise ValueError("Native producer protocol differs")
        _bind(root, bindings, protocol)
    seed_evidence = {
        "dqn": "Embedded train_config.seed plus frozen producer/checkpoint identity",
        "custom_ppo": "Embedded ppo_config.seed plus frozen producer/checkpoint identity",
        "sb3_ppo": "Native algorithm seed plus frozen producer/checkpoint identity",
        "student": "Frozen producer/checkpoint identity; historical exports may omit embedded seed; any present seed must agree",
    }
    actor.update(
        checkpoint_sha256=digest,
        inference_rule=RULES[family],
        training_seed_evidence=seed_evidence[family],
    )
    return actor


def prepare_protocol(
    root,
    directory,
    compatibility_path=None,
    actor_specs=None,
    omissions=None,
    seed_start=9_000_000,
    recovery_manifest=None,
):
    """Freeze a concrete candidate without constructing scenarios or loading weights."""
    root = Path(root).resolve()
    output = _path(root, directory)
    if output.exists():
        raise FileExistsError("Final strategy protocol must be exclusive")
    if type(seed_start) is not int or seed_start < rl.FINAL_SEED_MIN:
        raise ValueError("Final strategy seeds must be reserved >=9000000")
    config_path = root / CONFIG_PATH
    if _sha(config_path) != CONTROLLED_CONFIG_SHA:
        raise ValueError("Controlled configuration checksum differs")
    config = asdict(multistop.multi_config_from_mapping(_read(config_path)))
    bindings = {}
    _bind(root, bindings, config_path)
    sources = {name: _sha(root / "src/pitwall_bench" / name) for name in SOURCE_NAMES}
    for name in sources:
        _bind(root, bindings, root / "src/pitwall_bench" / name)
    specs = actor_specs if actor_specs is not None else default_actor_specs()
    omissions = omissions or {}
    expected_seeds = {
        "custom_ppo": {17, 42, 73},
        "sb3_ppo": {17, 42, 73},
        "dqn": {17, 42, 73},
        "student": {17, 42},
    }
    for family, expected in expected_seeds.items():
        selected = [a for a in specs if a["family"] == family]
        if not selected and family in {"dqn", "student"} and omissions.get(family):
            continue
        if len(selected) != len(expected) or {a["seed"] for a in selected} != expected:
            raise ValueError("Keep all declared replicas in every included family")
    if len({a["name"] for a in specs}) != len(specs):
        raise ValueError("Actor names must be unique")
    if {a["name"] for a in specs} & {"fixed_42pct", "causal_search"} or len(
        {a["checkpoint"] for a in specs}
    ) != len(specs):
        raise ValueError("Actor checkpoints/names may not duplicate another policy")
    if any(
        family not in {"dqn", "student"} or any(a["family"] == family for a in specs)
        for family in omissions
    ):
        raise ValueError(
            "Only genuinely omitted legacy families may carry omission reasons"
        )
    compatibility = {"actors": {}}
    if any(a["family"] in {"dqn", "student"} for a in specs):
        if compatibility_path is None:
            raise ValueError(
                "Legacy families require pre-final source/trajectory evidence"
            )
        compatibility = _read(_path(root, compatibility_path))
        if compatibility["reserved_cases_constructed"] or compatibility[
            "validation_seeds"
        ] != [2_000_000, 2_000_091]:
            raise ValueError(
                "Compatibility gate must use declared validation seeds only"
            )
        for relative, digest in compatibility["bindings"].items():
            if _sha(_path(root, relative)) != digest:
                raise ValueError("Compatibility source/checkpoint binding changed")
            bindings[relative] = digest
        _bind(root, bindings, _path(root, compatibility_path))
    runtime = _runtime()
    actors = [
        _actor_metadata(root, a, config, bindings, compatibility, runtime)
        for a in specs
    ]
    actors = [
        dict(
            name="fixed_42pct",
            family="fixed_42pct",
            seed=None,
            inference_rule="Unchanged causal 42% one-stop baseline",
        ),
        dict(
            name="causal_search",
            family="causal_search",
            seed=None,
            inference_rule="Unchanged public estimated-wear one/two-stop planner",
        ),
    ] + actors
    scenario_definition = {
        "race_config": config,
        "physics_sha256": {k: sources[k] for k in ["sim.py", "multistop.py"]},
        "regimes": list(MULTI_REGIMES),
        "regime_definitions": REGIME_DEFINITIONS,
        "seed_start": seed_start,
        "count": FINAL_COUNT,
        "same_base_ids_across_regimes": True,
        "randomize_config": False,
        "numpy_version": np.__version__,
    }
    scenario_id = hashlib.sha256(_canonical(scenario_definition).encode()).hexdigest()
    recovery = None
    if recovery_manifest is not None:
        recovery_manifest = _path(root, recovery_manifest).relative_to(root).as_posix()
        recovery, recovery_bindings = _verified_recovery(
            root, recovery_manifest, actors, scenario_id
        )
        bindings.update(recovery_bindings)
        _bind(root, bindings, _path(root, recovery_manifest))
    plan = {
        "version": "controlled_final_v3" if recovery else "controlled_final_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "role": "Predeclared synthetic final diagnostic, not real-F1 strategy evidence",
        "bindings": bindings,
        "sources": sources,
        "runtime": runtime,
        "actors": actors,
        "omitted_families": omissions,
        "compatibility_proof": compatibility_path,
        "recovery_manifest": recovery_manifest,
        "recovery_marker_token": hashlib.sha256(
            _canonical(recovery).encode()
        ).hexdigest()[:24]
        if recovery
        else None,
        "scenario_definition": scenario_definition,
        "scenario_definition_id": scenario_id,
        "race_config": config,
        "seed_start": seed_start,
        "count": FINAL_COUNT,
        "regimes": list(MULTI_REGIMES),
        "expected_rows": len(actors) * len(MULTI_REGIMES) * FINAL_COUNT,
        "decision_device": "cpu",
        "cpu_threads": 2,
        "max_seconds": REMAINING_FINAL_SECONDS if recovery else 1800.0,
        "global_deadline_utc": GLOBAL_DEADLINE_UTC if recovery else None,
        "failure_policy": "Finite invalid terminal penalties retained in all means/rates; malformed/nonfinite/software/identity failures abort with completed-chunk JSONL prefix, no completed receipt, no skip/extension/resume",
        "score_scope": SCORE_SCOPE,
        "reference": "Post-rollout clairvoyant synthetic fixed-plan oracle; never passed to any actor",
        "family_aggregation": "Average every included replica within basecase; never select best training seed",
        "uncertainty": "Paired bootstrap whole base IDs; macroregime comparisons first average all seven outcomes per base; intervals conditional on these fixed selected actors, not retraining randomness",
        "fairness": "Matched physics/noise paths, but training interactions/width/optimizer/compute/selection frequency differ; no equal-compute causal algorithm claim",
        "timing": "Per actor/regime rollout wall time on shared CPU; not single-decision latency",
    }
    output.mkdir(parents=True)
    for name in sources:
        copied = output / "source/pitwall_bench" / name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "src/pitwall_bench" / name, copied)
    _write_new(output / "protocol.json", plan)
    return ProtocolHandle(
        root, output.relative_to(root).as_posix(), _sha(output / "protocol.json")
    )


def _required_binding_paths(root, plan):
    """Reconstruct mandatory coverage rather than trusting an arbitrary manifest."""
    if set(plan["sources"]) != set(SOURCE_NAMES):
        raise ValueError("Final evaluator source coverage differs")
    required = {CONFIG_PATH} | {f"src/pitwall_bench/{name}" for name in SOURCE_NAMES}
    if plan.get("recovery_manifest"):
        _, recovery_bindings = _verified_recovery(
            root,
            plan["recovery_manifest"],
            plan["actors"],
            plan["scenario_definition_id"],
        )
        required.add(plan["recovery_manifest"])
        for relative, digest in recovery_bindings.items():
            if plan["bindings"].get(relative) != digest:
                raise ValueError("Final recovery evidence binding coverage differs")
            required.add(relative)
    names = [actor["name"] for actor in plan["actors"]]
    if len(names) != len(set(names)):
        raise ValueError("Final policy names are duplicated")
    for baseline in ("fixed_42pct", "causal_search"):
        selected = [a for a in plan["actors"] if a["name"] == baseline]
        if (
            len(selected) != 1
            or selected[0]["family"] != baseline
            or selected[0]["seed"] is not None
            or "checkpoint" in selected[0]
        ):
            raise ValueError("Final baseline identity differs")
    expected = {
        "custom_ppo": {17, 42, 73},
        "sb3_ppo": {17, 42, 73},
        "dqn": {17, 42, 73},
        "student": {17, 42},
    }
    learned = [
        a for a in plan["actors"] if a["name"] not in {"fixed_42pct", "causal_search"}
    ]
    if any(a["family"] not in RULES for a in learned):
        raise ValueError("Final actor family differs")
    if any(
        family not in {"dqn", "student"} or any(a["family"] == family for a in learned)
        for family in plan["omitted_families"]
    ):
        raise ValueError("Final omission metadata differs from included actors")
    for family, seeds in expected.items():
        selected = [a for a in learned if a["family"] == family]
        if (
            not selected
            and family in {"dqn", "student"}
            and plan["omitted_families"].get(family)
        ):
            continue
        if len(selected) != len(seeds) or {a["seed"] for a in selected} != seeds:
            raise ValueError("Final family lost declared training replicas")
    if len({_path(root, a["checkpoint"]) for a in learned}) != len(learned):
        raise ValueError("Final actor checkpoints are duplicated")
    legacy = [a for a in learned if a["family"] in {"dqn", "student"}]
    compatibility = {"actors": {}}
    if legacy:
        proof_path = plan.get("compatibility_proof")
        if not proof_path:
            raise ValueError("Final legacy compatibility proof is missing")
        required.add(proof_path)
        required.add(PROVENANCE_PATH)
        compatibility = _read(_path(root, proof_path))
        if (
            compatibility["reserved_cases_constructed"] is not False
            or compatibility["validation_seeds"] != [2_000_000, 2_000_091]
            or compatibility["regimes"] != list(MULTI_REGIMES)
        ):
            raise ValueError("Final compatibility partition differs")
        base_proof_bindings = {CONFIG_PATH} | {
            f"src/pitwall_bench/{name}" for name in SOURCE_NAMES
        }
        if not base_proof_bindings.issubset(compatibility["bindings"]):
            raise ValueError("Final compatibility evaluator binding coverage differs")
        for relative, digest in compatibility["bindings"].items():
            if plan["bindings"].get(relative) != digest:
                raise ValueError("Final compatibility binding coverage differs")
            required.add(relative)
    for actor in learned:
        required.update(actor[key] for key in ("checkpoint", "summary"))
        if actor["family"] == "sb3_ppo":
            required.add(
                (_path(root, actor["summary"]).with_name("experiment_protocol.json"))
                .relative_to(root)
                .as_posix()
            )
        if actor["family"] in {"dqn", "student"}:
            required.add(actor["run_spec"])
            proof_required = {
                actor[key] for key in ("checkpoint", "summary", "run_spec")
            }
            old, spec = _legacy_snapshot(root, actor)
            for name, digest in spec["source_snapshot"]["files"].items():
                relative = (old / name).relative_to(root).as_posix()
                if plan["bindings"].get(relative) != digest:
                    raise ValueError("Final fitted-source binding coverage differs")
                required.add(relative)
                proof_required.add(relative)
            if not proof_required.issubset(compatibility["bindings"]):
                raise ValueError(
                    "Final compatibility actor/source binding coverage differs"
                )
            proof = compatibility["actors"][actor["name"]]
            for key, value in cache_only_physics_proof(
                old, root / "src/pitwall_bench"
            ).items():
                if proof.get(key) != value:
                    raise ValueError("Final fitted-physics proof differs")
    return required, learned, compatibility


def verify_protocol(handle: ProtocolHandle):
    root = Path(handle.root).resolve()
    folder = _path(root, handle.directory)
    if _sha(folder / "protocol.json") != handle.expected_sha256:
        raise ValueError("Externally retained final protocol checksum differs")
    plan = _read(folder / "protocol.json")
    if (
        plan["version"] not in {"controlled_final_v2", "controlled_final_v3"}
        or plan["seed_start"] < rl.FINAL_SEED_MIN
        or plan["count"] != FINAL_COUNT
        or plan["regimes"] != list(MULTI_REGIMES)
    ):
        raise ValueError("Final protocol scenario partition differs")
    if plan["version"] == "controlled_final_v3":
        if (
            not plan.get("recovery_manifest")
            or plan.get("max_seconds") != REMAINING_FINAL_SECONDS
            or plan.get("global_deadline_utc") != GLOBAL_DEADLINE_UTC
        ):
            raise ValueError("Specific final recovery budget/manifest differs")
        recovery = _read(_path(root, plan["recovery_manifest"]))
        if (
            plan.get("recovery_marker_token")
            != hashlib.sha256(_canonical(recovery).encode()).hexdigest()[:24]
        ):
            raise ValueError("Versioned recovery marker identity differs")
    elif plan.get("recovery_manifest") or plan.get("recovery_marker_token"):
        raise ValueError("A standard final plan may not bypass prior access markers")
    required, learned, compatibility = _required_binding_paths(root, plan)
    if not required.issubset(plan["bindings"]):
        raise ValueError("Final required input/source binding coverage differs")
    for relative, digest in plan["bindings"].items():
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Frozen final input/source changed: " + relative)
    for name, digest in plan["sources"].items():
        if plan["bindings"].get(f"src/pitwall_bench/{name}") != digest:
            raise ValueError("Final source and binding identities differ")
        if _sha(folder / "source/pitwall_bench" / name) != digest:
            raise ValueError("Frozen evaluator copy changed")
    runtime = _runtime()
    if runtime != plan["runtime"]:
        raise ValueError("Final strategy runtime changed")
    if _sha(root / CONFIG_PATH) != CONTROLLED_CONFIG_SHA or plan[
        "race_config"
    ] != asdict(multistop.multi_config_from_mapping(_read(root / CONFIG_PATH))):
        raise ValueError("Final controlled recipe differs")
    checked = {}
    for actor in learned:
        if (
            _actor_metadata(
                root, actor, plan["race_config"], checked, compatibility, runtime
            )
            != actor
        ):
            raise ValueError("Final actor producer identity differs")
    if any(plan["bindings"].get(path) != digest for path, digest in checked.items()):
        raise ValueError("Final actor binding coverage differs")
    if (
        hashlib.sha256(_canonical(plan["scenario_definition"]).encode()).hexdigest()
        != plan["scenario_definition_id"]
    ):
        raise ValueError("Scenario definition identity differs")
    definition = plan["scenario_definition"]
    if any(
        definition[key] != plan[key]
        for key in ("seed_start", "count", "regimes", "race_config")
    ):
        raise ValueError("Scenario descriptor and execution fields differ")
    if (
        plan["expected_rows"]
        != len(plan["actors"]) * len(plan["regimes"]) * plan["count"]
    ):
        raise ValueError("Declared result coverage differs")
    return plan


def _load_actor(root, actor, config):
    family = actor["family"]
    if family == "fixed_42pct":
        return BaselineBatchPolicy(multistop.MultiFixedPolicy())
    if family == "causal_search":
        return BaselineBatchPolicy(multistop.MultiSearchPolicy())
    checkpoint = _path(root, actor["checkpoint"])
    if family == "sb3_ppo":
        verified = sb3_reference.SB3PolicyAdapter.from_directory(
            checkpoint.parent, checkpoint.name, "cpu"
        )
        if verified.algorithm.seed != actor["seed"]:
            raise ValueError("Embedded native training seed differs")
        result = NativeGreedyPolicy(verified)
        result.format_metadata = {
            "format": "native_sb3_zip",
            "dimensions": [22, 3],
            "training_seed": verified.algorithm.seed,
        }
        return result
    # Model bytes were bound before this trusted local checkpoint is deserialized.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "policy_interface_version" in state:
        if state["policy_interface_version"] != multistop.MULTI_INTERFACE_VERSION:
            raise ValueError("Embedded actor policy interface differs")
    elif family in {"dqn", "student"}:
        proof = actor.get("compatibility", {})
        digest = _sha(checkpoint)
        if (
            actor.get("checkpoint_sha256") != digest
            or proof.get("checkpoint_sha256") != digest
            or proof.get("qnetwork_architecture_ast_equal") is not True
            or proof.get("legacy_rule_exact_ast") != "finite_-1e9_argmax"
            or proof.get("physics_method")
            not in {"byte_identical", "only_exact_candidate_cache_4096_to_1024"}
            or proof.get("sim_sha256") != _sha(root / "src/pitwall_bench/sim.py")
            or proof.get("current_multistop_sha256")
            != _sha(root / "src/pitwall_bench/multistop.py")
        ):
            raise ValueError(
                "Unversioned legacy interface requires frozen checkpoint/architecture/physics compatibility proof"
            )
    else:
        raise ValueError("Explicit actor policy interface is required")
    if (
        state["race_config"] != config
        or state["observation_size"] != 22
        or state["action_count"] != 3
        or state["train_config"]["task"] != "multi_stop"
    ):
        raise ValueError("Embedded actor configuration/interface differs")
    summary = _read(_path(root, actor["summary"]))
    config_key = {
        "dqn": "train_config",
        "student": "distill_config",
        "custom_ppo": "ppo_config",
    }[family]
    if state["train_config"]["hidden"] != summary[config_key]["hidden"]:
        raise ValueError("Embedded actor architecture differs from producer")
    if family == "dqn" and state["train_config"].get("seed") != actor["seed"]:
        raise ValueError("Embedded DQN training seed differs")
    if (
        family == "custom_ppo"
        and state.get("ppo_config", {}).get("seed") != actor["seed"]
    ):
        raise ValueError("Embedded PPO training seed differs")
    for key in ("train_config", "distill_config"):
        if "seed" in state.get(key, {}) and state[key]["seed"] != actor["seed"]:
            raise ValueError("Embedded actor training seed differs")
    if family == "custom_ppo":
        for key in ("source_identity", "runtime_identity", "configuration_sha256"):
            if state[key] != summary[key]:
                raise ValueError("Embedded custom PPO identity differs")
    policy = rl.DQNPolicy.load(checkpoint, "cpu")
    result = LegacyGreedyPolicy(policy) if family in {"dqn", "student"} else policy
    result.format_metadata = {
        "format": "historical_pt" if family in {"dqn", "student"} else "custom_ppo_pt",
        "dimensions": [22, 3],
        "interface_field_present": "policy_interface_version" in state,
        "declared_interface": state.get("policy_interface_version"),
        "missing_legacy_interface_proven": "policy_interface_version" not in state,
    }
    return result


def _markers(root, folder, plan):
    result = [(folder / "access_marker.json", "__study__")]
    marker_filename = (
        "final_strategy_recovery_access_" + plan["recovery_marker_token"] + ".json"
        if plan.get("recovery_manifest")
        else "final_strategy_access.json"
    )
    for actor in plan["actors"]:
        if "checkpoint" in actor:
            result.append(
                (
                    _path(root, actor["checkpoint"]).parent / marker_filename,
                    actor["name"],
                )
            )
    return result


def _marker_content(handle, plan, actor):
    return {
        "kind": "controlled_final_strategy",
        "protocol_sha256": handle.expected_sha256,
        "scenario_definition_id": plan["scenario_definition_id"],
        "actor": actor,
    }


def _verify_markers(handle, plan):
    root = Path(handle.root).resolve()
    folder = _path(root, handle.directory)
    for path, actor in _markers(root, folder, plan):
        if not path.is_file() or _read(path) != _marker_content(handle, plan, actor):
            raise ValueError(
                "Final access marker missing or assigned to another protocol"
            )


def _case_rows(rows, actor, regime, plan):
    seeds = [int(row["seed"]) for row in rows]
    expected = list(range(plan["seed_start"], plan["seed_start"] + plan["count"]))
    if len(rows) != len(expected) or sorted(seeds) != expected:
        raise ValueError("Final actor returned missing/duplicate/unmatched scenarios")
    result = []
    for row in rows:
        if row["regime"] != regime:
            raise ValueError("Final actor returned the wrong regime")
        values = np.asarray(
            [row["race_time"], row["oracle_race_time"], row["regret_seconds"]],
            dtype=float,
        )
        if (
            not np.isfinite(values).all()
            or abs(values[0] - values[1] - values[2]) > 1e-7
            or (bool(row["valid_finish"]) and values[2] < -1e-7)
        ):
            raise ValueError(
                "Final race/reference outcome is nonfinite or inconsistent"
            )
        if row["valid_finish"] and (
            row["completed_laps"] != plan["race_config"]["n_laps"]
            or not row["hard_used"]
            or not 1 <= row["stops_used"] <= plan["race_config"]["max_stops"]
            or row["invalid_actions"]
        ):
            raise ValueError("Final finish legality is inconsistent")
        case_id = hashlib.sha256(
            _canonical(
                {
                    "definition": plan["scenario_definition_id"],
                    "seed": int(row["seed"]),
                    "regime": regime,
                }
            ).encode()
        ).hexdigest()
        result.append(
            {
                **row,
                "policy": actor["name"],
                "family": actor["family"],
                "training_seed": actor["seed"],
                "scenario_id": case_id,
                "penalized_objective_s": float(values[0]),
                "reference_difference_s": float(values[2]),
            }
        )
    return result


def _verify_case_identity_coverage(table, plan):
    if (
        len(table) != plan["expected_rows"]
        or table.duplicated(["policy", "regime", "seed"]).any()
    ):
        raise ValueError("Final result Cartesian coverage differs")
    actor_names = {a["name"] for a in plan["actors"]}
    if set(table.policy) != actor_names or set(table.regime) != set(plan["regimes"]):
        raise ValueError("Final actor/regime coverage differs")
    actor_map = {a["name"]: a for a in plan["actors"]}
    if not table.family.eq(
        table.policy.map(lambda name: actor_map[name]["family"])
    ).all():
        raise ValueError("Final case family identity differs from its policy")
    for name, part in table.groupby("policy", sort=False):
        expected_seed = actor_map[name]["seed"]
        if expected_seed is None:
            valid = part.training_seed.isna().all()
        else:
            valid = part.training_seed.eq(expected_seed).all()
        if not valid:
            raise ValueError("Final case training seed differs from its policy")
    expected_seeds = set(range(plan["seed_start"], plan["seed_start"] + plan["count"]))
    values = pd.to_numeric(table.seed, errors="raise").to_numpy(float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Final base identities must be finite integers")
    for (_, regime), part in table.groupby(["policy", "regime"], sort=False):
        if len(part) != plan["count"] or set(part.seed.astype(int)) != expected_seeds:
            raise ValueError("A policy lost matched base cases")
        for seed, scenario_id in zip(part.seed, part.scenario_id, strict=True):
            expected_id = hashlib.sha256(
                _canonical(
                    {
                        "definition": plan["scenario_definition_id"],
                        "seed": int(seed),
                        "regime": regime,
                    }
                ).encode()
            ).hexdigest()
            if scenario_id != expected_id:
                raise ValueError("Final case scenario identity differs")


def summarize_cases(rows, plan):
    table = pd.DataFrame(rows)
    _verify_case_identity_coverage(table, plan)
    oracle = table.groupby(["regime", "seed"]).oracle_race_time
    if (oracle.max() - oracle.min()).gt(1e-8).any():
        raise ValueError("Policies did not share the same scenario reference")
    for _, cases in table.groupby(["regime", "seed"]):
        if (
            len({_canonical(value) for value in cases.oracle_plan}) != 1
            or cases.scenario_id.nunique() != 1
        ):
            raise ValueError("Scenario identity/oracle plan differs across policies")
    summaries = []
    for (regime, name), part in table.groupby(["regime", "policy"], sort=False):
        expected_seeds = set(
            range(plan["seed_start"], plan["seed_start"] + plan["count"])
        )
        if len(part) != plan["count"] or set(part.seed.astype(int)) != expected_seeds:
            raise ValueError("A policy lost matched base cases")
        regret = part.reference_difference_s.to_numpy(float)
        summaries.append(
            {
                "regime": regime,
                "policy": name,
                "family": part.family.iloc[0],
                "training_seed": None
                if pd.isna(part.training_seed.iloc[0])
                else int(part.training_seed.iloc[0]),
                "n": len(part),
                "mean_reference_difference_s": float(regret.mean()),
                "p90_reference_difference_s": float(np.quantile(regret, 0.9)),
                "p95_reference_difference_s": float(np.quantile(regret, 0.95)),
                "max_reference_difference_s": float(regret.max()),
                "mean_penalized_objective_s": float(part.penalized_objective_s.mean()),
                "metric_scope": SCORE_SCOPE,
                "invalid_finish_rate": float((~part.valid_finish.astype(bool)).mean()),
            }
        )
    family_cases = table.groupby(
        ["regime", "family", "seed"], sort=False
    ).reference_difference_s.mean()
    family_summary = []
    for (regime, family), part in family_cases.groupby(level=["regime", "family"]):
        actor_cases = table.loc[table.regime.eq(regime) & table.family.eq(family)]
        actor_means = [
            r["mean_reference_difference_s"]
            for r in summaries
            if r["regime"] == regime and r["family"] == family
        ]
        family_summary.append(
            {
                "regime": regime,
                "family": family,
                "n_base_cases": len(part),
                "actors_averaged": len(actor_means),
                "mean_reference_difference_s": float(part.mean()),
                "training_actor_mean_range_s": [min(actor_means), max(actor_means)],
                "metric_scope": SCORE_SCOPE,
                "invalid_finish_rate": float(
                    (~actor_cases.valid_finish.astype(bool)).mean()
                ),
                "actor_case_count": len(actor_cases),
            }
        )
    included = set(table.family)
    comparisons = [(family, "causal_search") for family in RULES if family in included]
    comparisons += [
        ("custom_ppo", control)
        for control in ("sb3_ppo", "dqn", "student")
        if control in included
    ]
    paired = []
    for agent, baseline in comparisons:
        for regime in plan["regimes"] + ["macro_all_regimes"]:
            if regime == "macro_all_regimes":
                a = family_cases.xs(agent, level="family").groupby(level="seed").mean()
                b = (
                    family_cases.xs(baseline, level="family")
                    .groupby(level="seed")
                    .mean()
                )
            else:
                a, b = (
                    family_cases.loc[regime, agent],
                    family_cases.loc[regime, baseline],
                )
            if set(a.index) != set(b.index) or len(a) != plan["count"]:
                raise ValueError("Family comparison lost matched base IDs")
            differences = b.sort_index().to_numpy(float) - a.sort_index().to_numpy(
                float
            )
            comparison_cases = (
                table
                if regime == "macro_all_regimes"
                else table.loc[table.regime.eq(regime)]
            )
            paired.append(
                {
                    "regime": regime,
                    "agent_family": agent,
                    "baseline_family": baseline,
                    "positive_means_agent_lower_penalized_objective": True,
                    "metric_scope": SCORE_SCOPE,
                    "agent_invalid_finish_rate": float(
                        (
                            ~comparison_cases.loc[
                                comparison_cases.family.eq(agent), "valid_finish"
                            ].astype(bool)
                        ).mean()
                    ),
                    "baseline_invalid_finish_rate": float(
                        (
                            ~comparison_cases.loc[
                                comparison_cases.family.eq(baseline), "valid_finish"
                            ].astype(bool)
                        ).mean()
                    ),
                    **paired_mean_interval(differences),
                    "interval_scope": plan["uncertainty"],
                }
            )
    return {
        "actor_summaries": summaries,
        "family_summaries": family_summary,
        "family_paired_comparisons": paired,
    }


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _canonical_result_files(root, folder, plan):
    files = [
        folder / "results" / name
        for name in ("report.json", "cases.parquet", "cases.jsonl")
    ]
    files += [path for path, _ in _markers(root, folder, plan)]
    result = {path.relative_to(root).as_posix(): path for path in files}
    if plan.get("recovery_manifest"):
        path = _path(root, plan["recovery_manifest"])
        result[plan["recovery_manifest"]] = path
        for relative in _read(path)["bindings"]:
            result[relative] = _path(root, relative)
    return result


def _cached_report(handle, plan, receipt):
    root = Path(handle.root).resolve()
    folder = _path(root, handle.directory)
    required_fields = {"protocol_sha256", "completed", "case_rows", "files_sha256"}
    if (
        not isinstance(receipt, dict)
        or set(receipt) != required_fields
        or receipt["protocol_sha256"] != handle.expected_sha256
        or receipt["completed"] is not True
        or type(receipt["case_rows"]) is not int
        or receipt["case_rows"] != plan["expected_rows"]
        or not isinstance(receipt["files_sha256"], dict)
    ):
        raise ValueError("Final receipt schema/identity/coverage differs")
    files = _canonical_result_files(root, folder, plan)
    if set(receipt["files_sha256"]) != set(files):
        raise ValueError("Final receipt canonical file coverage differs")
    if (folder / "results/failure.json").exists():
        raise ValueError("Final receipt conflicts with recorded failure")
    for relative, path in files.items():
        if not path.is_file() or _sha(path) != receipt["files_sha256"][relative]:
            raise ValueError("Cached canonical final result or marker missing/changed")
    identities = pd.read_parquet(
        folder / "results/cases.parquet",
        columns=["policy", "family", "training_seed", "regime", "seed", "scenario_id"],
    )
    _verify_case_identity_coverage(identities, plan)
    report = _read(folder / "results/report.json")
    required_report = {
        "protocol_sha256": handle.expected_sha256,
        "scenario_definition_id": plan["scenario_definition_id"],
        "case_rows": plan["expected_rows"],
        "base_case_count": plan["count"],
        "regimes": plan["regimes"],
        "actors": plan["actors"],
        "score_scope": SCORE_SCOPE,
    }
    if not isinstance(report, dict) or any(
        report.get(key) != value for key, value in required_report.items()
    ):
        raise ValueError("Cached final report identity/coverage differs")
    return report


def _failed_v2_inputs(handle):
    """The one approved pre-scenario failure, never a generic scored-run override."""
    root = Path(handle.root).resolve()
    if (
        handle.directory != FAILED_DIRECTORY
        or handle.expected_sha256 != FAILED_PROTOCOL_SHA
    ):
        raise ValueError("Recovery is restricted to the reviewed failed V2 protocol")
    folder = _path(root, handle.directory)
    if _sha(folder / "protocol.json") != FAILED_PROTOCOL_SHA:
        raise ValueError("Failed protocol changed")
    old = _read(folder / "protocol.json")
    own_source = "final_strategy_evaluation.py"
    for name, digest in old["sources"].items():
        if _sha(folder / "source/pitwall_bench" / name) != digest:
            raise ValueError("Failed evaluator snapshot changed")
    for relative, digest in old["bindings"].items():
        if relative == f"src/pitwall_bench/{own_source}":
            if digest != old["sources"][own_source]:
                raise ValueError("Prior evaluator identities disagree")
            # Its immutable old copy is verified above. The repaired evaluator
            # is recorded separately, never relabelled with the old hash.
            continue
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Prior selected actor/config/source changed")
    if _runtime() != old["runtime"] or _sha(root / ZERO_AUDIT_PATH) != ZERO_AUDIT_SHA:
        raise ValueError("Prior runtime or independent zero-case audit changed")
    audit = _read(root / ZERO_AUDIT_PATH)
    if (
        audit.get("passed") is not True
        or audit.get("protocol_sha256") != FAILED_PROTOCOL_SHA
        or audit.get("frozen_evaluator_sha256") != old["sources"][own_source]
        or audit.get("new_scenarios_constructed") != 0
        or audit.get("new_scenarios_scored") != 0
        or audit.get("markers_removed_or_changed") is not False
    ):
        raise ValueError("Independent zero-case evidence differs")
    order = audit["execution_order_lines"]
    if (
        not order["complete_policy_dict_loader"]
        < order["reserved_regime_loop"]
        < order["evaluate_policy"]
    ):
        raise ValueError(
            "Failed execution was not demonstrably before scenario evaluation"
        )
    failure = _read(folder / "results/failure.json")
    if (
        failure.get("protocol_sha256") != FAILED_PROTOCOL_SHA
        or failure.get("phase") != {"policy": None, "regime": None}
        or failure.get("completed_chunk_case_rows") != 0
        or failure.get("error_type") != "KeyError"
        or failure.get("error") != "'policy_interface_version'"
        or (folder / "results/cases.jsonl").stat().st_size != 0
        or any(
            (folder / name).exists()
            for name in ("receipt.json", "results/report.json", "results/cases.parquet")
        )
    ):
        raise ValueError(
            "Failed V2 is not the approved empty pre-scenario format failure"
        )
    marker_paths = {
        p.relative_to(root).as_posix(): actor
        for p, actor in _markers(root, folder, old)
    }
    if len(marker_paths) != 1 + sum("checkpoint" in actor for actor in old["actors"]):
        raise ValueError("Prior marker coverage differs")
    evidence = {ZERO_AUDIT_PATH: ZERO_AUDIT_SHA}
    for relative, entry in audit["preserved_evidence"].items():
        path = _path(root, relative)
        if (
            not path.is_file()
            or path.stat().st_size != entry["bytes"]
            or _sha(path) != entry["sha256"]
        ):
            raise ValueError("Preserved failed-attempt evidence changed")
        evidence[relative] = entry["sha256"]
    if not set(marker_paths).issubset(evidence):
        raise ValueError("Prior marker evidence is incomplete")
    for relative, actor in marker_paths.items():
        if _read(_path(root, relative)) != _marker_content(handle, old, actor):
            raise ValueError("Original V2 access marker changed or reassigned")
    return old, evidence


def _preflight_bindings(root, old, evidence):
    bindings = dict(old["bindings"])
    bindings["src/pitwall_bench/final_strategy_evaluation.py"] = _sha(
        root / "src/pitwall_bench/final_strategy_evaluation.py"
    )
    bindings.update(evidence)
    for name in old["sources"]:
        _bind(
            root,
            bindings,
            _path(root, FAILED_DIRECTORY) / "source/pitwall_bench" / name,
        )
    return bindings


def _preflight_definition(old):
    return {
        "role": "known_validation_actual_loader_preflight",
        "prior_scenario_definition_id": old["scenario_definition_id"],
        "seed_start": PREFLIGHT_SEED_START,
        "count": PREFLIGHT_COUNT,
        "regimes": old["regimes"],
    }


def _validate_preflight_formats(formats, actors):
    if not isinstance(formats, dict) or set(formats) != {a["name"] for a in actors}:
        raise ValueError("Actual preflight actor format coverage differs")
    for actor in actors:
        value, family = formats[actor["name"]], actor["family"]
        if family in {"fixed_42pct", "causal_search"}:
            valid = value == {"format": "builtin_baseline"}
        elif family == "sb3_ppo":
            valid = value == {
                "format": "native_sb3_zip",
                "dimensions": [22, 3],
                "training_seed": actor["seed"],
            }
        else:
            valid = (
                isinstance(value, dict)
                and set(value)
                == {
                    "format",
                    "dimensions",
                    "interface_field_present",
                    "declared_interface",
                    "missing_legacy_interface_proven",
                }
                and value["format"]
                == (
                    "historical_pt" if family in {"dqn", "student"} else "custom_ppo_pt"
                )
                and value["dimensions"] == [22, 3]
            )
            if valid and value["interface_field_present"] is True:
                valid = (
                    value["declared_interface"] == multistop.MULTI_INTERFACE_VERSION
                    and value["missing_legacy_interface_proven"] is False
                )
            elif valid:
                valid = (
                    value["interface_field_present"] is False
                    and family in {"dqn", "student"}
                    and value["declared_interface"] is None
                    and value["missing_legacy_interface_proven"] is True
                )
        if not valid:
            raise ValueError("Actual preflight format/interface record differs")


def preflight_actual_actors(handle, output_directory):
    """All frozen actors through exact final loaders/backend on four known 2M cases."""
    root = Path(handle.root).resolve()
    old, evidence = _failed_v2_inputs(handle)
    output = _path(root, output_directory)
    if output.exists():
        raise FileExistsError(
            "Actual-actor preflight must have a new versioned directory"
        )
    current_source = _sha(root / "src/pitwall_bench/final_strategy_evaluation.py")
    bindings = _preflight_bindings(root, old, evidence)
    definition = _preflight_definition(old)
    probe = {
        **old,
        "seed_start": PREFLIGHT_SEED_START,
        "count": PREFLIGHT_COUNT,
        "expected_rows": len(old["actors"]) * len(old["regimes"]) * PREFLIGHT_COUNT,
        "scenario_definition_id": hashlib.sha256(
            _canonical(definition).encode()
        ).hexdigest(),
    }
    protocol = {
        "kind": "actual_final_actor_preflight_v1",
        "prior_protocol_sha256": handle.expected_sha256,
        "prior_directory": handle.directory,
        "bindings": bindings,
        "runtime": _runtime(),
        "executing_evaluator_source_sha256": current_source,
        "prior_evaluator_source_sha256": old["sources"]["final_strategy_evaluation.py"],
        "source_transition": "Old evaluator snapshot retained; repaired helper has its own hash; all original policy/physics/model/config bindings stay exact",
        "seed_start": PREFLIGHT_SEED_START,
        "count": PREFLIGHT_COUNT,
        "regimes": old["regimes"],
        "actors": old["actors"],
        "expected_rows": probe["expected_rows"],
        "decision_device": "cpu",
        "cpu_threads": 2,
        "selection": "No actor/weight/seed/regime/inference-rule selection or tuning",
        "reserved_cases_used": False,
    }
    output.mkdir(parents=True)
    sources = {}
    for name in SOURCE_NAMES:
        copied = output / "source/pitwall_bench" / name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "src/pitwall_bench" / name, copied)
        sources[name] = _sha(copied)
    protocol["source_sha256"] = sources
    _write_new(output / "protocol.json", protocol)
    protocol_sha = _sha(output / "protocol.json")
    torch.set_num_threads(2)
    rows, formats = [], {}
    phase = {"stage": "load", "actor": None, "regime": None}
    try:
        with (
            threadpool_limits(limits=2),
            (output / "cases.jsonl").open("x", encoding="utf-8") as stream,
        ):
            policies = {}
            for actor in old["actors"]:
                phase = {"stage": "load", "actor": actor["name"], "regime": None}
                policies[actor["name"]] = _load_actor(root, actor, old["race_config"])
                formats[actor["name"]] = getattr(
                    policies[actor["name"]],
                    "format_metadata",
                    {"format": "builtin_baseline"},
                )
            config = multistop.multi_config_from_mapping(old["race_config"])
            for regime in old["regimes"]:
                for actor in old["actors"]:
                    phase = {
                        "stage": "evaluate",
                        "actor": actor["name"],
                        "regime": regime,
                    }
                    cases = rl.evaluate_policy(
                        policies[actor["name"]],
                        config,
                        PREFLIGHT_COUNT,
                        PREFLIGHT_SEED_START,
                        regime,
                        randomize_config=False,
                    )
                    for case in _case_rows(cases, actor, regime, probe):
                        normalized = json.loads(
                            json.dumps(case, default=_json_default, allow_nan=False)
                        )
                        rows.append(normalized)
                        stream.write(json.dumps(normalized, allow_nan=False) + "\n")
                    stream.flush()
        table = pd.DataFrame(rows)
        _verify_case_identity_coverage(table, probe)
        _validate_preflight_formats(formats, old["actors"])
        refs = table.groupby(["regime", "seed"]).oracle_race_time
        if (refs.max() - refs.min()).gt(1e-8).any():
            raise ValueError("Preflight actors do not share scenario references")
        for relative, digest in bindings.items():
            if _sha(_path(root, relative)) != digest:
                raise ValueError("Actual preflight source/model/evidence changed")
        _failed_v2_inputs(handle)
        if (
            _runtime() != protocol["runtime"]
            or _sha(output / "protocol.json") != protocol_sha
        ):
            raise ValueError("Actual preflight protocol/runtime changed")
        export = table.copy()
        for name in ("pit_plan", "oracle_plan"):
            export[name + "_json"] = export[name].map(_canonical)
            export = export.drop(columns=name)
        export.to_parquet(output / "cases.parquet", index=False)
        report = {
            "passed": True,
            "protocol_sha256": protocol_sha,
            "case_rows": len(rows),
            "loaded_actor_names": list(policies),
            "formats": formats,
            "seed_start": PREFLIGHT_SEED_START,
            "count": PREFLIGHT_COUNT,
            "regimes": old["regimes"],
            "reserved_cases_used": False,
            "all_exact_final_loaders_and_backend": True,
            "invalid_finish_count": int((~table.valid_finish.astype(bool)).sum()),
            "selection_or_policy_changes": False,
        }
        _write_new(output / "report.json", report)
        _write_new(
            output / "receipt.json",
            {
                "kind": "actual_final_actor_preflight_v1",
                "completed": True,
                "protocol_sha256": protocol_sha,
                "case_rows": len(rows),
                "loaded_actor_names": list(policies),
                "files_sha256": {
                    name: _sha(output / name)
                    for name in (
                        "protocol.json",
                        "report.json",
                        "cases.parquet",
                        "cases.jsonl",
                    )
                },
            },
        )
        return report
    except BaseException as error:
        _write_new(
            output / "failure.json",
            {
                "protocol_sha256": protocol_sha,
                "phase": phase,
                "case_rows": len(rows),
                "error_type": type(error).__name__,
                "error": str(error),
                "reserved_cases_used": False,
            },
        )
        raise


def _verified_preflight(root, directory, old):
    folder = _path(root, directory)
    receipt = _read(folder / "receipt.json")
    names = [a["name"] for a in old["actors"]]
    expected_rows = len(names) * len(old["regimes"]) * PREFLIGHT_COUNT
    if (
        receipt.get("kind") != "actual_final_actor_preflight_v1"
        or receipt.get("completed") is not True
        or receipt.get("case_rows") != expected_rows
        or receipt.get("loaded_actor_names") != names
        or set(receipt.get("files_sha256", {}))
        != {"protocol.json", "report.json", "cases.parquet", "cases.jsonl"}
        or (folder / "failure.json").exists()
    ):
        raise ValueError("Actual actor preflight receipt/coverage differs")
    bindings = {}
    for name, digest in receipt["files_sha256"].items():
        if _sha(folder / name) != digest:
            raise ValueError("Actual actor preflight output changed")
        _bind(root, bindings, folder / name)
    _bind(root, bindings, folder / "receipt.json")
    protocol, report = _read(folder / "protocol.json"), _read(folder / "report.json")
    verified_old, evidence = _failed_v2_inputs(
        ProtocolHandle(root, FAILED_DIRECTORY, FAILED_PROTOCOL_SHA)
    )
    if verified_old != old:
        raise ValueError("Actual preflight prior selection differs")
    expected_bindings = _preflight_bindings(root, old, evidence)
    expected_sources = {
        name: _sha(root / "src/pitwall_bench" / name) for name in SOURCE_NAMES
    }
    if (
        protocol.get("bindings") != expected_bindings
        or protocol.get("source_sha256") != expected_sources
    ):
        raise ValueError("Actual preflight required input/source coverage differs")
    if (
        receipt["protocol_sha256"] != _sha(folder / "protocol.json")
        or report.get("protocol_sha256") != receipt["protocol_sha256"]
        or protocol.get("prior_protocol_sha256") != FAILED_PROTOCOL_SHA
        or protocol.get("prior_directory") != FAILED_DIRECTORY
        or protocol.get("prior_evaluator_source_sha256")
        != old["sources"]["final_strategy_evaluation.py"]
        or protocol.get("actors") != old["actors"]
        or protocol.get("regimes") != old["regimes"]
        or protocol.get("seed_start") != PREFLIGHT_SEED_START
        or protocol.get("count") != PREFLIGHT_COUNT
        or protocol.get("expected_rows") != expected_rows
        or protocol.get("reserved_cases_used") is not False
        or report.get("reserved_cases_used") is not False
        or report.get("all_exact_final_loaders_and_backend") is not True
        or report.get("loaded_actor_names") != names
        or report.get("case_rows") != expected_rows
        or report.get("seed_start") != PREFLIGHT_SEED_START
        or report.get("count") != PREFLIGHT_COUNT
        or report.get("regimes") != old["regimes"]
        or report.get("selection_or_policy_changes") is not False
        or protocol.get("executing_evaluator_source_sha256")
        != _sha(root / "src/pitwall_bench/final_strategy_evaluation.py")
        or protocol.get("runtime") != _runtime()
    ):
        raise ValueError("Actual actor preflight identity/source/runtime differs")
    _validate_preflight_formats(report.get("formats"), old["actors"])
    probe = {
        **old,
        "seed_start": PREFLIGHT_SEED_START,
        "count": PREFLIGHT_COUNT,
        "expected_rows": expected_rows,
        "scenario_definition_id": hashlib.sha256(
            _canonical(_preflight_definition(old)).encode()
        ).hexdigest(),
    }
    identities = pd.read_parquet(
        folder / "cases.parquet",
        columns=["policy", "family", "training_seed", "regime", "seed", "scenario_id"],
    )
    _verify_case_identity_coverage(identities, probe)
    journal_rows = [
        json.loads(line)
        for line in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    journal_identities = pd.DataFrame(journal_rows)[list(identities.columns)]
    _verify_case_identity_coverage(journal_identities, probe)
    keys = ["policy", "regime", "seed"]
    if (
        not identities.sort_values(keys)
        .reset_index(drop=True)
        .equals(
            journal_identities.sort_values(keys)
            .reset_index(drop=True)
            .astype(identities.dtypes.to_dict())
        )
    ):
        raise ValueError("Actual preflight table/journal identity coverage differs")
    for relative, digest in protocol["bindings"].items():
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Actual actor preflight inputs changed")
    for name, digest in protocol["source_sha256"].items():
        if _sha(folder / "source/pitwall_bench" / name) != digest:
            raise ValueError("Actual actor preflight source copy changed")
        _bind(root, bindings, folder / "source/pitwall_bench" / name)
    return receipt, bindings


def prepare_recovery_manifest(handle, preflight_directory, output_directory):
    root = Path(handle.root).resolve()
    old, evidence = _failed_v2_inputs(handle)
    receipt, preflight_bindings = _verified_preflight(root, preflight_directory, old)
    output = _path(root, output_directory)
    if output.exists():
        raise FileExistsError("Recovery preparation must be versioned and exclusive")
    manifest = {
        "kind": "specific_zero_case_format_recovery_v1",
        "failed_directory": handle.directory,
        "failed_protocol_sha256": handle.expected_sha256,
        "independent_zero_audit_sha256": ZERO_AUDIT_SHA,
        "failed_invocation_seconds": 6.30,
        "remaining_final_seconds": REMAINING_FINAL_SECONDS,
        "global_deadline_utc": GLOBAL_DEADLINE_UTC,
        "preflight_directory": preflight_directory,
        "preflight_receipt_sha256": _sha(
            _path(root, preflight_directory) / "receipt.json"
        ),
        "preflight_protocol_sha256": receipt["protocol_sha256"],
        "bindings": {**evidence, **preflight_bindings},
        "original_markers_immutable": True,
        "reserved_retry_authorized": False,
    }
    output.mkdir(parents=True)
    _write_new(output / "manifest.json", manifest)
    return manifest


def _verified_recovery(root, relative, actors=None, scenario_id=None):
    path = _path(root, relative)
    manifest = _read(path)
    if (
        manifest.get("kind") != "specific_zero_case_format_recovery_v1"
        or manifest.get("failed_directory") != FAILED_DIRECTORY
        or manifest.get("failed_protocol_sha256") != FAILED_PROTOCOL_SHA
        or manifest.get("independent_zero_audit_sha256") != ZERO_AUDIT_SHA
        or manifest.get("failed_invocation_seconds") != 6.30
        or manifest.get("remaining_final_seconds") != REMAINING_FINAL_SECONDS
        or manifest.get("global_deadline_utc") != GLOBAL_DEADLINE_UTC
        or manifest.get("original_markers_immutable") is not True
    ):
        raise ValueError(
            "Recovery is not the specific reviewed zero-case format failure"
        )
    old, evidence = _failed_v2_inputs(
        ProtocolHandle(root, FAILED_DIRECTORY, FAILED_PROTOCOL_SHA)
    )
    receipt, preflight_bindings = _verified_preflight(
        root, manifest["preflight_directory"], old
    )
    expected = {**evidence, **preflight_bindings}
    if (
        manifest.get("bindings") != expected
        or manifest.get("preflight_receipt_sha256")
        != _sha(_path(root, manifest["preflight_directory"]) / "receipt.json")
        or manifest.get("preflight_protocol_sha256") != receipt["protocol_sha256"]
    ):
        raise ValueError("Recovery evidence or actual preflight chain differs")
    for relative_path, digest in expected.items():
        if _sha(_path(root, relative_path)) != digest:
            raise ValueError("Recovery original marker/evidence changed")
    if actors is not None:
        keys = (
            "name",
            "family",
            "seed",
            "checkpoint",
            "checkpoint_sha256",
            "inference_rule",
        )
        identity = lambda items: [
            {key: actor.get(key) for key in keys} for actor in items
        ]
        if identity(actors) != identity(old["actors"]):
            raise ValueError(
                "Recovery may not change selected actors or inference rules"
            )
    if scenario_id is not None and scenario_id != old["scenario_definition_id"]:
        raise ValueError("Recovery may not change final scenario definitions")
    return manifest, expected


def execute_final(handle: ProtocolHandle, *, authorize_reserved=False):
    """Run once after review/approval; cache reuse verifies all bindings/markers first."""
    if authorize_reserved is not True:
        raise PermissionError("Explicit reserved-final authorization is required")
    root = Path(handle.root).resolve()
    folder = _path(root, handle.directory)
    plan = verify_protocol(handle)
    receipt_path = folder / "receipt.json"
    if receipt_path.exists():
        _verify_markers(handle, plan)
        return _cached_report(handle, plan, _read(receipt_path))
    if plan.get("global_deadline_utc") and datetime.now(
        timezone.utc
    ) >= datetime.fromisoformat(plan["global_deadline_utc"]):
        raise TimeoutError(
            "Original global deadline passed; no final recovery invocation"
        )
    results = folder / "results"
    markers = _markers(root, folder, plan)
    if results.exists() or any(path.exists() for path, _ in markers):
        raise FileExistsError(
            "Prior final access/partial output exists; no silent resume or second scoring"
        )
    for path, actor in markers:
        _write_new(path, _marker_content(handle, plan, actor))
    results.mkdir()
    torch.set_num_threads(plan["cpu_threads"])
    started = time.monotonic()
    rows, runtimes = [], {}
    phase = {"regime": None, "policy": None}
    journal = results / "cases.jsonl"
    try:
        with (
            threadpool_limits(limits=plan["cpu_threads"]),
            journal.open("x", encoding="utf-8") as stream,
        ):
            policies = {
                actor["name"]: _load_actor(root, actor, plan["race_config"])
                for actor in plan["actors"]
            }
            config = multistop.multi_config_from_mapping(plan["race_config"])
            for regime in plan["regimes"]:
                for actor in plan["actors"]:
                    phase = {"regime": regime, "policy": actor["name"]}
                    if time.monotonic() - started >= plan["max_seconds"] or (
                        plan.get("global_deadline_utc")
                        and datetime.now(timezone.utc)
                        >= datetime.fromisoformat(plan["global_deadline_utc"])
                    ):
                        raise TimeoutError(
                            "Declared final invocation budget exhausted; no extension"
                        )
                    before = time.perf_counter()
                    cases = rl.evaluate_policy(
                        policies[actor["name"]],
                        config,
                        plan["count"],
                        plan["seed_start"],
                        regime,
                        randomize_config=False,
                    )
                    runtimes[f"{regime}/{actor['name']}"] = time.perf_counter() - before
                    for case in _case_rows(cases, actor, regime, plan):
                        normalized = json.loads(
                            json.dumps(case, default=_json_default, allow_nan=False)
                        )
                        rows.append(normalized)
                        stream.write(json.dumps(normalized, allow_nan=False) + "\n")
                    stream.flush()
                    print(
                        json.dumps(
                            {
                                **phase,
                                "completed_case_rows": len(rows),
                                "expected_rows": plan["expected_rows"],
                                "elapsed_seconds": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )
                    if time.monotonic() - started > plan["max_seconds"] or (
                        plan.get("global_deadline_utc")
                        and datetime.now(timezone.utc)
                        >= datetime.fromisoformat(plan["global_deadline_utc"])
                    ):
                        raise TimeoutError(
                            "Declared final invocation budget exhausted; no extension"
                        )
        summaries = summarize_cases(rows, plan)
        report = {
            "protocol_sha256": handle.expected_sha256,
            "role": plan["role"],
            "scenario_definition_id": plan["scenario_definition_id"],
            "case_rows": len(rows),
            "base_case_count": plan["count"],
            "regimes": plan["regimes"],
            "actors": plan["actors"],
            "failure_policy": plan["failure_policy"],
            "reference": plan["reference"],
            "score_scope": SCORE_SCOPE,
            "fairness": plan["fairness"],
            "uncertainty": plan["uncertainty"],
            "timing_scope": plan["timing"],
            "rollout_wall_seconds": runtimes,
            "elapsed_seconds": time.monotonic() - started,
            **summaries,
        }
        export = pd.DataFrame(rows)
        for name in ("pit_plan", "oracle_plan"):
            export[name + "_json"] = export[name].map(_canonical)
            export = export.drop(columns=name)
        export.to_parquet(results / "cases.parquet", index=False)
        _write_new(results / "report.json", report)
        verify_protocol(handle)
        _verify_markers(handle, plan)
        if _read(results / "report.json") != report:
            raise ValueError("Serialized final report differs")
        files = _canonical_result_files(root, folder, plan)
        receipt = {
            "protocol_sha256": handle.expected_sha256,
            "completed": True,
            "case_rows": len(rows),
            "files_sha256": {relative: _sha(path) for relative, path in files.items()},
        }
        _write_new(receipt_path, receipt)
        return report
    except BaseException as error:
        failure = {
            "protocol_sha256": handle.expected_sha256,
            "phase": phase,
            "completed_chunk_case_rows": len(rows),
            "error_type": type(error).__name__,
            "error": str(error),
            "no_completed_receipt": True,
            "no_silent_resume": True,
        }
        _write_new(results / "failure.json", failure)
        raise


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=[
            "compatibility",
            "prepare",
            "preflight",
            "prepare-recovery",
            "execute",
        ],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--compatibility-proof")
    parser.add_argument("--recovery-manifest")
    parser.add_argument("--preflight-directory")
    parser.add_argument("--prior-directory", default=FAILED_DIRECTORY)
    parser.add_argument("--expected-protocol-sha256")
    parser.add_argument("--authorize-reserved-final", action="store_true")
    args = parser.parse_args()
    if args.operation == "compatibility":
        print(
            json.dumps(
                prepare_legacy_compatibility(args.root, args.root / args.directory),
                indent=2,
            )
        )
    elif args.operation == "prepare":
        handle = prepare_protocol(
            args.root,
            args.directory,
            args.compatibility_proof,
            recovery_manifest=args.recovery_manifest,
        )
        print(
            json.dumps(
                {
                    "directory": handle.directory,
                    "protocol_sha256": handle.expected_sha256,
                }
            )
        )
    elif args.operation in {"preflight", "prepare-recovery"}:
        if not args.expected_protocol_sha256:
            parser.error(
                "An independently retained prior --expected-protocol-sha256 is required"
            )
        handle = ProtocolHandle(
            args.root, args.prior_directory, args.expected_protocol_sha256
        )
        if args.operation == "preflight":
            print(json.dumps(preflight_actual_actors(handle, args.directory), indent=2))
        else:
            if not args.preflight_directory:
                parser.error("--preflight-directory is required")
            print(
                json.dumps(
                    prepare_recovery_manifest(
                        handle, args.preflight_directory, args.directory
                    ),
                    indent=2,
                )
            )
    else:
        if not args.expected_protocol_sha256:
            parser.error(
                "An independently retained --expected-protocol-sha256 is required"
            )
        handle = ProtocolHandle(
            args.root, args.directory, args.expected_protocol_sha256
        )
        print(
            json.dumps(
                execute_final(handle, authorize_reserved=args.authorize_reserved_final),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
