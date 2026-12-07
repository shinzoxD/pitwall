"""Durable, serial experiment campaigns with immutable inputs and locked tests.

The controller launches real Python workers, records PID creation identities,
adopts surviving workers after a controller interruption, and never starts a
second copy of a live trial. Queue exhaustion is terminal: time is not padded.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def process_identity(pid: int) -> str | None:
    """Return a live process creation identity, protecting against PID reuse."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME))
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value != 259:
                return None
            creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel_time), ctypes.byref(user_time)):
                return None
            return str((creation.dwHighDateTime << 32) | creation.dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            # Command names may contain spaces; start time is field22.
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if fields[0] == "Z":
                return None
            return fields[19]
        return str(pid)
    except (OSError, ValueError, IndexError):
        return None


def is_same_process(pid: int | None, identity: str | None) -> bool:
    return bool(pid and identity and process_identity(int(pid)) == identity)


def terminate_owned_worker(pid: int, identity: str, process: subprocess.Popen | None = None) -> None:
    """Terminate only the verified worker identity, including its child tree."""
    if not is_same_process(pid, identity):
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        import signal
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    if process is not None:
        process.wait(timeout=20)


@contextlib.contextmanager
def campaign_lock(directory: Path):
    lock = directory / "controller.lock"
    token = uuid.uuid4().hex
    payload = {"pid": os.getpid(), "identity": process_identity(os.getpid()), "token": token, "created_at": utc_now()}
    for _ in range(2):
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            break
        except FileExistsError:
            existing = read_json(lock)
            if is_same_process(existing.get("pid"), existing.get("identity")):
                raise RuntimeError(f"Campaign controller already live: PID {existing['pid']}")
            lock.unlink()  # Exact, verified stale task-owned lock file.
    else:
        raise RuntimeError("Could not acquire campaign lock")
    try:
        yield payload
    finally:
        if lock.exists() and read_json(lock).get("token") == token:
            lock.unlink()


def snapshot_source(directory: Path) -> dict:
    source = Path(__file__).resolve().parent
    files = sorted(source.glob("*.py"))
    hashes = {path.name: sha256(path) for path in files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    relative = f"snapshots/source-{fingerprint[:16]}"
    destination = directory / relative / "pitwall_bench"
    destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = destination / path.name
        if target.exists() and sha256(target) != hashes[path.name]:
            raise ValueError("Existing source snapshot changed")
        if not target.exists():
            shutil.copy2(path, target)
        if sha256(target) != hashes[path.name]:
            raise ValueError(f"Source changed during snapshot copy: {path.name}; retry after edits settle")
    write_json(directory / relative / "source_manifest.json", {"sha256": fingerprint, "files": hashes})
    return {"path": relative, "sha256": fingerprint, "files": hashes}


def default_tasks() -> list[dict]:
    tasks = [{"id": "calibration", "kind": "calibration", "config": {}, "max_seconds": 600}]
    for profile in ("standard", "thorough"):
        for seed in (17, 42, 73):
            tasks.append({"id": f"forecast-{profile}-s{seed}", "kind": "forecast",
                          "config": {"seed": seed, "profile": profile}, "max_seconds": 1800})
    for width in (64, 128, 256):
        for loss in ("huber", "mae"):
            for seed in (17, 42, 73):
                tasks.append({"id": f"neural-w{width}-{loss}-s{seed}", "kind": "neural",
                    "config": {"seed": seed, "width": width, "loss": loss, "epochs": 500,
                               "patience": 45, "device": "auto"}, "max_seconds": 1800})
    for hidden in (128, 256):
        for learning_rate in (.0001, .0003, .001):
            slug = str(learning_rate).replace(".", "p")
            tasks.append({"id": f"rl-screen-h{hidden}-lr{slug}-s17", "kind": "rl",
                "group": "rl_screen", "depends_on": ["calibration"], "max_seconds": 1800,
                "config": {"seed": 17, "hidden": hidden, "learning_rate": learning_rate,
                    "n_step": 1,
                    "total_steps": 1_200_000, "epsilon_decay_steps": 500_000,
                    "min_training_steps": 400_000, "early_stop_patience": 8,
                    "validation_count": 96, "device": "auto"}})
    for seed in (42, 73):
        tasks.append({"id": f"rl-selected-replicate-s{seed}", "kind": "rl_selected",
            "depends_on": [task["id"] for task in tasks if task.get("group") == "rl_screen"],
            "selection_group": "rl_screen", "max_seconds": 5400,
            "config": {"seed": seed, "total_steps": 2_400_000, "epsilon_decay_steps": 700_000,
                       "min_training_steps": 600_000, "early_stop_patience": 10}})
    return tasks


def validate_task(task: dict) -> None:
    if not task.get("id") or not task["id"][0].isalnum() or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for character in task["id"]):
        raise ValueError("Task id must be a simple ASCII identifier")
    if task.get("kind") not in {"forecast", "neural", "calibration", "rl", "rl_selected", "command"}:
        raise ValueError("Unknown campaign task kind")
    if task.get("kind") == "command" and (not isinstance(task.get("python_args"), list) or
                                           not all(isinstance(item, str) for item in task["python_args"])):
        raise ValueError("Custom command requires a Python argument array; shell strings are not allowed")
    if task.get("config", {}).get("evaluate_test"):
        raise ValueError("Campaign test set must remain locked")
    if float(task.get("max_seconds", 1800)) <= 0:
        raise ValueError("Task time budget must be positive")
    attempts = task.get("max_attempts", 4)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("Task max_attempts must be a positive integer")


def initialize_campaign(data_path: str | Path, directory: str | Path,
                        hours: float = 8.0, tasks: list[dict] | None = None,
                        run_plan: str | Path | None = None) -> dict:
    data_path, directory = Path(data_path).resolve(), Path(directory).resolve()
    if hours <= 0:
        raise ValueError("Campaign hours must be positive")
    if (directory / "campaign.json").exists():
        raise FileExistsError("Campaign exists; resume it or choose a new directory")
    complete = read_json(data_path.parent / "download_complete.json")
    digest = sha256(data_path)
    if not complete.get("terminal") or not complete.get("all_selected_sessions_succeeded") or complete.get("dataset_sha256") != digest:
        raise ValueError("Campaign requires a completed, fully successful dataset with matching SHA256")
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "snapshots" / "laps.parquet"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_path, snapshot)
    shutil.copy2(data_path.parent / "download_complete.json", snapshot.parent / "download_complete.json")
    source = snapshot_source(directory)
    planned = default_tasks() if tasks is None else tasks
    if len({task["id"] for task in planned}) != len(planned):
        raise ValueError("Duplicate task ids")
    for task in planned:
        validate_task(task)
        task.setdefault("source_snapshot", source)
    manifest = {"campaign_id": uuid.uuid4().hex, "created_at": utc_now(), "budget_seconds": hours * 3600,
        "dataset_snapshot": "snapshots/laps.parquet", "dataset_sha256": digest,
        "dataset_provenance": complete, "source_snapshot": source, "tasks": planned,
        "selection": "validation only; final test remains locked throughout this campaign",
        "resource_policy": "one worker at a time; no external API charges; default at most4 CPU threads",
        "time_policy": "monotonic deadline within each controller invocation, bounded by original UTC deadline across resumes; no padding when queue exhausted"}
    if run_plan is not None:
        plan = read_json(Path(run_plan))
        anchor, deadline = plan["campaign_anchor_utc"], plan["deadline_utc"]
        if datetime.fromisoformat(deadline).timestamp() <= datetime.fromisoformat(anchor).timestamp():
            raise ValueError("Run-plan deadline must follow its original anchor")
        manifest["original_run_plan"] = plan
        manifest["anchor_utc"], manifest["deadline_utc"] = anchor, deadline
    write_json(directory / "campaign.json", manifest)
    write_json(directory / "status.json", {"campaign_id": manifest["campaign_id"], "phase": "initialized",
        "created_at": utc_now(), "started_at": manifest.get("anchor_utc"), "deadline_utc": manifest.get("deadline_utc"),
        "active_seconds": 0.0, "tasks": [{**task, "status": "pending", "attempts": 0} for task in planned]})
    return manifest


def enqueue_tasks(directory: str | Path, tasks: list[dict], refresh_source: bool = False) -> Path:
    directory = Path(directory).resolve()
    manifest = read_json(directory / "campaign.json")
    source = snapshot_source(directory) if refresh_source else manifest["source_snapshot"]
    for task in tasks:
        validate_task(task)
        task.setdefault("source_snapshot", source)
        if task.get("race_config_path"):
            task["race_config_override"] = freeze_race_config(directory, Path(task["race_config_path"]),
                task.get("scenario_family", "explicit_override"), task.get("race_config_provenance", {}))
            task.pop("race_config_path")
    destination = directory / "inbox" / f"{uuid.uuid4().hex}.json"
    write_json(destination, {"enqueued_at": utc_now(), "tasks": tasks})
    return destination


def freeze_race_config(directory: Path, source: Path, family: str, provenance: dict) -> dict:
    """Copy a per-family configuration into a content-addressed frozen file."""
    if not family or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for character in family):
        raise ValueError("Scenario family must be a simple identifier")
    parameters = read_json(source)
    if not isinstance(parameters, dict):
        raise ValueError("Race configuration must be a JSON object")
    digest = sha256(source)
    relative = f"snapshots/scenarios/{family}-{digest[:16]}.json"
    destination = directory / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) != digest:
        raise ValueError("Frozen scenario configuration changed")
    if not destination.exists():
        shutil.copy2(source, destination)
    if sha256(destination) != digest:
        raise ValueError("Scenario configuration changed during snapshot copy")
    ledger = {"family": family, "configuration_sha256": digest, "source_path": str(source.resolve()),
              "frozen_at": utc_now(), "provenance": provenance}
    ledger_path = destination.with_suffix(".provenance.json")
    if not ledger_path.exists():
        write_json(ledger_path, ledger)
    return {"path": relative, "sha256": digest, "family": family,
            "provenance_path": str(ledger_path.relative_to(directory)).replace("\\", "/"),
            "provenance_sha256": sha256(ledger_path)}


def load_race_config(spec: dict) -> tuple[dict, dict]:
    override = spec.get("race_config_override")
    if override:
        campaign = Path(spec["output"]).resolve().parents[1]
        path = (campaign / override["path"]).resolve()
        ledger = (campaign / override["provenance_path"]).resolve()
        if not path.is_relative_to(campaign) or not ledger.is_relative_to(campaign):
            raise ValueError("Frozen scenario path escapes campaign")
        if sha256(path) != override["sha256"] or sha256(ledger) != override["provenance_sha256"]:
            raise ValueError("Frozen scenario config/provenance fingerprint mismatch")
        return read_json(path), {**override, "ledger": read_json(ledger)}
    path = Path(spec["race_config"])
    return read_json(path), {"family": "training_calibration_default", "path": str(path), "sha256": sha256(path)}


def freeze_initial_checkpoint(spec: dict, scenario_provenance: dict) -> tuple[str | None, dict | None]:
    reference = spec.get("initial_checkpoint_from")
    if not reference:
        return None, None
    donor = reference["task_id"]
    if not donor or not donor[0].isalnum() or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for character in donor):
        raise ValueError("Invalid checkpoint donor task identifier")
    output = Path(spec["output"]).resolve()
    campaign = output.parents[1]
    state = read_json(campaign / "status.json")
    donor_state = next((task for task in state["tasks"] if task["id"] == donor), None)
    if not donor_state or donor_state["status"] != "completed":
        raise ValueError("Warm-start donor must be a completed campaign task")
    donor_directory = campaign / "runs" / donor
    result_path = donor_directory / "result.json"
    result = read_json(result_path)
    filename = reference.get("filename", "best.pt")
    if Path(filename).name != filename or filename not in {"best.pt", "pace_net.pt"}:
        raise ValueError("Warm-start checkpoint must be an explicitly supported artifact filename")
    source = donor_directory / filename
    digest = result.get("artifact_sha256", {}).get(filename)
    if not digest or sha256(source) != digest:
        raise ValueError("Produced donor checkpoint fingerprint missing or changed")
    donor_scenario = result.get("report", {}).get("campaign_scenario_provenance", {})
    if donor_scenario.get("sha256") != scenario_provenance.get("sha256"):
        raise ValueError("Warm-start scenario family/config must match its declared donor")
    destination = output / f"initial-{digest[:16]}.pt"
    if not destination.exists():
        shutil.copy2(source, destination)
    if sha256(destination) != digest:
        raise ValueError("Frozen initial checkpoint fingerprint changed")
    ledger = {"donor_task_id": donor, "donor_result_sha256": sha256(result_path),
              "checkpoint_sha256": digest, "frozen_path": str(destination),
              "donor_source_sha256": result["source_sha256"], "scenario_sha256": scenario_provenance.get("sha256")}
    ledger_path = output / "initial_checkpoint_manifest.json"
    if ledger_path.exists() and read_json(ledger_path) != ledger:
        raise ValueError("Warm-start donor changed since the first attempt")
    write_json(ledger_path, ledger)
    return str(destination), ledger


def _consume_inbox(directory: Path, state: dict) -> None:
    existing = {task["id"] for task in state["tasks"]}
    # Re-read processed envelopes too: a controller can stop after moving an
    # envelope but before committing status.json. Task-id deduplication makes
    # replay of these durable envelopes safe and prevents losing queued work.
    envelopes = sorted((directory / "inbox").glob("*.json")) + sorted((directory / "inbox" / "processed").glob("*.json"))
    for path in envelopes:
        payload = read_json(path)
        for task in payload["tasks"]:
            validate_task(task)
            if task["id"] not in existing:
                state["tasks"].append({**task, "status": "pending", "attempts": 0})
                existing.add(task["id"])
        processed = directory / "inbox" / "processed" / path.name
        processed.parent.mkdir(parents=True, exist_ok=True)
        if path != processed:
            path.replace(processed)


def _nested(mapping: dict, key: str) -> Any:
    for part in key.split("."):
        mapping = mapping[part]
    return mapping


def _select_config(task: dict, tasks: list[dict]) -> dict:
    config = dict(task.get("config", {}))
    if task["kind"] != "rl_selected":
        return config
    candidates = [candidate for candidate in tasks if candidate.get("group") == task["selection_group"]
                  and candidate["status"] == "completed" and candidate.get("score") is not None]
    if not candidates:
        raise ValueError("No completed validation-scored screening run available")
    selected = min(candidates, key=lambda candidate: (candidate["score"], candidate["id"]))
    config = {**selected.get("resolved_config", selected.get("config", {})), **config}
    task["selected_from"] = selected["id"]
    task["selection_score"] = selected["score"]
    return config


def _resource_check(directory: Path, task: dict) -> dict:
    free = shutil.disk_usage(directory).free
    if free < 3 * 1024 ** 3:
        raise RuntimeError("Less than3 GiB free disk; campaign stopped before allocating more artifacts")
    report = {"free_disk_bytes": free}
    if task["kind"] in {"neural", "rl", "rl_selected"}:
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=10, creationflags=flags)
            if result.returncode == 0:
                memory, temperature = map(int, result.stdout.strip().splitlines()[0].split(","))
                report.update(gpu_free_mib=memory, gpu_temperature_c=temperature)
                if memory < 1024 or temperature >= 87:
                    raise RuntimeError("GPU resource guard: less than1 GiB free VRAM or temperature at least87C")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            report["gpu"] = "unavailable; worker device policy applies"
    return report


def _validate_snapshot(directory: Path, manifest: dict, source: dict) -> None:
    if sha256(directory / manifest["dataset_snapshot"]) != manifest["dataset_sha256"]:
        raise ValueError("Immutable campaign dataset changed")
    root = directory / source["path"] / "pitwall_bench"
    for name, digest in source["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Immutable campaign source changed: {name}")


def run_worker(spec_path: str | Path) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = read_json(spec_path)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    try:
        data_path = Path(spec["data"])
        if sha256(data_path) != spec["dataset_sha256"]:
            raise ValueError("Worker dataset fingerprint mismatch")
        kind, config = spec["kind"], spec.get("config", {})
        checkpointed = False
        if kind == "forecast":
            from .forecast import train_forecasters
            report = train_forecasters(data_path, output, seed=config["seed"], profile=config["profile"], evaluate_test=False)
            score = report["validation"]["mae_s"]
        elif kind == "neural":
            import dataclasses
            import inspect
            from .neural import NeuralConfig, train_neural
            accepted = {field.name for field in dataclasses.fields(NeuralConfig)}
            supplied = {key: value for key, value in config.items() if key in accepted}
            if "max_seconds" in accepted:
                supplied["max_seconds"] = spec["max_seconds"]
            extra = {"max_seconds": spec["max_seconds"]} if "max_seconds" in inspect.signature(train_neural).parameters else {}
            report = train_neural(data_path, output, NeuralConfig(**supplied), resume=(output / "latest.pt").exists(), **extra)
            score = report.get("validation", {}).get("mae_s", report.get("best_validation_mae_s"))
            checkpointed = report.get("stop_reason") == "wall_time_budget" or report.get("status") == "walltime_checkpointed"
        elif kind == "calibration":
            from .calibration import fit_simulator_priors
            report = fit_simulator_priors(data_path, output)
            score = None
        elif kind in {"rl", "rl_selected"}:
            from .rl import TrainConfig, train
            from .sim import config_from_mapping
            parameters, scenario_provenance = load_race_config(spec)
            if config.get("task", "single_stop") == "traffic":
                from .traffic import traffic_config_from_mapping
                race = traffic_config_from_mapping(parameters)
            elif config.get("task", "single_stop") == "multi_stop":
                from .multistop import multi_config_from_mapping
                race = multi_config_from_mapping(parameters)
            else:
                race = config_from_mapping(parameters)
            supplied = {**config, "max_seconds": spec["max_seconds"]}
            initial_checkpoint, initial_provenance = freeze_initial_checkpoint(spec, scenario_provenance)
            if initial_checkpoint is not None:
                supplied["initial_checkpoint"] = initial_checkpoint
            report = train(output, TrainConfig(**supplied), race, str(output / "latest.pt") if (output / "latest.pt").exists() else None)
            report["campaign_scenario_provenance"] = scenario_provenance
            if initial_provenance:
                report["campaign_initial_checkpoint_provenance"] = initial_provenance
            score = report.get("best_validation_score", report.get("best_validation_regret_s"))
            if score is None:
                raise ValueError("Strategy worker did not return a declared validation objective")
            checkpointed = report.get("stop_reason") == "wall_time_budget"
        elif kind == "command":
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            environment = os.environ.copy()
            environment.update(PITWALL_RUN_DIR=str(output), PITWALL_DATA=str(data_path), PITWALL_MAX_SECONDS=str(spec["max_seconds"]))
            replacements = {"{run_dir}": str(output), "{data_path}": str(data_path), "{max_seconds}": str(spec["max_seconds"])}
            scenario_provenance = None
            if spec.get("race_config_override"):
                _, scenario_provenance = load_race_config(spec)
                race_path = output.resolve().parents[1] / spec["race_config_override"]["path"]
                replacements["{race_config}"] = str(race_path)
                environment["PITWALL_RACE_CONFIG"] = str(race_path)
            elif spec.get("race_config"):
                replacements["{race_config}"] = str(spec["race_config"])
            arguments = list(spec["python_args"])
            if (output / "latest.pt").exists():
                arguments.extend(spec.get("resume_args", []))
            for position, argument in enumerate(arguments):
                for token, value in replacements.items():
                    argument = argument.replace(token, value)
                arguments[position] = argument
            completed = subprocess.run([sys.executable, *arguments], cwd=output, env=environment, creationflags=flags)
            if completed.returncode:
                raise RuntimeError(f"Custom worker returned{completed.returncode}")
            report = read_json(output / spec.get("result_file", "report.json"))
            score = _nested(report, spec["score_key"]) if spec.get("score_key") else None
            checkpointed = report.get("stop_reason") in {"wall_time_budget", "walltime_checkpointed"}
            if scenario_provenance:
                report["campaign_scenario_provenance"] = scenario_provenance
        else:
            raise ValueError(f"Unknown task kind{kind}")
        if (output / "test_evaluation.json").exists() or (output / "test_predictions.parquet").exists():
            raise ValueError("A campaign worker accessed the locked test evaluation route")
        result = {"task_id": spec["task_id"], "attempt_id": spec["attempt_id"], "kind": kind,
            "status": "checkpointed" if checkpointed else "completed", "score": score,
            "started_at": started, "finished_at": utc_now(), "dataset_sha256": spec["dataset_sha256"],
            "source_sha256": spec["source_sha256"], "test_status": "locked; not evaluated", "report": report,
            "artifact_sha256": {name: sha256(output / name) for name in ("best.pt", "pace_net.pt", "pace_bundle.joblib")
                                if (output / name).exists()}}
        write_json(output / "result.json", result)
        return result
    except BaseException as error:
        write_json(output / "worker_error.json", {"attempt_id": spec["attempt_id"], "timestamp": utc_now(),
            "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        raise


def run_campaign(directory: str | Path, poll_seconds: float = 5.0) -> dict:
    directory = Path(directory).resolve()
    manifest = read_json(directory / "campaign.json")
    if not .01 <= poll_seconds <= 30:
        raise ValueError("Heartbeat interval must be between .01 and30 seconds")
    with campaign_lock(directory) as owner:
        state = read_json(directory / "status.json")
        if state.get("started_at") is None:
            state["started_at"] = utc_now()
            state["deadline_utc"] = datetime.fromtimestamp(time.time() + manifest["budget_seconds"], timezone.utc).isoformat()
        wall_remaining = datetime.fromisoformat(state["deadline_utc"]).timestamp() - time.time()
        remaining = min(manifest["budget_seconds"] - state.get("active_seconds", 0.), wall_remaining)
        monotonic_deadline = time.monotonic() + max(0., remaining)
        last_tick = time.monotonic()
        state.update(controller_pid=owner["pid"], controller_identity=owner["identity"], phase="running")
        process, stream = None, None
        active = next((task for task in state["tasks"] if task["status"] == "running"), None)
        if active and active.get("pid") and not active.get("process_identity"):
            raise RuntimeError("Cannot prove identity of recorded running worker; inspect its PID before resuming")
        if active and is_same_process(active.get("pid"), active.get("process_identity")):
            print(json.dumps({"event": "adopt_live_worker", "task": active["id"], "pid": active["pid"]}), flush=True)
        while True:
            now = time.monotonic()
            state["active_seconds"] = state.get("active_seconds", 0.) + max(0., now - last_tick)
            last_tick = now
            state.update(heartbeat_at=utc_now(), remaining_seconds=max(0., monotonic_deadline - now))
            _consume_inbox(directory, state)
            if active:
                alive = process.poll() is None if process is not None else is_same_process(active.get("pid"), active.get("process_identity"))
                if alive and active.get("hard_deadline_utc") and time.time() >= datetime.fromisoformat(active["hard_deadline_utc"]).timestamp():
                    terminate_owned_worker(active["pid"], active["process_identity"], process)
                    active["interruption"] = "trial native budget plus30second checkpoint grace exceeded"
                    alive = False
                if not alive:
                    output = directory / "runs" / active["id"]
                    result_path = output / "result.json"
                    result = read_json(result_path) if result_path.exists() else {}
                    if result.get("attempt_id") == active.get("attempt_id"):
                        active.update(status=result["status"], score=result.get("score"), finished_at=result["finished_at"])
                    elif (output / "latest.pt").exists() and active["kind"] in {"neural", "rl", "rl_selected"}:
                        active.update(status="checkpointed", finished_at=utc_now(), interruption="worker exited without final result; checkpoint retained")
                    else:
                        active.update(status="failed", finished_at=utc_now(), error="worker exited without a matching completed result")
                    if stream:
                        stream.close()
                    print(json.dumps({"event": "task_terminal", "task": active["id"], "status": active["status"], "score": active.get("score")}), flush=True)
                    active, process, stream = None, None, None
            if now >= monotonic_deadline:
                if active:
                    state["phase"] = "deadline_waiting_for_checkpoint"
                    write_json(directory / "status.json", state)
                    # Workers receive an earlier native wall-time budget. Give a
                    # bounded grace period for validation and checkpoint writes.
                    grace = time.monotonic() + 30
                    while is_same_process(active.get("pid"), active.get("process_identity")) and time.monotonic() < grace:
                        time.sleep(min(poll_seconds, max(.01, grace - time.monotonic())))
                    if is_same_process(active.get("pid"), active.get("process_identity")):
                        terminate_owned_worker(active["pid"], active["process_identity"], process)
                    output = directory / "runs" / active["id"]
                    result = read_json(output / "result.json") if (output / "result.json").exists() else {}
                    active.update(status=result.get("status", "checkpointed" if (output / "latest.pt").exists() else "interrupted"),
                                  score=result.get("score"), finished_at=utc_now())
                    if stream:
                        stream.close()
                state["phase"] = "budget_exhausted"
                break
            if active is None:
                task_map = {task["id"]: task for task in state["tasks"]}
                runnable = [task for task in state["tasks"] if task["status"] in {"pending", "checkpointed"}
                    and task.get("attempts", 0) < task.get("max_attempts", 4) and all(task_map.get(dependency, {}).get("status") in
                    ({"completed", "failed"} if task["kind"] == "rl_selected" else {"completed"})
                    for dependency in task.get("depends_on", []))]
                if not runnable:
                    unfinished = any(task["status"] in {"pending", "checkpointed", "running"} for task in state["tasks"])
                    state["phase"] = "queue_blocked" if unfinished else "queue_exhausted"
                    break
                active = runnable[0]
                try:
                    config = _select_config(active, state["tasks"])
                    _validate_snapshot(directory, manifest, active["source_snapshot"])
                    resources = _resource_check(directory, active)
                except Exception as error:
                    state.update(phase="resource_or_input_blocked", blocked_reason=str(error))
                    active = None
                    break
                remaining = max(0., monotonic_deadline - time.monotonic())
                if remaining < 30:
                    state["phase"] = "budget_exhausted"
                    active = None
                    break
                output = directory / "runs" / active["id"]
                output.mkdir(parents=True, exist_ok=True)
                attempt_id = uuid.uuid4().hex
                worker_seconds = max(1., min(float(active.get("max_seconds", 1800)), remaining - 20))
                spec = {**active, "task_id": active["id"], "attempt_id": attempt_id,
                    "kind": "rl" if active["kind"] == "rl_selected" else active["kind"], "config": config,
                    "output": str(output), "data": str(directory / manifest["dataset_snapshot"]),
                    "dataset_sha256": manifest["dataset_sha256"], "source_sha256": active["source_snapshot"]["sha256"],
                    "race_config": str(directory / "runs" / "calibration" / "race_config.json"), "max_seconds": worker_seconds}
                write_json(output / "run_spec.json", spec)
                environment = os.environ.copy()
                source_root = str(directory / active["source_snapshot"]["path"])
                environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    environment[key] = "4"
                environment["PYTHONUNBUFFERED"] = "1"
                flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                stream = (output / "stdout.log").open("ab", buffering=0)
                process = subprocess.Popen([sys.executable, "-m", "pitwall_bench.campaign", "worker", "--spec", str(output / "run_spec.json")],
                    cwd=directory, env=environment, stdout=stream, stderr=subprocess.STDOUT, creationflags=flags,
                    start_new_session=os.name != "nt")
                active.update(status="running", attempts=active.get("attempts", 0) + 1, attempt_id=attempt_id,
                    pid=process.pid, process_identity=process_identity(process.pid), started_at=utc_now(),
                    hard_deadline_utc=datetime.fromtimestamp(time.time() + worker_seconds + 30, timezone.utc).isoformat(),
                    resolved_config=config, resource_snapshot=resources)
                print(json.dumps({"event": "task_started", "task": active["id"], "pid": process.pid, "max_seconds": worker_seconds}), flush=True)
            state["active_task"] = active["id"] if active else None
            write_json(directory / "status.json", state)
            time.sleep(min(poll_seconds, max(.01, monotonic_deadline - time.monotonic())))
        state.update(heartbeat_at=utc_now(), active_task=None, finished_at=utc_now())
        write_json(directory / "status.json", state)
        rankings = [{"task": task["id"], "kind": task["kind"], "score": task.get("score"), "config": task.get("resolved_config", task.get("config"))}
                    for task in state["tasks"] if task["status"] == "completed" and task.get("score") is not None]
        write_json(directory / "validation_rankings.json", {"test_status": "locked; not evaluated", "runs": rankings})
        print(json.dumps({"event": "campaign_terminal", "phase": state["phase"], "completed": sum(task["status"] == "completed" for task in state["tasks"])}), flush=True)
        return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("init")
    create.add_argument("--data", type=Path, required=True)
    create.add_argument("--campaign", type=Path, required=True)
    create.add_argument("--hours", type=float, default=8.)
    create.add_argument("--run-plan", type=Path, help="Use the original fixed UTC anchor/deadline; never reset it on resume")
    create.add_argument("--core-only", action="store_true", help="Queue calibration/tabular/neural work; enqueue strategy experiments after simulator review")
    run = commands.add_parser("run")
    run.add_argument("--campaign", type=Path, required=True)
    run.add_argument("--poll-seconds", type=float, default=5.)
    worker = commands.add_parser("worker")
    worker.add_argument("--spec", type=Path, required=True)
    enqueue = commands.add_parser("enqueue")
    enqueue.add_argument("--campaign", type=Path, required=True)
    enqueue.add_argument("--tasks", type=Path, required=True)
    enqueue.add_argument("--refresh-source", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        tasks = [task for task in default_tasks() if task["kind"] not in {"rl", "rl_selected"}] if args.core_only else None
        result = initialize_campaign(args.data, args.campaign, args.hours, tasks=tasks, run_plan=args.run_plan)
        print(json.dumps({"campaign_id": result["campaign_id"], "tasks": len(result["tasks"]), "dataset_sha256": result["dataset_sha256"]}), flush=True)
    elif args.command == "run":
        run_campaign(args.campaign, args.poll_seconds)
    elif args.command == "worker":
        run_worker(args.spec)
    elif args.command == "enqueue":
        payload = json.loads(args.tasks.read_text(encoding="utf-8"))
        print(enqueue_tasks(args.campaign, payload if isinstance(payload, list) else payload["tasks"], args.refresh_source))
    elif args.command == "status":
        print(json.dumps(read_json(args.campaign / "status.json"), indent=2))


if __name__ == "__main__":
    main()
