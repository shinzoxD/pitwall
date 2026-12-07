"""Read-only inventory of completed research artifacts and their evidence.

Only JSON and trusted project files are read. Models are never deserialized,
modules from snapshots are never imported, and no network requests are made.
Checksums establish byte identity relative to producer declarations, not model
quality, causal validity, safe deserialization or production readiness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


REPORT_NAMES = ("metrics.json", "training_summary.json", "results.json")
TERMINAL = {"completed", "complete", "finished"}
HASH_SIZE = 1024 * 1024


def _json(path: Path) -> dict:
    before = path.stat()
    if before.st_size > 16 * HASH_SIZE:
        raise ValueError("JSON report exceeds inventory size limit")
    value = json.loads(path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("JSON report changed while reading")
    return value


def _hash_file(path: Path) -> str:
    """Stream bytes and reject files changed during reading."""
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(HASH_SIZE), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("File changed while hashing")
    return digest.hexdigest()


def _pid_live(pid: int, expected: str | None = None) -> bool:
    """Read process state; never signal or terminate Windows processes."""
    if not isinstance(pid, int) or pid <= 0:
        return False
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
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied is not evidence that a process is absent.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            if code.value != 259:
                return False
            if expected is None:
                return True
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *[ctypes.byref(value) for value in times]):
                return True
            creation = str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
            return creation == str(expected)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            fields = stat.read_text().rsplit(")", 1)[1].split()
            return fields[0] != "Z" and (expected is None or fields[19] == str(expected))
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@dataclass(frozen=True)
class Adapter:
    name: str
    task: str
    model_file: str
    semantics: str


def _adapter(report: dict) -> Adapter | None:
    kind = report.get("kind", "")
    if kind == "native_catboost_pace":
        return Adapter("point_catboost", "point_clean_pace", "point_model.cbm",
            "Native categorical residual point model; conditional retrospectively clean dry green non-pit pace; validation selects trees/candidate/reference; no intervals")
    if report.get("artifact_type") == "latency_augmented_point_v1":
        return Adapter("latency_point", "point_pace_lap_publication_delay", "point_bundle.joblib",
            "Equal-delay validation on common-supported original clean laps; only lap-result publication delayed, not measured whole-feed latency; no intervals or causal pit effects")
    if report.get("hazard_source_sha256"):
        return Adapter("hazard", "sc_vsc_hazard", "hazard_bundle.joblib",
            "New SC/VSC in next five minutes, conditional on eligible running race-minute and a fully observed horizon; not exact crash prediction")
    if kind == "direct_neural_pace":
        return Adapter("direct_neural", "direct_clean_continuation", "direct_pace_net.pt",
            "Retrospectively clean unchanged-stint numbered-lap continuation; observational, not causal do-stay; separate prefix-summary heads, no coherent trajectory or interval claim")
    if report.get("method_version", "").startswith("direct_clean_continuation"):
        return Adapter("direct_tree", "direct_clean_continuation", "direct_bundle.joblib",
            "Retrospectively clean unchanged-stint numbered-lap continuation; observational, not causal do-stay; separate prefix summaries, no coherent trajectory or interval claim")
    if kind == "neural_pace":
        return Adapter("point_neural", "point_clean_pace", "pace_net.pt",
            "Current numbered lap at lap-start, conditional on retrospectively clean dry green non-pit target")
    if report.get("forecast_source_sha256"):
        return Adapter("point_ensemble" if kind == "portable_point_ensemble" else "point_tree",
            "point_clean_pace", "pace_bundle.joblib",
            "Current numbered clean lap at lap-start; observational archival reconstruction; validation selection is post-selection evidence")
    if "race_config" in report and any(key in report for key in ("train_config", "distill_config", "ppo_config")):
        config = report.get("distill_config", report.get("ppo_config", report.get("train_config", {})))
        task = config.get("task", "single_stop")
        method = "distillation" if "distill_config" in report else ("ppo" if "ppo_config" in report else "dqn")
        return Adapter(f"strategy_{method}", f"strategy_{task}", "best.pt",
            "Synthetic declared simulator physics and causal observations; not empirically validated real-F1 counterfactual superiority")
    return None


class Inventory:
    def __init__(self, root: Path, pid_live: Callable = _pid_live):
        self.root = root.resolve()
        self.pid_live = pid_live
        self.cache: dict[tuple, str] = {}
        self.diagnostics: list[dict] = []
        self.files = self._files(self.root / "artifacts")
        self.campaigns = {}
        self.tasks = {}
        self.sources: dict[tuple[str, str], list[Path]] = defaultdict(list)
        self.datasets: dict[str, list[dict]] = defaultdict(list)
        self.reserved: list[dict] = []
        self.reserved_paths: set[Path] = set()
        self._catalogs()

    def safe(self, value: str | Path, base: Path | None = None) -> Path:
        path = Path(str(value).replace("\\", "/"))
        if "://" in str(value):
            raise ValueError("Remote paths are not read")
        if not path.is_absolute():
            path = (base or self.root) / path
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Path escapes trusted project root")
        return path

    def rel(self, path: Path) -> str:
        return self.safe(path).relative_to(self.root).as_posix()

    def _files(self, parent: Path) -> list[Path]:
        if not parent.is_dir():
            return []
        found = []
        for folder, dirs, names in os.walk(parent, followlinks=False):
            dirs[:] = sorted(name for name in dirs if name not in {"__pycache__", ".git", "raw", "inbox"}
                             and not (Path(folder) / name).is_symlink())
            for name in sorted(names):
                path = Path(folder) / name
                try:
                    self.safe(path)
                except ValueError:
                    continue
                found.append(path)
        return found

    def read(self, path: Path) -> dict:
        return _json(self.safe(path))

    def digest(self, path: Path) -> str:
        path = self.safe(path)
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self.cache:
            self.cache[key] = _hash_file(path)
        return self.cache[key]

    def verify(self, path: Path, expected: str | None = None) -> dict:
        try:
            safe = self.safe(path)
            if safe in self.reserved_paths:
                return {"path": self.rel(safe), "expected_sha256": expected,
                    "status": "declared_reserved_not_read", "reason": "Reserved external observations are metadata-only in this index"}
            actual = self.digest(safe)
            return {"path": self.rel(safe), "sha256": actual, "expected_sha256": expected,
                "status": "computed_unbound" if expected is None else ("verified" if actual == expected else "mismatch")}
        except (OSError, ValueError) as error:
            return {"status": "unavailable", "reason": str(error)}

    def _catalogs(self):
        # Offline reserved rebuilds can have a parquet before a release exists.
        # Their local copy remains reserved even after a rejected draft moves
        # and its historical declaration still points to the original path.
        for path in self.files:
            if path.name == "normalization_plan.json":
                try:
                    if self.read(path).get("role") == "external_temporal_test_reserved":
                        self.reserved_paths.add(self.safe(path.parent / "laps.parquet"))
                except (OSError, ValueError, TypeError) as error:
                    self.diagnostics.append({"path": self.rel(path), "reason": str(error)})
        # Reserved external observations are a separate role, never another
        # training-corpus candidate. Read only their small release declaration:
        # the parquet may still be changing while acquisition is in progress.
        for path in self.files:
            if path.name not in {"external_release.json", "release_draft.json"}:
                continue
            if path.name == "release_draft.json" and (path.parent / "external_release.json").exists():
                continue
            try:
                release = self.read(path)
                if release.get("dataset_role") != "external_temporal_test_reserved":
                    continue
                declared = self.safe(release["normalized_dataset_path"])
                dataset = self.safe(path.parent / "laps.parquet") if path.name == "release_draft.json" else declared
                self.reserved_paths.add(declared)
                self.reserved_paths.add(dataset)
                descriptor = {"release_path": self.rel(path), "release_sha256": self.digest(path),
                    "dataset_role": release["dataset_role"], "normalized_dataset_path": self.rel(dataset),
                    "declared_dataset_sha256": release.get("dataset_sha256"),
                    "qa_passed": release.get("qa_passed") is True,
                    "ready_for_training": False,
                    "ready_for_external_evaluation": release.get("ready_for_external_evaluation") is True,
                    "rejected_draft": (path.parent / "REJECTED.json").exists(),
                    "external_evaluation_requires_frozen_protocol": True,
                    "eligibility_cutoff_utc": release.get("eligibility_cutoff_utc"),
                    "full_selected_catalog_sha256": release.get("full_selected_catalog_sha256"),
                    "verification_scope": "Release metadata only; reserved observation bytes are not opened by the model index"}
                self.reserved.append(descriptor)
                digest = descriptor["declared_dataset_sha256"]
                if isinstance(digest, str) and len(digest) == 64:
                    self.datasets[digest].append({"name": "reserved_external_temporal_test", "reserved_external": True,
                        "development_only": True, "verification": {"status": "declared_reserved_not_read",
                            "path": self.rel(dataset), "expected_sha256": digest}})
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.diagnostics.append({"path": self.rel(path), "reason": str(error)})
        registry = self.root / "artifacts/datasets/registry.json"
        if registry.exists():
            try:
                for name, version in self.read(registry).get("versions", {}).items():
                    if version.get("path"):
                        check = self.verify(self.safe(version["path"]), version.get("sha256"))
                        self.datasets[version.get("sha256", check.get("sha256", "unknown"))].append({"name": name,
                            "development_only": "superseded" in version.get("status", "") or version.get("ready_for_training") is False,
                            "producer_status": version.get("status", "released"), "verification": check})
            except (OSError, ValueError, TypeError) as error:
                self.diagnostics.append({"path": self.rel(registry), "reason": str(error)})
        for path in self.files:
            if path.name == "campaign.json":
                try:
                    metadata = self.read(path)
                    parent = path.parent
                    self.campaigns[parent] = metadata
                    snapshot = self.safe(metadata["dataset_snapshot"], parent)
                    check = self.verify(snapshot, metadata.get("dataset_sha256"))
                    self.datasets[metadata.get("dataset_sha256", check.get("sha256", "unknown"))].append({"name": "campaign_snapshot", "verification": check})
                    status = self.read(parent / "status.json")
                    for task in status.get("tasks", []):
                        self.tasks[parent / "runs" / task["id"]] = task
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self.diagnostics.append({"path": self.rel(path), "reason": str(error)})
        # Only explicitly named lap datasets are cataloged; predictions/labels
        # are not read or re-evaluated. Unknown small development datasets stay
        # distinct instead of inheriting a larger corpus label from a run name.
        candidates = [self.root / "data/laps.parquet", self.root / "data-v2/laps.parquet"]
        candidates += [path for path in self.files if path.name == "laps.parquet" and "datasets" in path.parts]
        for path in candidates:
            if path.exists() and path.resolve() not in self.reserved_paths:
                check = self.verify(path)
                digest = check.get("sha256")
                if digest and not self.datasets[digest]:
                    self.datasets[digest].append({"name": "unregistered_lap_corpus", "development_only": True, "verification": check})
        source_files = [path for path in self.files if path.suffix == ".py" and path.parent.name == "pitwall_bench"]
        source_files += list((self.root / "src/pitwall_bench").glob("*.py"))
        for path in source_files:
            try:
                self.sources[(path.name, self.digest(path))].append(path)
            except (OSError, ValueError):
                pass

    def busy(self, directory: Path, report: dict | None = None) -> str | None:
        task = self.tasks.get(directory)
        campaign = directory.parent.parent
        if task and campaign in self.campaigns:
            # The initial inventory walk can precede a worker transition. Check
            # the controller's atomic status again immediately before hashing.
            status = self.read(campaign / "status.json")
            task = next((item for item in status.get("tasks", []) if item["id"] == directory.name), task)
        if task:
            if task.get("status") not in TERMINAL:
                return f"campaign task is {task.get('status', 'unknown')}; checkpoint not inspected"
            if task.get("pid") and self.pid_live(task["pid"], task.get("process_identity")):
                return "producer PID live or inaccessible for identity verification; checkpoint conservatively not inspected"
        for filename in ("process.json", "pid.json", "worker_process.json", "run_state.json"):
            marker = directory / filename
            if marker.exists():
                metadata = self.read(marker)
                if filename == "run_state.json" and metadata.get("phase") == "running":
                    return "standalone run_state is running; checkpoint not inspected"
                identity = metadata.get("process_creation_identity", metadata.get("identity", metadata.get("process_identity")))
                if metadata.get("pid") and self.pid_live(metadata["pid"], identity):
                    return "standalone producer PID live or inaccessible; checkpoint conservatively not inspected"
        if report and report.get("status") and report["status"] not in TERMINAL:
            return f"report status is {report['status']}"
        if report and report.get("stop_reason") in {"walltime_checkpointed", "running"}:
            return "report indicates resumable in-progress training"
        if report and "ppo_config" in report and report.get("stop_reason") in {"wall_time_budget", "invocation_step_budget"}:
            return "PPO invocation checkpointed for resume; not a terminal completed fit"
        return None

    def source_check(self, report: dict, spec: dict, wrapper: dict, directory: Path) -> dict:
        expected = dict(report.get("identity", {}).get("source_sha256", {}))
        expected.update(report.get("source_identity", {}))
        if isinstance(report.get("source_sha256"), dict):
            expected.update(report["source_sha256"])
        expected.update(report.get("dependency_source_sha256", {}))
        for field, filename in (("forecast_source_sha256", "forecast.py"), ("hazard_source_sha256", "hazard.py"),
                                ("control_source_sha256", "data.py")):
            if report.get(field):
                expected[filename] = report[field]
        checks = []
        for filename, digest in sorted(expected.items()):
            matches = self.sources.get((filename, digest), [])
            checks.append({"filename": filename, "expected_sha256": digest,
                "status": "verified" if matches else "unknown", "matching_source_paths": [self.rel(path) for path in matches]})
        guard_coverage = {"status": "not_independently_assessed"}
        full_protocol_verified = False
        if report.get("kind") == "native_catboost_pace":
            required = {"boosting.py", "forecast.py", "inference.py", "learned_rollout.py", "point_features.py", "pace_artifacts.py"}
            missing = sorted(required - set(expected))
            guard_coverage = {"status": "complete_declared_set" if not missing else "incomplete_transitive_set",
                "missing_guard_dependencies": missing}
        if "ppo_config" in report:
            required = {"ppo.py", "rl.py", "sim.py", "multistop.py", "traffic.py", "policies.py", "campaign.py"}
            missing = sorted(required - set(report.get("source_identity", {})))
            guard_coverage = {"status": "complete_declared_set" if not missing else "incomplete_transitive_set",
                "missing_guard_dependencies": missing}
            protocol_path = directory / "experiment_protocol.json"
            if protocol_path.exists():
                protocol = self.read(protocol_path)
                sources = protocol.get("source_sha256", {})
                if isinstance(sources, dict) and sources:
                    source_root = directory / "source/pitwall_bench"
                    file_checks = [self.verify(source_root / name, digest) for name, digest in sorted(sources.items())]
                    bound = all(sources.get(name) == digest for name, digest in expected.items())
                    full_protocol_verified = required.issubset(sources) and bound and all(check["status"] == "verified" for check in file_checks)
                    checks.append({"experiment_protocol": self.rel(protocol_path),
                        "status": "verified" if full_protocol_verified else "mismatch", "files": file_checks})
        snapshot = spec.get("source_snapshot", {})
        campaign = directory.parent.parent
        if snapshot and campaign in self.campaigns:
            try:
                files = snapshot["files"]
                aggregate = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
                snapshot_root = self.safe(snapshot["path"], campaign) / "pitwall_bench"
                file_checks = [self.verify(snapshot_root / filename, digest) for filename, digest in sorted(files.items())]
                bound = aggregate == snapshot["sha256"] == wrapper.get("source_sha256")
                checks.append({"campaign_snapshot_sha256": aggregate, "status": "verified" if bound and all(
                    check["status"] == "verified" for check in file_checks) else "mismatch", "files": file_checks})
            except (KeyError, ValueError, OSError, TypeError) as error:
                checks.append({"status": "mismatch", "reason": str(error)})
        states = [check["status"] for check in checks]
        status = "mismatch" if "mismatch" in states else ("verified" if states and all(value == "verified" for value in states) else "unknown")
        if guard_coverage["status"] == "incomplete_transitive_set" and not full_protocol_verified and status != "mismatch":
            status = "unknown"
        return {"status": status, "checks": checks,
            "checkpoint_guard_coverage": guard_coverage, "full_run_protocol_supplement_verified": full_protocol_verified,
            "meaning": "Source bytes match producer-declared fingerprints; execution provenance remains a producer/evidence assertion, not independent performance proof"}

    def corpus(self, report: dict, adapter: Adapter, spec: dict, directory: Path) -> dict:
        digest = report.get("dataset_sha256", report.get("identity", {}).get("dataset_sha256"))
        if adapter.task.startswith("strategy_"):
            manifest_path = directory / "training_data_manifest.json"
            verification = {"status": "not_applicable", "reason": "on-the-fly synthetic scenarios, not training on an F1 lap file"}
            if manifest_path.exists():
                manifest = self.read(manifest_path)
                verification = self.verify(directory / "training_data.npz", manifest.get("data_sha256"))
            return {"name": "synthetic_scenarios", "fingerprint": digest, "verification": verification,
                "associated_f1_corpus": self._lap_corpus(spec.get("dataset_sha256")),
                "meaning": "Synthetic teacher data or simulator episodes; F1-associated data hash is calibration/context provenance only"}
        if adapter.name == "hazard":
            manifest = self.read(directory / "dataset_manifest.json")
            assets = [self.verify(self.safe(asset["path"], self.root / "data"), asset.get("verified_sha256", asset.get("sha256")))
                for asset in manifest.get("source_assets", [])]
            catalog = self.verify(self.root / "data/selected_sessions.json", manifest.get("session_catalog_sha256"))
            expected = report.get("dataset_fingerprint")
            fingerprint = hashlib.sha256(json.dumps({"catalog": manifest.get("session_catalog_sha256"),
                "sources": [asset.get("verified_sha256") for asset in manifest.get("source_assets", [])],
                "control_source_sha256": manifest.get("control_source_sha256"),
                "hazard_source_sha256": report.get("hazard_source_sha256"), "config": manifest.get("config")}, sort_keys=True).encode()).hexdigest()
            valid = bool(assets) and all(item["status"] == "verified" for item in assets) and catalog["status"] == "verified"
            valid = valid and fingerprint == expected == manifest.get("dataset_fingerprint")
            return {"name": "quality-v2_raw_hazard_archives", "fingerprint": expected,
                "verification": {"status": "verified" if valid else "mismatch", "kind": "logical_fingerprint_and_raw_source_chain",
                    "manifest": self.rel(directory / "dataset_manifest.json"), "source_assets": len(assets),
                    "verified_assets": sum(item["status"] == "verified" for item in assets), "catalog": catalog,
                    "failed_assets": [item for item in assets if item["status"] != "verified"]},
                "normalized_corpus": self._lap_corpus(report.get("quality_release", {}).get("dataset_sha256"))}
        return self._lap_corpus(digest)

    def _lap_corpus(self, digest: str | None) -> dict:
        matches = self.datasets.get(digest, [])
        named = [item for item in matches if item["name"] != "campaign_snapshot"]
        version = (named or matches or [{}])[0]
        checks = [dict(item["verification"]) for item in matches]
        for check in checks:
            if check["status"] == "computed_unbound" and check.get("sha256") == digest:
                check.update(status="verified", expected_sha256=digest)
        return {"name": version.get("name", "unknown_corpus"), "fingerprint": digest,
            "reserved_external": any(item.get("reserved_external", False) for item in matches),
            "development_only": any(item.get("development_only", False) for item in matches),
            "verification": {"status": "mismatch" if any(check["status"] in {"mismatch", "unavailable"} for check in checks)
                else ("verified" if any(check["status"] == "verified" for check in checks)
                else ("computed_unbound" if matches else "unknown")), "files": checks}}

    def selection(self, report: dict, directory: Path) -> dict:
        expected = report.get("training_selection_sha256", report.get("identity", {}).get("training_selection_sha256"))
        donor = directory
        if report.get("donor_tree_run"):
            try:
                donor = self.safe(report["donor_tree_run"])
            except ValueError:
                return {"status": "unknown", "reason": "producer donor path is outside this project"}
        path = donor / "training_selection.csv"
        if not path.exists():
            return {"status": "not_reported"}
        check = self.verify(path, expected)
        metadata = self.read(donor / "metrics.json")
        if metadata.get("training_selection_sha256"):
            return {"status": "producer_checksum_verified" if check.get("sha256") == metadata["training_selection_sha256"]
                and check["status"] in {"verified", "computed_unbound"} else "mismatch", "file": check}
        for evidence in self.files:
            if evidence.name != "selection_donor_verification.json":
                continue
            sidecar = self.read(evidence)
            if (sidecar.get("verified_ordered_selection_matches_frozen_producer") is True
                and sidecar.get("selection_sha256") == check.get("sha256")
                and sidecar.get("example_sha256") == metadata.get("examples_sha256")
                and self.digest(donor / "examples.parquet") == metadata["examples_sha256"]):
                return {"status": "verified_sidecar_assertion", "file": check, "evidence": self.rel(evidence),
                    "meaning": "Producer sampler reconstruction is documented in this sidecar; inventory rechecks bytes, not the reconstruction algorithm"}
        return {"status": "consumer_hash_verified_producer_binding_unknown" if expected and check["status"] == "verified"
            else "producer_binding_unknown", "file": check}

    def entry(self, path: Path) -> dict | None:
        directory = path.parent
        reason = self.busy(directory)
        if reason:
            self.diagnostics.append({"path": self.rel(path), "reason": reason, "skipped_live": True})
            return None
        report = self.read(path)
        wrapper = self.read(directory / "result.json") if (directory / "result.json").exists() else {}
        if wrapper.get("status") and wrapper["status"] not in TERMINAL:
            self.diagnostics.append({"path": self.rel(path), "reason": "campaign result is not terminal completed", "skipped_live": True})
            return None
        if "report" in report and report.get("status") in TERMINAL:
            wrapper, report = report, report["report"]
        reason = self.busy(directory, report)
        if reason:
            self.diagnostics.append({"path": self.rel(path), "reason": reason, "skipped_live": True})
            return None
        adapter = _adapter(report)
        if adapter is None:
            self.diagnostics.append({"path": self.rel(path), "reason": "no supported trained-model report adapter"})
            return None
        spec = self.read(directory / "run_spec.json") if (directory / "run_spec.json").exists() else {}
        expected = report.get("model_sha256", report.get("artifact_sha256", {}).get(adapter.model_file,
            wrapper.get("artifact_sha256", {}).get(adapter.model_file)))
        model = self.verify(directory / adapter.model_file, expected)
        corpus = self.corpus(report, adapter, spec, directory)
        source = self.source_check(report, spec, wrapper, directory)
        if source["status"] == "verified" and model["status"] != "verified":
            source.update(status="unknown", source_files_status="verified",
                reason="Source files verified, but checkpoint has no matching producer model checksum")
        provenance = report.get("campaign_scenario_provenance", wrapper.get("report", {}).get("campaign_scenario_provenance", {}))
        experiment_protocol = self.read(directory / "experiment_protocol.json") if (directory / "experiment_protocol.json").exists() else {}
        family = spec.get("scenario_family", provenance.get("family", experiment_protocol.get("scenario_family",
            "unversioned_nominal_priors" if adapter.task.startswith("strategy_") else "not_applicable")))
        physics = {"family": family, "assumptions": spec.get("race_config_provenance", provenance.get("ledger", {}).get("provenance", {}))}
        if adapter.task.startswith("strategy_"):
            physics.update({"race_config": report.get("race_config", {}), "randomization": report.get("domain_randomization", {}),
                "config_fingerprint": hashlib.sha256(json.dumps(report.get("race_config", {}), sort_keys=True).encode()).hexdigest()})
            override = spec.get("race_config_override")
            if override and directory.parent.parent in self.campaigns:
                physics["frozen_config"] = self.verify(self.safe(override["path"], directory.parent.parent), override.get("sha256"))
        validation, baselines = _scores(report, adapter)
        extra_evidence = []
        preserved_findings = []
        if adapter.name == "latency_point":
            diagnostic_path = directory / "diagnostics_vs_frozen_models.json"
            if diagnostic_path.exists():
                diagnostic = self.read(diagnostic_path)
                if (diagnostic.get("augmented_model_sha256") == model.get("sha256")
                    and diagnostic.get("dataset_sha256") == corpus.get("fingerprint")
                    and diagnostic.get("target_baseline_lag_identity_verified") is True):
                    extra_evidence.append(self.rel(diagnostic_path))
                    for key in ("same_seed_nominal_et", "frozen_ensemble"):
                        values = {str(item["delay_s"]): item.get("models", {}).get(key, {}).get("common", {}).get("mae_s")
                            for item in diagnostic.get("conditions", [])}
                        if values and all(isinstance(value, (float, int)) and math.isfinite(value) for value in values.values()):
                            baselines[key] = {"equal_delay_common_mae_s": sum(values.values()) / len(values),
                                "common_per_delay_mae_s": values, "evidence": self.rel(diagnostic_path),
                                "meaning": "Arithmetic summary of saved matched-condition validation scores; no predictions rescored"}
            review_path = self.root / "artifacts/reports/latency_training_independent_review.json"
            if review_path.exists():
                review = self.read(review_path)
                if review.get("model_sha256") == model.get("sha256") and review.get("dataset_sha256") == corpus.get("fingerprint"):
                    extra_evidence.append(self.rel(review_path))
                    if review.get("finding"):
                        preserved_findings.append(review["finding"])
        identity_declaration = {"status": "not_assessed", "native_embedding": "not deserialized by inventory"}
        if adapter.name == "point_catboost":
            fields = ("dataset_sha256", "source_sha256", "config", "feature_allowlist", "versions")
            matches = isinstance(report.get("identity"), dict) and all(key in report and key in report["identity"]
                and report[key] == report["identity"][key] for key in fields)
            identity_declaration = {"status": "outer_fields_consistent" if matches else "mismatch",
                "native_embedding": "not inspected; checksum verification does not validate native embedded identity or selection metadata"}
            reload_path = directory / "reload_verification.json"
            if reload_path.exists():
                reload_record = self.read(reload_path)
                identity_declaration["producer_reload_evidence"] = self.rel(reload_path)
                identity_declaration["producer_asserts_native_embedding_matches"] = reload_record.get("native_embedding_matches") is True
            audit_path = self.root / "artifacts/reports/boosting_actual_artifact_audit.json"
            if audit_path.exists():
                audit = self.read(audit_path)
                checked = next((item for item in audit.get("results", []) if item.get("model_sha256") == model.get("sha256")
                    and item.get("dataset_sha256") == corpus.get("fingerprint")), None)
                if checked and checked.get("top_and_native_identity_exact") is True:
                    extra_evidence.append(self.rel(audit_path))
                    identity_declaration["independent_audit_evidence"] = self.rel(audit_path)
                    identity_declaration["independent_audit_asserts_fresh_cpu_load"] = checked.get("fresh_cpu_load") is True
            family_path = directory.parent.parent / "protocol.json"
            family_status = directory.parent.parent / "status.json"
            if family_path.exists() and family_status.exists():
                declaration = self.read(family_path)
                state = self.read(family_status)
                if declaration.get("initial_configs") and declaration.get("dataset_sha256") == corpus.get("fingerprint"):
                    extra_evidence.extend([self.rel(family_path), self.rel(family_status)])
                    identity_declaration["family_selection_scope"] = {"initial_selected_run": state.get("selected_initial_run"),
                        "role": "initial screen" if report.get("config", {}).get("seed") == 17 else "replication",
                        "meaning": "Seed17 selects the depth/loss; later seeds measure replication variation and do not choose a new best seed"}
        supporting = []
        if adapter.name == "latency_point":
            for field, filename in (("training_examples_sha256", "training_examples.parquet"),
                    ("training_weights_sha256", "training_weights.csv"), ("validation_examples_sha256", "validation_examples.parquet"),
                    ("candidate_models_sha256", "candidate_models.joblib"), ("validation_predictions_sha256", "validation_predictions.parquet")):
                if report.get(field):
                    supporting.append(self.verify(directory / filename, report[field]))
        elif adapter.name == "point_catboost" and report.get("predictions_sha256"):
            supporting.append(self.verify(directory / "validation_predictions.parquet", report["predictions_sha256"]))
        baseline_evidence = []
        # The first direct tree report predates its strongest comparator table.
        # Supplement only the exact model+corpus named by the independent audit.
        audit_path = self.root / "artifacts/reports/direct_baseline_independent_review.json"
        if adapter.name == "direct_tree" and audit_path.exists():
            audit = self.read(audit_path)
            if audit.get("model_sha256") == model.get("sha256") and audit.get("data_sha256") == corpus.get("fingerprint"):
                for horizon, values in audit.get("scores", {}).items():
                    if horizon in validation and values.get("n") == validation[horizon].get("windows"):
                        baselines.setdefault(horizon, {})["true_last_clean_terminal_mae_s"] = values["true_last_clean_terminal_mae"]
                        baselines[horizon]["true_last_clean_cumulative_mae_s"] = values["last_clean_cumulative_mae"]
                baseline_evidence.append(self.rel(audit_path))
        final = report.get("test_status", wrapper.get("test_status", "unknown; no final-test outcome declaration in producer report"))
        if report.get("final_scenarios_used") is False or report.get("seed_partitions", {}).get("final_seeds_used") is False:
            final = "final scenarios unused (producer declaration); validation used for checkpoint selection"
        notes = list(preserved_findings)
        family_scope = identity_declaration.get("family_selection_scope")
        if family_scope:
            notes.append(f"Family role: {family_scope['role']}; seed17-selected configuration {family_scope['initial_selected_run']} retained; later seeds are replications, not a new best-seed selection")
        blocked = []
        if corpus.get("development_only"):
            notes.append("Superseded/development corpus: development evidence only")
        if model["status"] in {"mismatch", "unavailable"}:
            blocked.append("model bytes missing or differ from producer fingerprint")
        if identity_declaration["status"] == "mismatch" or any(check["status"] != "verified" for check in supporting):
            blocked.append("external identity declaration or supporting artifact fingerprint mismatch")
        if source["status"] == "mismatch" or corpus.get("verification", {}).get("status") == "mismatch":
            blocked.append("source or data fingerprint mismatch")
        if corpus.get("reserved_external"):
            blocked.append("reserved external temporal test data cannot be a fitted training corpus")
        portability = directory / "PORTABILITY_ISSUE.json"
        if portability.exists():
            issue = self.read(portability)
            blocked.append("PORTABILITY_ISSUE: " + str(issue.get("reason", "producer marked nonportable")))
        if report.get("calibration_parameters", {}).get("collapsed_to_constant"):
            notes.append("Monotonic calibration slope=0: flat calibration prevalence; no varying calibrated ranking established")
        if report.get("calibration_parameters", {}).get("slope", 1) < 0:
            notes.append("Preserved negative calibration slope/ranking reversal evidence; do not treat as an approved varying probability model")
        if source.get("checkpoint_guard_coverage", {}).get("status") == "incomplete_transitive_set":
            notes.append("Legacy PPO resume guard omits transitive dependencies; preserved full-run protocol is separate source evidence"
                if adapter.name == "strategy_ppo" else "Native boosting source closure is incomplete; matching reported files do not establish the full inference contract")
        if report.get("updates") == 0:
            notes.append("No optimizer updates reported: initial/checkpoint candidate only")
        if adapter.name == "latency_point":
            notes.append("Partial-channel augmentation: only lap-result publication delayed; current weather/gaps/tyre state unchanged; no measured whole-feed latency claim")
        if adapter.task == "point_clean_pace" and not any("last_clean" in name for name in baselines):
            notes.append("Strong true-last-clean comparator not supplied in this report; median5 alone is a weaker benchmark")
        for field in ("calibration_warning", "validation_interval_scope"):
            if report.get(field):
                notes.append(report[field])
        evidence = [self.rel(directory / name) for name in ("MODEL_CARD.md", "source_manifest.json", "inference_audit.json", "reload_verification.json",
            "protocol.json", "reload_and_baseline_diagnostics.json", "training_data_manifest.json", "initial_checkpoint_manifest.json")
            if (directory / name).exists()]
        producer_protocol = self.read(directory / "protocol.json") if (directory / "protocol.json").exists() else {}
        protocol = {"selection": report.get("selection_criterion", report.get("selection", producer_protocol.get("selection", "validation checkpoint selection"))),
            "evidence_scope": "validation-only/post-selection development evidence; no performance proof from hashes",
            "final_test_status": final, "seed_partitions": report.get("seed_partitions"),
            "policy_interface": report.get("policy_interface_version"),
            "validation_scope": report.get("scope", report.get("estimand", adapter.semantics)),
            "calibration_status": report.get("calibration_status", "not reported"),
            "stop_reason": report.get("stop_reason", report.get("stopping_reason")),
            "configuration_sha256": report.get("configuration_sha256"),
            "implementation_version": report.get("implementation_version", "not_declared"),
            "actor_updated_at_step": report.get("actor_updated_at_step"),
            "pending_rollout_steps": report.get("pending_rollout_steps"),
            "channels": report.get("channels"), "training_weight_scope": report.get("training_weights"),
            "delays": report.get("config", {}).get("delays"),
            "splits": report.get("splits"), "horizons": report.get("config", {}).get("horizons",
                sorted(int(key) for key in validation if key.isdigit()) if adapter.task == "direct_clean_continuation" else None)}
        group_fields = {"task": adapter.task, "corpus": corpus.get("fingerprint", corpus["name"]),
            "physics": physics.get("config_fingerprint"), "family": family, "interface": protocol["policy_interface"],
            "horizons": protocol["horizons"], "seed_partitions": protocol["seed_partitions"],
            "implementation_version": protocol["implementation_version"],
            "publication_delay_conditions": protocol["delays"],
            "validation_count": report.get("train_config", report.get("distill_config", report.get("ppo_config", {}))).get("validation_count"),
            "validation_metrics": sorted(validation)}
        # Do not publish an entry if its producer restarted during the scan.
        reason = self.busy(directory, report)
        if reason:
            self.diagnostics.append({"path": self.rel(path), "reason": reason, "skipped_live": True})
            return None
        return {"id": self.rel(directory), "adapter": adapter.name, "task": adapter.task,
            "report": self.rel(path), "report_sha256": self.digest(path), "model": model, "corpus": corpus,
            "source_binding": source, "training_selection": self.selection(report, directory), "physics": self.portable_config(physics),
            "identity_declaration": identity_declaration, "supporting_artifacts": supporting,
            "configuration": self.portable_config(report.get("config", report.get("distill_config", report.get("ppo_config", report.get("train_config", {}))))),
            "protocol": protocol, "semantics": adapter.semantics, "validation": validation, "baselines": baselines,
            "comparison_group": hashlib.sha256(json.dumps(group_fields, sort_keys=True).encode()).hexdigest()[:20],
            "disposition": "blocked" if blocked else ("development_only" if corpus.get("development_only") else "research_artifact"),
            "blocked_reasons": blocked, "notes": notes, "evidence": evidence + baseline_evidence + extra_evidence}

    def portable_config(self, value):
        if isinstance(value, dict):
            return {key: self.portable_config(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.portable_config(item) for item in value]
        if isinstance(value, str) and Path(value).is_absolute():
            try:
                return self.rel(self.safe(value))
            except ValueError:
                return "external absolute reference omitted; see producer report"
        return value

    def build(self) -> dict:
        entries = []
        directories = sorted({path.parent for path in self.files if path.name in REPORT_NAMES and "snapshots" not in path.parts})
        for directory in directories:
            path = next(directory / name for name in REPORT_NAMES if (directory / name).exists())
            try:
                entry = self.entry(path)
                if entry:
                    entries.append(entry)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.diagnostics.append({"path": self.rel(path), "reason": str(error), "invalid_report": True})
        entries.sort(key=lambda value: (value["task"], value["corpus"]["name"], value["physics"]["family"], value["id"]))
        defaults = []
        for path in self.files:
            if path.name != "registry.json" or "datasets" in path.parts:
                continue
            try:
                registry = self.read(path)
                for key in ("current_portable_research_model", "default_candidate", "default_model"):
                    if not isinstance(registry.get(key), str):
                        continue
                    target = self.rel(self.safe(registry[key]))
                    match = next((entry for entry in entries if entry["id"] == target), None)
                    defaults.append({"registry": self.rel(path), "key": key, "target": target,
                        "status": "explicit_research_candidate" if match and match["disposition"] != "blocked" else "unavailable_or_blocked",
                        "meaning": "Copied from explicit registry; never inferred from validation score or promoted to production readiness"})
            except (OSError, ValueError, TypeError) as error:
                self.diagnostics.append({"path": self.rel(path), "reason": str(error)})
        active = [{"run_dir": self.rel(directory), "task_id": task.get("id"), "status": task.get("status"),
                   "checkpoint_policy": "not inspected"} for directory, task in sorted(self.tasks.items())
                  if task.get("status") in {"running", "resuming"}]
        for marker in self.files:
            if marker.name != "run_state.json" or "snapshots" in marker.parts:
                continue
            try:
                metadata = self.read(marker)
                if metadata.get("phase") == "running" and not any(item["run_dir"] == self.rel(marker.parent) for item in active):
                    active.append({"run_dir": self.rel(marker.parent), "task_id": marker.parent.name,
                        "status": "running producer marker", "checkpoint_policy": "not inspected"})
            except (OSError, ValueError, TypeError) as error:
                self.diagnostics.append({"path": self.rel(marker), "reason": str(error)})
        return {"schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "path_base": "repository root; all stored file paths are project-relative",
            "policy": {"read_only_inputs": True, "deserialized_models": False, "network_access": False,
                "global_ranking": "none: different corpora, targets, physics, objectives and protocols are not interchangeable",
                "readiness": "No production-ready declaration; fingerprint matches are byte/provenance checks, not performance proof",
                "test_policy": "No outcome tables read or rescored; final-test status is the producer declaration, not an independent untouched-data certification"},
            "counts": {"entries": len(entries), "by_task": dict(Counter(entry["task"] for entry in entries)),
                "blocked": sum(entry["disposition"] == "blocked" for entry in entries),
                "skipped_live_reports": sum(item.get("skipped_live", False) for item in self.diagnostics)},
            "explicit_candidates": defaults, "active_producers": active, "reserved_external_datasets": self.reserved,
            "entries": entries, "diagnostics": self.diagnostics}


def _scores(report: dict, adapter: Adapter) -> tuple[dict, dict]:
    validation = report.get("validation", {})
    baselines = {}
    if adapter.name == "latency_point":
        scores = report.get("validation_scores", {})
        baselines = {name: {"equal_delay_common_mae_s": scores[name]} for name in
            ("median5", "median3", "last_clean", "drift", "damped_drift") if name in scores}
        return {"selected_model": report.get("selected_model"), "equal_delay_common_mae_s": scores.get(report.get("selected_model")),
            "common_per_delay": report.get("selected_common_per_delay"), "all_supported_per_delay": report.get("selected_all_supported_per_delay"),
            "common_original_laps": report.get("validation_common_original_laps")}, baselines
    if adapter.name == "point_catboost":
        models = report.get("validation_models", {})
        baselines = {name: models[name] for name in ("median5", "median3", "last_clean", "drift", "damped_drift") if name in models}
        return {**validation, "selected_model": report.get("selected_model"), "native_catboost_candidate": models.get("catboost", {})}, baselines
    if adapter.task.startswith("strategy_"):
        field = "best_validation_score" if "best_validation_score" in report else "best_validation_regret_s"
        return {field: report.get(field), "definition": report.get("validation_score_definition",
            "mean oracle regret in seconds on fixed validation scenarios"), "selection_count": report.get("train_config", report.get("distill_config", report.get("ppo_config", {}))).get("validation_count")}, baselines
    if adapter.name == "hazard":
        models = report.get("validation_models", {})
        baselines = {"training_prevalence": models.get("training_prevalence", {})}
        return {"uncalibrated_selected_model": report.get("selected_model"),
            "uncalibrated_validation": models.get(report.get("selected_model"), {}),
            "calibration_parameters": report.get("calibration_parameters"),
            "calibration_fit_apparent_only": report.get("calibration_apparent_only"),
            "cluster_uncertainty": report.get("validation_cluster_uncertainty")}, baselines
    if adapter.task == "direct_clean_continuation":
        for horizon, values in validation.items():
            baselines[horizon] = {key: value for key, value in values.items() if any(name in key for name in
                ("frozen_", "median3_", "last_proxy_", "true_last_clean_", "drift_"))}
        return validation, baselines
    for name, values in report.get("validation_models", {}).items():
        if name.startswith("baseline_") or "baseline" in name:
            baselines[name] = values
    for name in ("baseline", "best_baseline"):
        if isinstance(validation.get(name), dict):
            baselines[validation[name].get("name", name)] = validation[name]
    if isinstance(report.get("baseline"), dict):
        baselines.setdefault("reported_baseline", report["baseline"])
    return {key: value for key, value in validation.items() if key not in {"baseline", "best_baseline"}}, baselines


def build_index(root: str | Path, pid_live: Callable = _pid_live) -> dict:
    """Read only. Does not write files, import snapshots, fit or evaluate models."""
    return Inventory(Path(root), pid_live=pid_live).build()


def _short_metrics(entry: dict) -> tuple[str, str]:
    metrics, baselines = entry["validation"], entry["baselines"]
    number = lambda value: f"{value:.5g}" if isinstance(value, (float, int)) and math.isfinite(value) else "?"
    if entry["adapter"] == "latency_point":
        names = ("same_seed_nominal_et", "frozen_ensemble", "last_clean") if "same_seed_nominal_et" in baselines else ("last_clean", "median5")
        baseline = "; ".join(f"{name} {number(baselines[name].get('equal_delay_common_mae_s'))}" for name in names if name in baselines)
        return f"equal-delay common MAE {number(metrics.get('equal_delay_common_mae_s'))} s", baseline + " s"
    if entry["adapter"] == "point_catboost":
        baseline = "; ".join(f"{name} {number(baselines[name].get('mae_s'))}" for name in ("last_clean", "median5") if name in baselines)
        return f"native MAE {number(metrics.get('native_catboost_candidate', {}).get('mae_s'))}; selected {metrics.get('selected_model')} {number(metrics.get('mae_s'))} s", baseline + " s"
    if entry["task"].startswith("strategy_"):
        field = "best_validation_score" if "best_validation_score" in metrics else "best_validation_regret_s"
        label = "raw objective" if entry["task"] == "strategy_traffic" else "oracle regret"
        return f"{label} {number(metrics.get(field))} s", "not supplied in training summary"
    if entry["adapter"] == "hazard":
        value = metrics.get("uncalibrated_validation", {})
        return f"uncalibrated Brier {number(value.get('brier'))}", f"constant Brier {number(baselines.get('training_prevalence', {}).get('brier'))}"
    if entry["task"] == "direct_clean_continuation":
        rows = [f"H{h} terminal {number(metrics[h].get('terminal_mae_s'))}" for h in ("1", "10") if h in metrics]
        baseline_rows = []
        for horizon in ("1", "10"):
            values = baselines.get(horizon, {})
            field = "true_last_clean_terminal_mae_s" if "true_last_clean_terminal_mae_s" in values else "frozen_terminal_mae_s"
            if field in values:
                baseline_rows.append(f"H{horizon} {'last-clean' if field.startswith('true') else 'median5'} {number(values[field])}")
        return "; ".join(rows) + " s", "; ".join(baseline_rows) + " s"
    preferred = [name for name in baselines if "last_clean" in name]
    preferred += [name for name in ("recent_median_baseline", "reported_baseline", "baseline") if name in baselines]
    selected, seen = [], set()
    for name in preferred or list(baselines):
        value = baselines[name]
        if isinstance(value, dict) and value.get("mae_s") not in seen:
            selected.append((name, value))
            seen.add(value.get("mae_s"))
    baseline_rows = [f"{name} {number(value.get('mae_s'))}" for name, value in selected[:2]]
    return f"MAE {number(metrics.get('mae_s'))} s", "; ".join(baseline_rows) + " s"


def render_markdown(index: dict, output_relative: str = "artifacts/MODEL_INDEX.md") -> str:
    output_parent = Path(output_relative).parent
    def link(path: str, label: str | None = None) -> str:
        target = os.path.relpath(path, output_parent).replace("\\", "/")
        return f"[{label or path}](<{target}>)"
    clean = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["# Trained research artifact index", "", f"Generated {index['generated_at_utc']}. {index['counts']['entries']} completed model reports indexed.", "",
        "Inputs were read only. No checkpoint was deserialized, no snapshot code was imported, no network request was made and no outcome table was scored. Live/nonterminal producers were skipped before reading their checkpoints.", "",
        "**There is no global best or production-ready designation.** Targets, corpora, simulator physics and protocols differ. Byte hashes establish consistency with producer declarations, not predictive performance, causal validity or runtime portability. Validation values below are post-selection development evidence. Final-test status is a producer declaration, not an independent untouched-data certification.", "",
        "Point pace conditions on retrospectively clean dry green laps. Direct horizons additionally condition on an unchanged stint; they do not estimate causal do-stay trajectories. Hazard calibration can collapse to a constant. Strategy models use declared synthetic assumptions; raw traffic objectives and oracle regret are incommensurate.", ""]
    if index["explicit_candidates"]:
        lines += ["## Explicitly named research candidates", ""]
        for candidate in index["explicit_candidates"]:
            lines.append(f"- {link(candidate['target'])}: {clean(candidate['status'])}; named by {link(candidate['registry'])} (`{candidate['key']}`).")
        lines.append("")
    if index.get("reserved_external_datasets"):
        lines += ["## Reserved external observations", ""]
        for reserved in index["reserved_external_datasets"]:
            lines.append(f"- {link(reserved['release_path'])}: QA passed={reserved['qa_passed']}; ready for training=false; "
                f"QA-ready for external evaluation={reserved['ready_for_external_evaluation']}. A separate concrete frozen protocol is required. "
                "Only release metadata was read; these observations are excluded from training-corpus discovery.")
        lines.append("")
    group = None
    for entry in index["entries"]:
        key = (entry["task"], entry["corpus"]["name"], entry["physics"]["family"])
        if key != group:
            group = key
            lines += ["", f"## {clean(key[0])} / {clean(key[1])} / {clean(key[2])}", "", "| Report | Validation | Baselines | Model / data / source checks | Scope and disposition |", "| --- | --- | --- | --- | --- |"]
        values, baseline = _short_metrics(entry)
        checks = f"{entry['model']['status']} / {entry['corpus']['verification']['status']} / {entry['source_binding']['status']}"
        scope = "; ".join([entry["disposition"], entry["protocol"]["final_test_status"]] + entry["blocked_reasons"] + entry["notes"])
        lines.append("| " + " | ".join([link(entry["report"], entry["id"].split("/")[-1]), clean(values), clean(baseline), clean(checks), clean(scope)]) + " |")
    if index.get("active_producers"):
        lines += ["", "## Active producers excluded", ""]
        for item in index["active_producers"]:
            lines.append(f"- {link(item['run_dir'])}: {item['status']}; checkpoint not inspected.")
    lines += ["", "## Evidence and regeneration", "", "The JSON companion contains full per-horizon metrics, source paths and checks, data/physics fingerprints, feature-selection evidence, producer protocols, blocked reasons and diagnostic skips. Entries are ordered by task/corpus/family/path, never by validation score.", "",
        "```powershell", "$env:PYTHONPATH = (Join-Path (Get-Location) 'src')", "python -m pitwall_bench.experiment_registry --root . --output artifacts/MODEL_INDEX", "```", "", "## Skipped or unsupported reports", ""]
    for item in index["diagnostics"]:
        lines.append(f"- {link(item['path'])}: {clean(item['reason'])}.")
    if not index["diagnostics"]:
        lines.append("None at this snapshot.")
    return "\n".join(lines) + "\n"


def write_index(root: str | Path, output: str | Path = "artifacts/MODEL_INDEX") -> dict:
    root = Path(root).resolve()
    inventory = Inventory(root)
    index = inventory.build()
    base = inventory.safe(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = base.with_suffix(".json"), base.with_suffix(".md")
    for path, content in ((json_path, json.dumps(index, indent=2, allow_nan=False)),
                          (markdown_path, render_markdown(index, inventory.rel(markdown_path)))):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("artifacts/MODEL_INDEX"))
    args = parser.parse_args()
    index = write_index(args.root, args.output)
    print(json.dumps(index["counts"], indent=2))


if __name__ == "__main__":
    main()
