"""Source-contract checks shared by public and retrospective pace loaders."""
from __future__ import annotations

from typing import Any


def verify_pace_dependencies(metadata: dict[str, Any], bundle: dict[str, Any] | None = None) -> None:
    """Reject incomplete declarations as well as changed implementation files.

    The pre-load check protects the cached-evaluation path. The post-load check
    binds the external declaration to the checksum-verified embedded bundle.
    This is experiment integrity checking, not a sandbox for untrusted pickle.
    """
    declared = metadata.get("dependency_source_sha256", {})
    if not isinstance(declared, dict):
        raise ValueError("Pace dependency source declaration must be a mapping")
    ensemble = metadata.get("kind") == "portable_point_ensemble"
    if bundle is not None:
        embedded = bundle.get("dependency_source_sha256", {})
        if embedded != declared:
            raise ValueError("Pace embedded dependency source declaration differs from metadata")
        point_class = type(bundle.get("point"))
        ensemble = ensemble or bundle.get("selected_model") == "fixed_weight_tree_neural_ensemble" or (
            point_class.__module__ == "pitwall_bench.ensemble" and point_class.__name__ == "WeightedResidualEnsemble")
    if ensemble and (set(declared) != {"ensemble.py", "neural.py"} or not all(declared.values())):
        raise ValueError("Portable ensemble requires complete ensemble.py and neural.py dependency sources")
    if declared:
        from .ensemble import verify_dependency_sources
        verify_dependency_sources(metadata)
