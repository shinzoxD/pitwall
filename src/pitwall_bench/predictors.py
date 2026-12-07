"""Dispatch exported point artifacts through their own verified loaders."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from .inference import PacePredictor


def load_predictor(model_directory: str | Path) -> PacePredictor:
    """Load a tree/ensemble, native boosting, or delay-augmented point export.

    Raw training checkpoints and direct prefix-summary models have different
    contracts. They are not silently treated as recursive point predictors.
    """
    directory = Path(model_directory)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if metadata.get("kind") == "native_catboost_pace":
        from .boosting import BoostedPacePredictor
        return BoostedPacePredictor.from_directory(directory)
    if metadata.get("artifact_type") == "latency_augmented_point_v1":
        from .latency_training import LatencyPointPredictor
        verified = LatencyPointPredictor.load(directory)
        return PacePredictor(verified.bundle, metadata)
    if (directory / "pace_bundle.joblib").is_file():
        return PacePredictor.from_directory(directory)
    raise ValueError("Choose an exported point artifact; raw neural checkpoints and direct prefix summaries use separate APIs")


def load_verified_point_context(model_directory: str | Path, data_path: str | Path):
    """Dataset-bound retrospective context for every exported point format.

    New-race prediction intentionally does not require this dataset identity;
    evaluating a fitted experiment does. Each model retains its own guarded
    format loader before a shared recursive evaluator receives the context.
    """
    import pandas as pd
    from .learned_rollout import VerifiedContext
    predictor = load_predictor(model_directory)
    source = Path(data_path)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != predictor.metadata["dataset_sha256"]:
        raise ValueError("Point evaluation dataset differs from the fitted experiment")
    return VerifiedContext(predictor.bundle, pd.read_parquet(source), digest,
                           predictor.metadata["model_sha256"], str(Path(model_directory).resolve()))


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    from .learned_rollout import evaluate_recursive
    parser = argparse.ArgumentParser(description="Validation-only recursive evaluation of any exported point format")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=128)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        context = load_verified_point_context(args.model_dir,args.data)
        report = evaluate_recursive(context,args.output,max_windows=args.max_windows)
    print(json.dumps({"model_sha256":report["model_sha256"],"coverage":report["coverage"],
                      "horizons":report["horizons"],"failed_windows":report["failed_windows"]},indent=2))


if __name__ == "__main__":
    main()
