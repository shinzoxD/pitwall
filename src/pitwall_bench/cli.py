"""Small command-line entry points; experiment artifacts are never overwritten."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="pitwall")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Cache public historical OpenF1 race data")
    download.add_argument("--data-dir", type=Path, default=Path("data"))
    download.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025])
    download.add_argument("--all-races", action="store_true")
    fit = commands.add_parser("train-pace", help="Train/validate forecasting models; leave final test locked")
    fit.add_argument("--data", type=Path, default=Path("data/laps.parquet"))
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--profile", choices=["standard", "thorough"], default="standard")
    test = commands.add_parser("evaluate-pace", help="Evaluate frozen selected model on locked final sessions")
    test.add_argument("--data", type=Path, required=True)
    test.add_argument("--model-dir", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Print dataset quality and current training state")
    inspect.add_argument("--root", type=Path, default=Path("."))
    info = commands.add_parser("model-info", help="Verify an exported point model and describe its contract")
    info.add_argument("--model-dir", type=Path, required=True)
    fixed = commands.add_parser("train-fixed-tree", help="Refit the fixed Extra Trees seed-73 recipe without a new screen")
    fixed.add_argument("--data", type=Path, required=True)
    fixed.add_argument("--output", type=Path, required=True)
    predict = commands.add_parser("predict", help="Forecast from completed history and current known tyre state")
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--observations", type=Path, required=True)
    predict.add_argument("--session", type=int, required=True)
    predict.add_argument("--driver", type=int, required=True)
    predict.add_argument("--lap", type=int, required=True)
    predict.add_argument("--horizon", type=int, default=1)
    args = parser.parse_args()
    if args.command == "download":
        from .data import DEFAULT_COUNTRIES, download_dataset
        frame = download_dataset(args.data_dir, tuple(args.years), None if args.all_races else DEFAULT_COUNTRIES)
        result = {"rows": len(frame), "sessions": int(frame["session_key"].nunique())}
    elif args.command == "train-pace":
        from .forecast import train_forecasters
        result = train_forecasters(args.data, args.output, args.seed, args.profile)
    elif args.command == "evaluate-pace":
        from .inference import evaluate_verified_model
        result = evaluate_verified_model(args.data, args.model_dir)
    elif args.command == "train-fixed-tree":
        from .fixed_tree import train_fixed_tree
        result = train_fixed_tree(args.data, args.output)
    elif args.command == "model-info":
        from .predictors import load_predictor
        predictor = load_predictor(args.model_dir)
        metadata = predictor.metadata
        result = {
            "artifact_verification": "Model checksum, supported feature contract and declared loader source checks passed",
            "model_sha256": metadata["model_sha256"],
            "training_dataset_sha256": metadata["dataset_sha256"],
            "selected_model": metadata.get("selected_model"),
            "kind": metadata.get("kind", metadata.get("artifact_type", "pace_bundle")),
            "prediction_scope": "Conditional clean dry green non-pit racing pace; future history is generated recursively",
            "features": predictor.bundle["features"],
            "one_step_interval_provider": metadata.get("interval_method", "None: point-only export"),
            "multistep_interval_provider": "Not established",
            "quality_evidence": "Read the matching model card and frozen evaluation; checksum verification does not measure performance",
        }
    elif args.command == "predict":
        import pandas as pd
        from .predictors import load_predictor
        observations = pd.read_csv(args.observations) if args.observations.suffix.lower() == ".csv" else pd.read_parquet(args.observations)
        predictor = load_predictor(args.model_dir)
        result = predictor.predict(observations, args.session, args.driver, args.lap, args.horizon)
        result["selected_model"] = predictor.metadata.get("selected_model", "declared point artifact")
    else:
        result = {}
        paths = {args.root / relative for relative in ["data/quality_report.json", "data/download_complete.json", "artifacts/run_plan.json", "artifacts/run_status.json"]}
        paths.update((args.root / "artifacts/datasets").glob("*/quality_release.json"))
        paths.update((args.root / "artifacts/datasets").glob("*/external_release.json"))
        paths.update((args.root / "artifacts/refits").glob("*/*_invocation.json"))
        for path in sorted(paths):
            if path.exists():
                relative = path.relative_to(args.root).as_posix()
                result[relative] = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
