"""Predeclared annotation sensitivity using saved point predictions only.

Primary eligibility, models and prediction values stay unchanged. Neither
diagnostic subset is a corrected physical ground truth or a selection criterion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from . import analysis, forecast

DEFINITION_VERSION = "v3_segment_attribution_diagnostics_v1"
COHORTS = {
    "primary": "All saved eligible targets, unchanged",
    "without_raw_marker": "Sensitivity only: omit every raw2064 marker, including ambiguous finisher cases",
    "without_clock_aligned_marker": "Sensitivity only: omit raw2064 with next-start clock alignment within1s; attribution still unproved",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _path(root, relative):
    path = Path(relative)
    if path.is_absolute():
        raise ValueError("Use root-relative sensitivity paths")
    result = (root / path).resolve()
    if not result.is_relative_to(root) or result == root:
        raise ValueError("Sensitivity path leaves root")
    return result


def summarize(
    predictions: pd.DataFrame,
    flags: pd.DataFrame,
    corpus: str,
    prediction_columns: list[str],
    reference_column: str,
) -> dict:
    """Compute identical-cohort summaries without any model or dataset fitting."""
    reserved = {"primary_raw_clean", "raw_segment3_2064", "clock_aligned_2064_1s"}
    if reserved.intersection(predictions.columns):
        raise ValueError(
            "Prediction inputs may not shadow authoritative annotation columns"
        )
    if corpus not in {"quality-v3", "season-2026-external-v3"}:
        raise ValueError("Choose the unchanged original or external V3 corpus")
    required = [
        "row_id",
        "session_key",
        "driver_number",
        "lap_number",
        "target_lap_time",
        reference_column,
        *prediction_columns,
    ]
    if not prediction_columns or len(set(prediction_columns)) != len(
        prediction_columns
    ):
        raise ValueError("Declare distinct point prediction columns")
    if (
        set(required) - set(predictions)
        or predictions.empty
        or predictions.row_id.duplicated().any()
    ):
        raise ValueError(
            "Saved point predictions need nonempty unique identities and declared columns"
        )
    if flags.row_id.duplicated().any():
        raise ValueError("Annotation flags need unique identities")
    diagnostic = flags.loc[flags.corpus.eq(corpus)]
    columns = [
        "row_id",
        "session_key",
        "driver_number",
        "lap_number",
        "primary_raw_clean",
        "raw_segment3_2064",
        "clock_aligned_2064_1s",
    ]
    joined = predictions.merge(
        diagnostic[columns],
        on="row_id",
        how="left",
        suffixes=("", "_flag"),
        validate="one_to_one",
        indicator=True,
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Sensitivity annotations do not cover every saved target")
    for column in ["session_key", "driver_number", "lap_number"]:
        actual = pd.to_numeric(joined[column], errors="raise").to_numpy(float)
        expected = pd.to_numeric(joined[column + "_flag"], errors="raise").to_numpy(
            float
        )
        if not np.isfinite(actual).all() or not np.array_equal(actual, expected):
            raise ValueError("Saved target identity differs from annotation row")
    if not joined.primary_raw_clean.eq(True).all():
        raise ValueError("Saved primary target has a nonclean raw label")
    numeric = joined[
        ["target_lap_time", reference_column, *prediction_columns]
    ].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Saved predictions/targets must be finite")
    for name in ["raw_segment3_2064", "clock_aligned_2064_1s"]:
        if joined[name].isna().any() or not joined[name].isin([True, False]).all():
            raise ValueError("Annotation masks must be complete booleans")
    if (
        joined.clock_aligned_2064_1s.astype(bool)
        & ~joined.raw_segment3_2064.astype(bool)
    ).any():
        raise ValueError("Clock-aligned markers must be a subset of raw markers")
    masks = {
        "primary": np.ones(len(joined), dtype=bool),
        "without_raw_marker": ~joined.raw_segment3_2064.astype(bool).to_numpy(),
        "without_clock_aligned_marker": ~joined.clock_aligned_2064_1s.astype(
            bool
        ).to_numpy(),
    }
    results = {}
    for name, mask in masks.items():
        part = joined.loc[mask]
        item = {
            "scope": COHORTS[name],
            "targets": len(part),
            "excluded_targets": len(joined) - len(part),
            "races": int(part.session_key.nunique()),
            "metrics": {},
            "paired_vs_reference": {},
        }
        if not part.empty:
            target = part.target_lap_time.to_numpy(float)
            item["reference"] = forecast.metrics(
                target, part[reference_column].to_numpy(float)
            )
            for column in prediction_columns:
                item["metrics"][column] = forecast.metrics(
                    target, part[column].to_numpy(float)
                )
                if part.session_key.nunique() >= 2:
                    item["paired_vs_reference"][column] = (
                        analysis.paired_race_bootstrap(
                            part.assign(
                                prediction=part[column],
                                prior_clean_median_5=part[reference_column],
                            ),
                            repetitions=2000,
                            seed=571,
                        )
                    )
        results[name] = item
    return {
        "role": "Annotation sensitivity from saved predictions; primary retained; no new model calls or fitting",
        "corpus": corpus,
        "reference_column": reference_column,
        "prediction_columns": prediction_columns,
        "cohorts": results,
        "limitations": [
            "Markers may be attached after the timed lap; subsets do not establish physical clean truth",
            "The18 verified Italy finisher counterexamples explain why the primary archive is retained",
            "No model, weight, threshold or dataset is selected using these sensitivity metrics",
            "Subset metrics have different support; keep their coverage and the full primary result visible",
        ],
    }


def run(
    root,
    addendum_relative,
    predictions_relative,
    output_relative,
    corpus,
    prediction_columns,
    reference_column,
    expected_addendum_sha256,
    expected_prediction_sha256,
):
    root = Path(root).resolve()
    addendum_path = _path(root, addendum_relative)
    prediction_path = _path(root, predictions_relative)
    output = _path(root, output_relative)
    if output.exists():
        raise FileExistsError("Choose a new sensitivity output")
    if (
        _sha(addendum_path) != expected_addendum_sha256
        or _sha(prediction_path) != expected_prediction_sha256
    ):
        raise ValueError("Externally retained sensitivity input checksum differs")
    addendum = json.loads(addendum_path.read_text())
    if (
        not addendum.get("primary_data_and_eligibility_unchanged")
        or addendum.get("scores_computed") is not False
    ):
        raise ValueError("Use the prediction-independent frozen QA addendum")
    definition_path = _path(root, addendum["definition_path"])
    if _sha(definition_path) != addendum["definition_sha256"]:
        raise ValueError("Annotation definition changed")
    definition = json.loads(definition_path.read_text())
    if (
        definition["version"] != DEFINITION_VERSION
        or definition["eligibility_change"] is not False
    ):
        raise ValueError("Diagnostic definition must preserve primary eligibility")
    bindings = {
        addendum_relative: expected_addendum_sha256,
        predictions_relative: expected_prediction_sha256,
        addendum["definition_path"]: addendum["definition_sha256"],
    }
    for relative, digest in definition["inputs"].items():
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Frozen annotation evidence changed: " + relative)
        bindings[relative] = digest
    flag_path = _path(root, addendum["flags_csv_path"])
    if _sha(flag_path) != addendum["flags_csv_sha256"]:
        raise ValueError("Annotation flags changed")
    bindings[addendum["flags_csv_path"]] = addendum["flags_csv_sha256"]
    flags = pd.read_csv(flag_path)
    if (
        len(flags) != addendum["rows"]
        or flags.row_id.duplicated().any()
        or not flags.diagnostic_definition_id.eq(addendum["definition_id"]).all()
    ):
        raise ValueError("Annotation identity coverage differs")
    sources = {
        name: _sha(Path(__file__).with_name(name))
        for name in [
            "__init__.py",
            "analysis.py",
            "forecast.py",
            "annotation_sensitivity.py",
        ]
    }
    protocol = {
        "definition_id": addendum["definition_id"],
        "bindings": bindings,
        "source_sha256": sources,
        "corpus": corpus,
        "prediction_columns": prediction_columns,
        "reference_column": reference_column,
        "cohort_definitions": COHORTS,
        "selection_allowed": False,
    }
    output.mkdir(parents=True)
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    protocol_hash = _sha(output / "protocol.json")
    for name in sources:
        target = output / "source/pitwall_bench" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(name), target)
    report = summarize(
        pd.read_parquet(prediction_path),
        flags,
        corpus,
        prediction_columns,
        reference_column,
    )
    for relative, digest in bindings.items():
        if _sha(_path(root, relative)) != digest:
            raise ValueError("Sensitivity input changed during summary")
    if any(
        _sha(Path(__file__).with_name(name)) != digest
        for name, digest in sources.items()
    ):
        raise ValueError("Sensitivity source changed")
    if _sha(output / "protocol.json") != protocol_hash or any(
        _sha(output / "source/pitwall_bench" / name) != digest
        for name, digest in sources.items()
    ):
        raise ValueError("Sensitivity protocol or frozen source copy changed")
    report.update(
        definition_id=addendum["definition_id"],
        protocol_sha256=protocol_hash,
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--addendum", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--corpus", required=True, choices=["quality-v3", "season-2026-external-v3"]
    )
    parser.add_argument("--prediction-column", action="append", required=True)
    parser.add_argument("--reference-column", default="prior_clean_last")
    parser.add_argument("--expected-addendum-sha256", required=True)
    parser.add_argument("--expected-prediction-sha256", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.root,
                args.addendum,
                args.predictions,
                args.output,
                args.corpus,
                args.prediction_column,
                args.reference_column,
                args.expected_addendum_sha256,
                args.expected_prediction_sha256,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
