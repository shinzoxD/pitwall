"""GPU two-head direct-horizon experiments over immutable causal examples.

Terminal and prefix-average deltas are expressed in pace seconds. Horizon-one
outputs are tied exactly. Training, preprocessing and target normalization use
only the donor experiment's frozen training selection; epochs use validation.
No calibration/final-test examples or multihorizon interval claims are supported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from . import direct_horizon
from .direct_horizon import DIRECT_FEATURES
from .forecast import FEATURE_CATEGORICAL, FEATURE_NUMERIC


NEURAL_METHOD = "direct_multitask_mlp_v1"


@dataclass(frozen=True)
class DirectNeuralConfig:
    seed: int = 17
    width: int = 128
    depth: int = 3
    dropout: float = .1
    learning_rate: float = .001
    weight_decay: float = .01
    batch_size: int = 4096
    epochs: int = 250
    patience: int = 30
    min_delta: float = .0001
    huber_delta: float = 1.
    device: str = "auto"
    cpu_threads: int = 2

    def __post_init__(self):
        if min(self.width, self.depth, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("Network/training sizes and patience must be positive")
        if not 1 <= self.cpu_threads <= 3 or not 0 <= self.dropout < 1:
            raise ValueError("Use one to three CPU threads and dropout in [0,1)")
        if not np.isfinite([self.learning_rate, self.weight_decay, self.min_delta, self.huber_delta]).all():
            raise ValueError("Optimizer/loss configuration must be finite")
        if min(self.learning_rate, self.weight_decay, self.min_delta) < 0 or self.huber_delta <= 0:
            raise ValueError("Invalid optimizer/loss parameters")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    return {"direct_neural.py": _sha(Path(__file__)),
            "direct_horizon.py": _sha(Path(direct_horizon.__file__))}


def _processor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                              ("scale", StandardScaler())]), FEATURE_NUMERIC + ["horizon"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), FEATURE_CATEGORICAL),
    ], remainder="drop", sparse_threshold=0.)


class DirectPaceNet(nn.Module):
    def __init__(self, input_dim: int, config: DirectNeuralConfig,
                 target_center=None, target_scale=None):
        super().__init__()
        layers = []
        previous = input_dim
        for _ in range(config.depth):
            layers += [nn.Linear(previous, config.width), nn.SiLU(), nn.Dropout(config.dropout)]
            previous = config.width
        self.trunk = nn.Sequential(*layers)
        self.terminal_head = nn.Linear(previous, 1)
        self.average_head = nn.Linear(previous, 1)
        self.register_buffer("target_center", torch.tensor([0., 0.] if target_center is None else target_center, dtype=torch.float32))
        self.register_buffer("target_scale", torch.tensor([1., 1.] if target_scale is None else target_scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor, horizon: torch.Tensor) -> torch.Tensor:
        encoded = self.trunk(x)
        normalized = torch.cat([self.terminal_head(encoded), self.average_head(encoded)], dim=1)
        physical = normalized * self.target_scale + self.target_center
        average = torch.where(horizon == 1, physical[:, 0], physical[:, 1])
        return torch.stack([physical[:, 0], average], dim=1)


def _load_examples(donor_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    metadata = json.loads((donor_dir / "metrics.json").read_text(encoding="utf-8"))
    path = donor_dir / "examples.parquet"
    if _sha(path) != metadata["examples_sha256"]:
        raise ValueError("Frozen donor examples changed")
    examples = pd.read_parquet(path)
    if set(examples.split) != {"train", "validation"}:
        raise ValueError("Only frozen training/validation examples are supported")
    if not examples.groupby("session_key").split.nunique().eq(1).all():
        raise ValueError("Race sessions cross partitions")
    training_all = examples.loc[examples.split.eq("train")]
    validation = examples.loc[examples.split.eq("validation")].copy()
    if pd.to_datetime(training_all.session_date, utc=True).max() >= pd.to_datetime(validation.session_date, utc=True).min():
        raise ValueError("Training must precede validation chronologically")
    selection_path = donor_dir / "training_selection.csv"
    selection = pd.read_csv(selection_path, dtype={"origin_row_id": str})
    keys = ["origin_row_id", "horizon"]
    if len(selection) != metadata.get("training_rows_used"):
        raise ValueError("Frozen training selection count differs from donor producer")
    producer_hash = metadata.get("training_selection_sha256")
    if producer_hash is not None:
        if _sha(selection_path) != producer_hash:
            raise ValueError("Frozen training selection differs from donor producer checksum")
    else:
        # The first immutable tree experiment predates its selection checksum.
        # Reconstruct its deterministic sampler rather than accepting a newly
        # hashed arbitrary subset as if it were the producer's selection.
        config = metadata.get("config", {})
        if not {"max_train_rows", "seed"}.issubset(config):
            raise ValueError("Donor lacks a verifiable frozen training selection")
        expected = direct_horizon._sample_training(training_all, config["max_train_rows"], config["seed"])
        if not expected[keys].reset_index(drop=True).equals(selection[keys].reset_index(drop=True)):
            raise ValueError("Frozen training selection differs from reconstructed donor producer")
    training = training_all.merge(selection[keys], on=keys, how="inner", validate="one_to_one")
    if len(training) != len(selection):
        raise ValueError("Frozen training selection includes unavailable/non-training examples")
    if min(len(training), len(validation)) < 20 or set(training.horizon) != set(validation.horizon):
        raise ValueError("Training/validation must contain enough rows and the same horizon contract")
    for frame in (training, validation):
        if not np.isfinite(frame[["terminal_delta_s", "average_delta_s"]].to_numpy(float)).all():
            raise ValueError("Targets must be finite")
        baseline = frame.prior_clean_median_5.to_numpy(float)
        if not (np.allclose(frame.terminal_delta_s, frame.target_terminal_lap_time_s - baseline, atol=1e-6, rtol=1e-7)
                and np.allclose(frame.average_delta_s, frame.target_average_pace_s - baseline, atol=1e-6, rtol=1e-7)
                and np.allclose(frame.target_cumulative_time_s, frame.horizon * frame.target_average_pace_s, atol=1e-6, rtol=1e-7)):
            raise ValueError("Frozen direct target quantities are internally inconsistent")
    return training, validation, metadata


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _macro_score(errors: torch.Tensor, horizons: torch.Tensor) -> tuple[float, float, float]:
    means = torch.stack([errors[horizons == h].mean(0) for h in torch.unique(horizons)])
    per_target = means.mean(0)
    return float(per_target.mean()), float(per_target[0]), float(per_target[1])


def _atomic_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_direct_neural(donor_dir: str | Path, output_dir: str | Path,
                        config: DirectNeuralConfig | None = None, resume: bool = False,
                        max_seconds: float | None = None) -> dict:
    cfg = config or DirectNeuralConfig()
    started = time.monotonic()
    donor, output = Path(donor_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Completed direct neural experiment exists; use a new directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = _device(cfg.device)
    training, validation, donor_metadata = _load_examples(donor)
    identity = {"method": NEURAL_METHOD, "config": asdict(cfg), "features": DIRECT_FEATURES,
        "examples_sha256": _sha(donor / "examples.parquet"),
        "training_selection_sha256": _sha(donor / "training_selection.csv"),
        "dataset_sha256": donor_metadata["dataset_sha256"],
        "example_feature_source_sha256": donor_metadata["source_sha256"], "source_sha256": _sources(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "torch": torch.__version__}, "device": str(device)}
    processor_path = output / "preprocessor.joblib"
    if resume:
        stored_identity = json.loads((output / "run_identity.json").read_text(encoding="utf-8"))
        if any(stored_identity.get(key) != value for key, value in identity.items()):
            raise ValueError("Direct neural resume input/config/source/runtime identity changed")
        if _sha(processor_path) != stored_identity["preprocessor_sha256"]:
            raise ValueError("Direct neural resume preprocessing changed")
        processor = joblib.load(processor_path)
        xt = processor.transform(training[DIRECT_FEATURES]).astype(np.float32)
    else:
        processor = _processor()
        xt = processor.fit_transform(training[DIRECT_FEATURES]).astype(np.float32)
        joblib.dump(processor, processor_path, compress=3)
    identity["preprocessor_sha256"] = _sha(processor_path)
    (output / "run_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    xv = processor.transform(validation[DIRECT_FEATURES]).astype(np.float32)
    yt = training[["terminal_delta_s", "average_delta_s"]].to_numpy(np.float32)
    yv = validation[["terminal_delta_s", "average_delta_s"]].to_numpy(np.float32)
    center = np.median(yt, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(yt - center), axis=0), .25)
    model = DirectPaceNet(xt.shape[1], cfg, center, scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    tx, ty = torch.tensor(xt, device=device), torch.tensor(yt, device=device)
    vx, vy = torch.tensor(xv, device=device), torch.tensor(yv, device=device)
    th = torch.tensor(training.horizon.to_numpy(np.float32), device=device)
    vh = torch.tensor(validation.horizon.to_numpy(np.float32), device=device)
    counts = training.groupby("horizon").size()
    weights = torch.tensor(training.horizon.map(counts).rdiv(len(training) / len(counts)).to_numpy(np.float32), device=device)
    history, best_state = [], None
    best, best_epoch, first_epoch, elapsed_before = float("inf"), -1, 0, 0.
    if resume:
        saved = torch.load(output / "latest.pt", map_location=device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Direct neural checkpoint identity mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_state = saved["history"], saved["best_state"]
        best, best_epoch, first_epoch = saved["best"], saved["best_epoch"], saved["epoch"] + 1
        elapsed_before = saved["elapsed_seconds"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])

    def checkpoint(epoch):
        _atomic_checkpoint(output / "latest.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "history": history, "best_state": best_state, "best": best, "best_epoch": best_epoch,
            "identity": identity, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "elapsed_seconds": elapsed_before + time.monotonic() - started})
        pd.DataFrame(history).to_csv(output / "training.csv", index=False)

    stop = "epoch_limit"
    for epoch in range(first_epoch, cfg.epochs):
        model.train()
        total_loss = 0.
        for indexes in torch.randperm(len(tx), device=device).split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            predicted = model(tx[indexes], th[indexes])
            loss_items = nn.functional.huber_loss((predicted - model.target_center) / model.target_scale,
                (ty[indexes] - model.target_center) / model.target_scale, reduction="none", delta=cfg.huber_delta)
            loss = (loss_items.mean(1) * weights[indexes]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite direct neural training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indexes)
        model.eval()
        with torch.inference_mode():
            score, terminal_mae, average_mae = _macro_score((model(vx, vh) - vy).abs(), vh)
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite direct neural validation score")
        improved = score < best - cfg.min_delta
        if improved:
            best, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        history.append({"epoch": epoch, "train_normalized_huber": total_loss / len(tx),
            "validation_macro_score_s": score, "validation_terminal_macro_mae_s": terminal_mae,
            "validation_average_pace_macro_mae_s": average_mae,
            "elapsed_seconds": elapsed_before + time.monotonic() - started})
        if improved or epoch % 5 == 0:
            checkpoint(epoch)
            print(json.dumps({"event": "direct_neural_epoch", **history[-1], "best_score_s": best}), flush=True)
        if epoch - best_epoch >= cfg.patience:
            stop = "early_stopping"
            break
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            stop = "walltime_checkpointed"
            break
    if history:
        checkpoint(history[-1]["epoch"])
    if stop == "walltime_checkpointed":
        status = {"status": stop, "last_epoch": history[-1]["epoch"], "checkpoint": str(output / "latest.pt"), "best_score_s": best}
        (output / "checkpoint_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    if best_state is None:
        raise ValueError("No finite direct neural validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        residual = model(vx, vh).cpu().numpy()
    prediction = _prediction_frame(validation, residual)
    saved = validation[["origin_row_id", "session_key", "driver_number", "start_lap", "horizon",
        "target_terminal_lap_time_s", "target_average_pace_s", "target_cumulative_time_s"]].copy()
    saved = saved.join(prediction)
    saved.to_parquet(output / "validation_predictions.parquet", index=False)
    state = {"method": NEURAL_METHOD, "input_dim": xt.shape[1], "config": asdict(cfg), "identity": identity,
             "state_dict": {name: value.detach().cpu() for name, value in best_state.items()},
             "horizons": sorted(int(h) for h in training.horizon.unique())}
    _atomic_checkpoint(output / "direct_pace_net.pt", state)
    if (_sources() != identity["source_sha256"] or _sha(donor / "examples.parquet") != identity["examples_sha256"]
            or _sha(donor / "training_selection.csv") != identity["training_selection_sha256"]):
        raise ValueError("Source/examples changed during fitting; use immutable inputs")
    report = {"kind": "direct_neural_pace", "method": NEURAL_METHOD, "identity": identity,
        "config": asdict(cfg), "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_sha256": identity["dataset_sha256"], "model_sha256": _sha(output / "direct_pace_net.pt"),
        "validation_predictions_sha256": _sha(output / "validation_predictions.parquet"),
        "training_rows": len(training), "validation_rows": len(validation), "best_epoch": best_epoch,
        "epochs_completed": len(history), "best_validation_macro_score_s": best, "stop_reason": stop,
        "target_center_s": model.target_center.cpu().tolist(), "target_scale_s": model.target_scale.cpu().tolist(),
        "selection": "minimum validation macro-horizon mean of terminal and average-pace MAE, improvement threshold in config",
        "validation": _scores(validation, prediction), "donor_tree_run": str(donor.resolve()),
        "test_status": "locked; calibration/final-test examples absent from inputs",
        "limitations": ["Overlapping, retrospectively clean unchanged-stint windows; validation used for selection.",
            "Observational continuation/survivorship selection does not identify the causal effect of choosing to stay out.",
            "Two prefix-summary heads are not a coherent sampled future trajectory; horizon1 is tied exactly.",
            "No calibrated multihorizon intervals, pit-transition validity or future-race improvement guarantee."],
        "elapsed_seconds": elapsed_before + time.monotonic() - started}
    report["validation_macro_baselines"] = {
        name: {"terminal_mae_s": float(np.mean([row[f"{name}_terminal_mae_s"] for row in report["validation"].values()])),
               "average_pace_mae_s": float(np.mean([row[f"{name}_cumulative_mae_s"] / int(h)
                                                      for h, row in report["validation"].items()]))}
        for name in ("frozen", "median3", "last_proxy", "true_last_clean")}
    reference_path = donor / "validation_predictions.parquet"
    if reference_path.exists():
        if _sha(reference_path) != donor_metadata["validation_predictions_sha256"]:
            raise ValueError("Donor tree validation prediction artifact changed")
        reference = pd.read_parquet(reference_path)
        keys = ["origin_row_id", "horizon"]
        matched = saved.merge(reference[keys + ["target_terminal_lap_time_s", "target_cumulative_time_s",
            "predicted_terminal_lap_time_s", "predicted_cumulative_time_s"]], on=keys,
            how="inner", suffixes=("", "_tree"), validate="one_to_one")
        if len(matched) != len(validation) or not np.allclose(matched.target_terminal_lap_time_s, matched.target_terminal_lap_time_s_tree, atol=1e-8, rtol=0) \
                or not np.allclose(matched.target_cumulative_time_s, matched.target_cumulative_time_s_tree, atol=1e-8, rtol=0):
            raise ValueError("Neural/tree validation windows or targets differ")
        report["matched_tree_validation"] = {str(int(h)): {
            "windows": len(group),
            "tree_terminal_mae_s": float((group.predicted_terminal_lap_time_s_tree - group.target_terminal_lap_time_s).abs().mean()),
            "tree_cumulative_mae_s": float((group.predicted_cumulative_time_s_tree - group.target_cumulative_time_s).abs().mean()),
            "neural_terminal_mae_s": float((group.predicted_terminal_lap_time_s - group.target_terminal_lap_time_s).abs().mean()),
            "neural_cumulative_mae_s": float((group.predicted_cumulative_time_s - group.target_cumulative_time_s).abs().mean())}
            for h, group in matched.groupby("horizon")}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def _prediction_frame(features: pd.DataFrame, residual: np.ndarray) -> pd.DataFrame:
    base = features.prior_clean_median_5.to_numpy(float)
    horizon = features.horizon.to_numpy(float)
    if not np.isfinite(base).all() or not np.isfinite(residual).all():
        raise ValueError("Direct neural pace baseline/output must be finite")
    if min((base + residual[:, 0]).min(), (base + residual[:, 1]).min()) <= 0:
        raise ValueError("Direct neural forecast pace must be positive")
    return pd.DataFrame({"predicted_terminal_lap_time_s": base + residual[:, 0],
        "predicted_average_pace_s": base + residual[:, 1],
        "predicted_cumulative_time_s": horizon * (base + residual[:, 1])}, index=features.index)


def _scores(features: pd.DataFrame, prediction: pd.DataFrame) -> dict:
    result = {}
    for h, group in features.groupby("horizon"):
        p = prediction.loc[group.index]
        last = np.where(group.laps_since_clean.eq(1), group.prior_lap_time, group.prior_clean_median_3)
        result[str(int(h))] = {"windows": len(group), "races": int(group.session_key.nunique()),
            "terminal_mae_s": float((p.predicted_terminal_lap_time_s - group.target_terminal_lap_time_s).abs().mean()),
            "average_pace_mae_s": float((p.predicted_average_pace_s - group.target_average_pace_s).abs().mean()),
            "cumulative_mae_s": float((p.predicted_cumulative_time_s - group.target_cumulative_time_s).abs().mean()),
            "frozen_terminal_mae_s": float((group.prior_clean_median_5 - group.target_terminal_lap_time_s).abs().mean()),
            "frozen_cumulative_mae_s": float((h * group.prior_clean_median_5 - group.target_cumulative_time_s).abs().mean()),
            "median3_terminal_mae_s": float((group.prior_clean_median_3 - group.target_terminal_lap_time_s).abs().mean()),
            "median3_cumulative_mae_s": float((h * group.prior_clean_median_3 - group.target_cumulative_time_s).abs().mean()),
            "last_proxy_terminal_mae_s": float(np.abs(last - group.target_terminal_lap_time_s.to_numpy()).mean()),
            "last_proxy_cumulative_mae_s": float(np.abs(h * last - group.target_cumulative_time_s.to_numpy()).mean()),
            "true_last_clean_terminal_mae_s": float((group.prior_clean_last - group.target_terminal_lap_time_s).abs().mean()),
            "true_last_clean_cumulative_mae_s": float((h * group.prior_clean_last - group.target_cumulative_time_s).abs().mean())}
    return result


class DirectNeuralPredictor:
    def __init__(self, model, processor, horizons, device="cpu"):
        self.device = torch.device(device)
        self.model, self.processor, self.horizons = model.to(self.device).eval(), processor, horizons

    @classmethod
    def load(cls, directory: str | Path, device="cpu"):
        path = Path(directory)
        report = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if _sha(path / "direct_pace_net.pt") != report["model_sha256"] or _sha(path / "preprocessor.joblib") != report["identity"]["preprocessor_sha256"]:
            raise ValueError("Direct neural model/preprocessor identity mismatch")
        if _sources() != report["identity"]["source_sha256"]:
            raise ValueError("Direct neural source changed; use the fitted frozen source")
        if report["identity"]["features"] != DIRECT_FEATURES:
            raise ValueError("Direct neural feature contract differs from fitted model")
        saved = torch.load(path / "direct_pace_net.pt", map_location="cpu", weights_only=False)
        if saved["method"] != NEURAL_METHOD or saved["identity"] != report["identity"]:
            raise ValueError("Direct neural checkpoint contract mismatch")
        model = DirectPaceNet(saved["input_dim"], DirectNeuralConfig(**saved["config"]))
        model.load_state_dict(saved["state_dict"])
        return cls(model, joblib.load(path / "preprocessor.joblib"), saved["horizons"], device)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if not np.isin(features.horizon.to_numpy(), self.horizons).all():
            raise ValueError("Unknown direct neural horizon")
        matrix = self.processor.transform(features[DIRECT_FEATURES]).astype(np.float32)
        with torch.inference_mode():
            residual = self.model(torch.tensor(matrix, device=self.device),
                                  torch.tensor(features.horizon.to_numpy(np.float32), device=self.device)).cpu().numpy()
        return _prediction_frame(features, residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    print(json.dumps(train_direct_neural(args.donor, args.output,
        DirectNeuralConfig(width=args.width, seed=args.seed, epochs=args.epochs, patience=args.patience,
                           device=args.device), args.resume, args.max_seconds), indent=2), flush=True)


if __name__ == "__main__":
    main()
