"""GPU tabular pace experiments, using the same causal inputs and race splits.

Validation selects epochs; calibration/test never drive optimization. Checkpoints
contain optimizer state, RNG state and dataset fingerprint for faithful resume.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn

from .forecast import FEATURES, assign_splits, build_features, make_preprocessor, metrics


@dataclass
class NeuralConfig:
    seed: int = 42
    width: int = 128
    depth: int = 3
    dropout: float = .1
    learning_rate: float = .001
    weight_decay: float = .01
    batch_size: int = 1024
    epochs: int = 300
    patience: int = 35
    loss: str = "huber"
    device: str = "auto"


class PaceNet(nn.Module):
    def __init__(self, input_dim: int, config: NeuralConfig):
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for _ in range(config.depth):
            layers.extend([nn.Linear(current, config.width), nn.SiLU(), nn.Dropout(config.dropout)])
            current = config.width
        layers.append(nn.Linear(current, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def train_neural(data_path: str | Path, output_dir: str | Path,
                 config: NeuralConfig | None = None, resume: bool = False,
                 max_seconds: float | None = None) -> dict:
    config = config or NeuralConfig()
    call_started = time.monotonic()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Completed neural run exists; use a new output directory")
    if config.loss not in {"huber", "mae", "mse"}:
        raise ValueError("loss must be huber, mae or mse")
    dataset_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    torch.set_num_threads(2)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else "cpu" if config.device == "auto" else config.device)
    raw = pd.read_parquet(data_path)
    features = assign_splits(build_features(raw), raw)
    eligible = features[features["target_eligible"]].copy()
    train = eligible[eligible["split"] == "train"]
    validation = eligible[eligible["split"] == "validation"]
    identity = {"dataset_sha256": dataset_hash, "config": asdict(config), "features": FEATURES,
                "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in ["forecast.py", "neural.py"]},
                "versions": {"torch": torch.__version__, "sklearn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__}, "device": str(device)}
    processor_path = output / "preprocessor.joblib"
    if resume:
        previous_identity = json.loads((output / "run_identity.json").read_text(encoding="utf-8"))
        if any(previous_identity.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume source, features, versions, device or experiment identity changed")
        processor_hash = hashlib.sha256(processor_path.read_bytes()).hexdigest()
        if processor_hash != previous_identity["preprocessor_sha256"]:
            raise ValueError("Resume preprocessor artifact changed")
        processor = joblib.load(processor_path)
        xt = processor.transform(train[FEATURES]).astype(np.float32)
    else:
        processor = make_preprocessor(scale=True)
        xt = processor.fit_transform(train[FEATURES]).astype(np.float32)
        joblib.dump(processor, processor_path, compress=3)
    identity["preprocessor_sha256"] = hashlib.sha256(processor_path.read_bytes()).hexdigest()
    (output / "run_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    xv = processor.transform(validation[FEATURES]).astype(np.float32)
    yt = (train["target_lap_time"] - train["prior_clean_median_5"]).to_numpy(np.float32)
    yv = (validation["target_lap_time"] - validation["prior_clean_median_5"]).to_numpy(np.float32)
    # Limit extreme historical residuals through robust loss, not label clipping.
    tx, ty = torch.tensor(xt, device=device), torch.tensor(yt, device=device)
    vx, vy = torch.tensor(xv, device=device), torch.tensor(yv, device=device)
    model = PaceNet(xt.shape[1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = {"huber": nn.HuberLoss(delta=.5), "mae": nn.L1Loss(), "mse": nn.MSELoss()}[config.loss]
    history: list[dict] = []
    best, best_epoch, start_epoch = float("inf"), -1, 0
    best_state = None
    checkpoint_path = output / "latest.pt"
    if resume:
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if saved["dataset_sha256"] != dataset_hash or saved["config"] != asdict(config) or saved.get("identity") != identity:
            raise ValueError("Resume requires identical dataset and experiment configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best, best_epoch = saved["history"], saved["best"], saved["best_epoch"]
        best_state, start_epoch = saved["best_state"], saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
    elapsed_before = float(history[-1]["elapsed_seconds"]) if history else 0.
    before = time.monotonic()
    def save_checkpoint(epoch: int) -> None:
        temporary = output / "latest.tmp.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best": best, "best_epoch": best_epoch, "best_state": best_state, "history": history,
                    "config": asdict(config), "dataset_sha256": dataset_hash, "identity": identity,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, temporary)
        temporary.replace(checkpoint_path)
        pd.DataFrame(history).to_csv(output / "training.csv", index=False)

    stopping_reason = "epoch_limit"
    for epoch in range(start_epoch, config.epochs):
        model.train()
        order = torch.randperm(len(tx), device=device)
        loss_total = 0.
        for index in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tx[index]), ty[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_total += float(loss.detach()) * len(index)
        model.eval()
        with torch.no_grad():
            validation_mae = float((model(vx) - vy).abs().mean())
        if validation_mae < best - .0001:
            best, best_epoch = validation_mae, epoch
            best_state = copy.deepcopy(model.state_dict())
        history.append({"epoch": epoch, "train_loss": loss_total / len(tx), "validation_mae_s": validation_mae,
                        "elapsed_seconds": elapsed_before + time.monotonic() - before})
        if epoch % 10 == 0 or epoch == config.epochs - 1:
            save_checkpoint(epoch)
            print(json.dumps({"event": "neural_epoch", **history[-1], "best_validation_mae_s": best}), flush=True)
        if epoch - best_epoch >= config.patience:
            stopping_reason = "early_stopping"
            break
        if max_seconds is not None and time.monotonic() - call_started >= max_seconds:
            stopping_reason = "walltime_checkpointed"
            break
    if history:
        save_checkpoint(history[-1]["epoch"])
    if stopping_reason == "walltime_checkpointed":
        status = {"status": stopping_reason, "last_epoch": history[-1]["epoch"],
                  "best_validation_mae_s": best, "checkpoint": str(checkpoint_path), "identity": identity}
        (output / "checkpoint_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        residual = model(vx).cpu().numpy()
    point = validation["prior_clean_median_5"].to_numpy(float) + residual
    y = validation["target_lap_time"].to_numpy(float)
    torch.save({"state_dict": {name: value.cpu() for name, value in best_state.items()}, "input_dim": xt.shape[1],
                "config": asdict(config), "features": FEATURES, "dataset_sha256": dataset_hash,
                "identity": identity}, output / "pace_net.pt")
    predictions = validation[["row_id", "session_key", "driver_number", "lap_number", "target_lap_time", "prior_clean_median_5"]].copy()
    predictions["prediction"] = point
    predictions.to_parquet(output / "validation_predictions.parquet", index=False)
    report = {"kind": "neural_pace", "config": asdict(config), "dataset_sha256": dataset_hash, "identity": identity,
              "model_sha256": hashlib.sha256((output / "pace_net.pt").read_bytes()).hexdigest(),
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "train_rows": len(train), "validation_rows": len(validation), "best_epoch": best_epoch,
              "epochs_completed": len(history), "stopping_reason": stopping_reason, "validation": metrics(y, point),
              "baseline": metrics(y, validation["prior_clean_median_5"].to_numpy(float)),
              "test_status": "locked; not evaluated", "elapsed_seconds": elapsed_before + time.monotonic() - before}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--loss", choices=["huber", "mae", "mse"], default="huber")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    report = train_neural(args.data, args.output, NeuralConfig(seed=args.seed, width=args.width, depth=args.depth,
                         epochs=args.epochs, loss=args.loss, device=args.device), args.resume, args.max_seconds)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
