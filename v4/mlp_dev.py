"""Third model family: small MLP (torch, GPU) on V6 features, L1 loss on the last-lap residual.
48-race walk-forward; then blends with V6E dev predictions."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
import v6  # noqa: E402

HERE = Path(__file__).resolve().parent
FRESH = len(sys.argv) > 1 and sys.argv[1] == "fresh"
OUT = HERE / "dev_v5" / ("mlp_v6_fresh.parquet" if FRESH else "mlp_v6.parquet")
recipe = json.loads((HERE / "frozen_recipe_v6.json").read_text(encoding="utf-8"))
cfg = recipe["config"]
if FRESH:
    import v8
    cfg = {**cfg, "extra_numeric": cfg["extra_numeric"] + v8.V8_FEATURES}
num, cats = L.feature_lists(cfg)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def design(train, test):
    med = train[num].median()
    q1, q99 = train[num].quantile(.01), train[num].quantile(.99)
    def mat(f):
        x = f[num].clip(q1, q99, axis=1)
        miss = x.isna().astype(np.float32).to_numpy()
        x = x.fillna(med)
        return x, miss
    xtr, mtr = mat(train)
    mu, sd = xtr.mean(), xtr.std().replace(0, 1)
    parts_tr, parts_te = [((xtr - mu) / sd).to_numpy(np.float32), mtr], []
    xte, mte = mat(test)
    parts_te = [((xte - mu) / sd).to_numpy(np.float32), mte]
    for c in cats:
        levels = sorted(train[c].astype(str).unique())
        idx = {v: i for i, v in enumerate(levels)}
        for frame, parts in ((train, parts_tr), (test, parts_te)):
            oh = np.zeros((len(frame), len(levels)), np.float32)
            codes = frame[c].astype(str).map(idx)
            ok = codes.notna().to_numpy()
            oh[np.where(ok)[0], codes[ok].astype(int).to_numpy()] = 1
            parts.append(oh)
    return np.hstack(parts_tr), np.hstack(parts_te)


def fit_predict(train, test, seed=17, epochs=25):
    torch.manual_seed(seed)
    xtr, xte = design(train, test)
    ytr = (train.target_lap_time.to_numpy(float) - L.base_values(train, cfg)).astype(np.float32)
    clip = np.quantile(np.abs(ytr), .995)
    ytr = np.clip(ytr, -clip, clip)
    model = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(.1),
                                torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * int(np.ceil(len(xtr) / 512)))
    X, Y = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = torch.nn.functional.l1_loss(model(X[b]).squeeze(1), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor(xte, device=dev)).squeeze(1).cpu().numpy()
    return L.base_values(test, cfg) + p


if not OUT.exists():
    if FRESH:
        o, x = v8.build_v8(L.ORIGINAL, "original"), v8.build_v8(L.EXTERNAL, "external2026")
    else:
        o, x = v6.build_v6(L.ORIGINAL, "original"), v6.build_v6(L.EXTERNAL, "external2026")
    feat = pd.concat([o, x], ignore_index=True)
    elig = feat.loc[feat.target_eligible].copy()
    races = L.race_order(o)[-29:] + L.race_order(x)
    preds = []
    t0 = time.perf_counter()
    for r in races:
        te = elig.loc[elig.session_key.eq(r)]
        if te.empty:
            continue
        tr = elig.loc[elig.session_date < te.session_date.min()]
        preds.append(te[["row_id", "session_key", "target_lap_time"]].assign(prediction=fit_predict(tr, te)))
    pd.concat(preds, ignore_index=True).to_parquet(OUT, index=False)
    print(f"mlp walk-forward done in {time.perf_counter() - t0:.0f}s", flush=True)
m = pd.read_parquet(OUT).rename(columns={"prediction": "mlp"})
e = pd.read_parquet(HERE / "dev_v5" / "v6e_blend.parquet")[["row_id", "prediction"]].rename(columns={"prediction": "v6e"})
d = m.merge(e, on="row_id")
is26 = d.session_key > 11000
for w in (0, .15, .25, .33, 1):
    p = (1 - w) * d.v6e + w * d.mlp
    err = (d.target_lap_time - p).abs()
    print(f"w_mlp={w}: all {err.mean():.5f} orig {err[~is26].mean():.5f} 2026 {err[is26].mean():.5f}")
d["b"] = .75 * d.v6e + .25 * d.mlp
print("blend25 - v6e bootstrap:", L.race_bootstrap(d, "b", "v6e"))
