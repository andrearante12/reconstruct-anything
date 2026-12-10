"""Train and score the metric scale head on cached tokens (scripts/cache_scale_tokens.py).

    python scripts/train_scale_head.py                      # TUM splits; every other cache is a test set
    python scripts/train_scale_head.py --adapt seh6040_a    # also: fine-tune on that cache (test on the rest)

Methods: constant (training median), ridge regression on the mean camera token, ScaleHead on camera
tokens, ScaleHead on camera + mean patch tokens. Writes ~/ra_data/runs/scale/results.json and the
best head's weights.
"""

import argparse
import json

import numpy as np
import torch

from ra import paths
from ra.data.rgbd import TUM_SPLITS
from ra.model.scale_head import ScaleHead
from ra.scale import scale_metrics

ROOT = paths.RUNS / "scale"


def load(names) -> dict:
    parts = [dict(np.load(ROOT / "cache" / f"{n}.npz")) for n in names]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def features(data: dict, kind: str) -> torch.Tensor:
    x = data["camera"] if kind == "camera" else np.concatenate([data["camera"], data["patch"]], -1)
    return torch.from_numpy(x.astype(np.float32))


def batches(sizes: np.ndarray, batch: int, rng: np.random.Generator):
    """Index batches in which every group has the same number of frames (no padding inside a batch)."""
    out = []
    for s in np.unique(sizes):
        idx = rng.permutation(np.nonzero(sizes == s)[0])
        out += [idx[i : i + batch] for i in range(0, len(idx), batch)]
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def predict(head, x: torch.Tensor, sizes: np.ndarray) -> np.ndarray:
    head.eval()
    out = np.zeros(len(x), np.float32)
    for s in np.unique(sizes):
        idx = np.nonzero(sizes == s)[0]
        out[idx] = head(x[idx, :s].cuda()).cpu().numpy()
    return out


def fit(head, train, val, kind, epochs, lr, seed, weight_decay=0.05):
    """AdamW with L1 loss on log scale; returns the weights of the epoch with the lowest validation error."""
    rng = np.random.default_rng(seed)
    x, y = features(train, kind), torch.from_numpy(train["log_scale"].astype(np.float32))
    xv = features(val, kind)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(batches(train["size"], 64, rng)))
    best, best_state = np.inf, None
    for _ in range(epochs):
        head.train()
        for idx in batches(train["size"], 64, rng):
            s = int(train["size"][idx[0]])
            loss = (head(x[idx, :s].cuda()) - y[idx].cuda()).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        err = float(np.abs(predict(head, xv, val["size"]) - val["log_scale"]).mean())
        if err < best:
            best, best_state = err, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return best


def mean_token(data: dict) -> np.ndarray:
    mask = (np.arange(data["camera"].shape[1])[None] < data["size"][:, None])[..., None]
    return (data["camera"].astype(np.float64) * mask).sum(1) / data["size"][:, None]


def ridge(train, val):
    """Closed-form ridge regression on the standardised mean camera token; penalty picked on validation."""
    X, y = mean_token(train), train["log_scale"].astype(np.float64)
    mu, sd, y0 = X.mean(0), X.std(0) + 1e-6, y.mean()
    Z = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    best = None
    for lam in 10.0 ** np.arange(-1, 6):
        w = Vt.T @ ((S / (S**2 + lam)) * (U.T @ (y - y0)))
        f = lambda d, w=w: ((mean_token(d) - mu) / sd) @ w + y0  # noqa: E731
        err = np.abs(f(val) - val["log_scale"]).mean()
        if best is None or err < best[0]:
            best = (err, f, lam)
    return best[1], best[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--adapt", help="cache name to fine-tune on (its groups are split 80/20 for early stopping)")
    args = p.parse_args()

    cached = sorted(f.stem for f in (ROOT / "cache").glob("*.npz"))
    split = {k: [n for n in v if n in cached] for k, v in TUM_SPLITS.items()}
    train, val = load(split["train"]), load(split["val"])
    tests = {"tum_test": load(split["test"])}
    tests.update({n: load([n]) for n in cached if not any(n in v for v in TUM_SPLITS.values())})
    print({k: len(v["size"]) for k, v in {"train": train, "val": val, **tests}.items()}, flush=True)

    results = {"splits": split, "methods": {}}

    def record(method, fn):
        results["methods"][method] = {name: scale_metrics(fn(d), d["log_scale"], d["pairs"]) for name, d in tests.items()}
        print(method, {k: f"{v['scale_err_median']:.3f} / {v['within_25']:.2f}" for k, v in results["methods"][method].items()}, flush=True)

    median = float(np.median(train["log_scale"]))
    record("constant", lambda d: np.full(len(d["size"]), median, np.float32))
    f, lam = ridge(train, val)
    results["ridge_lambda"] = lam
    record("ridge_mean_camera_token", f)

    heads = {}
    for kind in ("camera", "camera+patch"):
        preds, best = [], (np.inf, None)
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            head = ScaleHead(features(val, kind).shape[-1]).cuda()
            with torch.no_grad():
                head.offset.fill_(median)
            err = fit(head, train, val, kind, args.epochs, args.lr, seed)
            preds.append({n: predict(head, features(d, kind), d["size"]) for n, d in tests.items()})
            if err < best[0]:
                best = (err, head)
            print(f"  {kind} seed {seed}: val |log error| {err:.4f}", flush=True)
        heads[kind] = best[1]
        per_seed = [{n: scale_metrics(pr[n], d["log_scale"], d["pairs"]) for n, d in tests.items()} for pr in preds]
        results["methods"][f"scale_head_{kind}"] = {n: {k: float(np.mean([s[n][k] for s in per_seed])) for k in per_seed[0][n]} for n in tests}
        print(f"scale_head_{kind}", {k: f"{v['scale_err_median']:.3f} / {v['within_25']:.2f}" for k, v in results["methods"][f"scale_head_{kind}"].items()}, flush=True)
        torch.save(best[1].state_dict(), ROOT / f"scale_head_{kind}.pt")

    if args.adapt:
        # few-shot: the same room as the remaining robot cache. Compared against a constant fitted on the same groups.
        d = tests.pop(args.adapt)
        rng = np.random.default_rng(0)
        order = rng.permutation(len(d["size"]))
        cut = int(0.8 * len(order))
        tr, va = ({k: v[i] for k, v in d.items()} for i in (order[:cut], order[cut:]))
        local = float(np.median(d["log_scale"]))
        record(f"constant_fitted_on_{args.adapt}", lambda t: np.full(len(t["size"]), local, np.float32))
        for kind, head in heads.items():
            fit(head, tr, va, kind, 30, args.lr / 10, 0)
            record(f"scale_head_{kind}_adapted_on_{args.adapt}", lambda t, h=head, k=kind: predict(h, features(t, k), t["size"]))

    (ROOT / "results.json").write_text(json.dumps(results, indent=1))
    print("->", ROOT / "results.json")


if __name__ == "__main__":
    main()
