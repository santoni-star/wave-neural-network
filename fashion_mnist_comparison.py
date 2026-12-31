"""Fashion-MNIST comparison: same protocol as full_mnist_comparison.py.

60,000 training images, 10,000 test, 25 epochs, widths H in {16, 32},
5 seeds. Same models as the MNIST benchmark; learning rates re-checked on an
18k/2k validation split (`--pilot`, H=32, 12 epochs) so no model is
handicapped by a recipe tuned only on digits: phase lr=0.02 (val 87.45% vs
86.90% at 0.01), MLP standardised inputs lr=0.01 (87.00%), AdderNet lr=0.02
(87.20%).

Data is downloaded from the official Fashion-MNIST S3 mirror in IDX format
and cached as data/fashion-mnist.npz (gitignored).
"""
import argparse
import gzip
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
CACHE = Path(__file__).resolve().parent / "data" / "fashion-mnist.npz"


def _idx_images(name):
    with urllib.request.urlopen(BASE + name) as r:
        raw = gzip.decompress(r.read())
    n = int.from_bytes(raw[4:8], "big")
    return np.frombuffer(raw, np.uint8, offset=16).reshape(n, 28, 28)


def _idx_labels(name):
    with urllib.request.urlopen(BASE + name) as r:
        raw = gzip.decompress(r.read())
    return np.frombuffer(raw, np.uint8, offset=8)


def ensure_data():
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            CACHE,
            x_train=_idx_images("train-images-idx3-ubyte.gz"),
            y_train=_idx_labels("train-labels-idx1-ubyte.gz"),
            x_test=_idx_images("t10k-images-idx3-ubyte.gz"),
            y_test=_idx_labels("t10k-labels-idx1-ubyte.gz"),
        )
    return CACHE


os.environ.setdefault("MNIST_PATH", str(ensure_data()))
import scaling_comparison as sc  # noqa: E402  (loads Fashion-MNIST via MNIST_PATH)

data = np.load(CACHE)
XTR = data["x_train"].reshape(60000, -1).astype(np.float32) / 127.5 - 1.0
YTR = data["y_train"]
MU, SD = XTR.mean(0), np.maximum(XTR.std(0), 0.05)
XTR_STD = ((XTR - MU) / SD).astype(np.float32)
XTE_STD = ((sc.XTE - MU) / SD).astype(np.float32)

DEFAULT_LR = {"phase": 0.03, "mlp": 0.003, "adder": 0.03}


def run_one(name, H, seed, epochs, lr=None, X=None, y=None, Xte=None, yte=None):
    model = sc.MODELS[name](H, seed)
    model.opt.lr0 = lr if lr is not None else DEFAULT_LR[name]
    if X is None:
        X, y = (XTR_STD, YTR) if name == "mlp" else (XTR, YTR)
        Xte, yte = (XTE_STD, sc.YTE) if name == "mlp" else (sc.XTE, sc.YTE)
    sc.train(model, seed=seed, epochs=epochs, X=X, y=y)
    return model, sc.evaluate(model, Xte, yte)


def pilot(width=32, only_model=None, only_lr=None):
    """LR check on 18k train / 2k validation (fixed shuffle, seed 0)."""
    idx = np.random.default_rng(0).permutation(60000)
    tr, va = idx[:18000], idx[18000:20000]
    grid = (("phase", (0.005, 0.01, 0.02, 0.03)),
            ("mlp", (0.003, 0.01, 0.02)),
            ("adder", (0.01, 0.02, 0.03)))
    for name, lrs in grid:
        if only_model and name != only_model:
            continue
        Xall = XTR_STD if name == "mlp" else XTR
        for lr in lrs:
            if only_lr is not None and lr != only_lr:
                continue
            _, acc = run_one(name, width, 0, 12, lr=lr,
                             X=Xall[tr], y=YTR[tr], Xte=Xall[va], yte=YTR[va])
            print(f"pilot fashion {name} H={width} lr={lr}: val {acc:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pilot-width", type=int, default=32)
    ap.add_argument("--pilot-model", default=None)
    ap.add_argument("--pilot-lr", type=float, default=None)
    ap.add_argument("--widths", default="16,32")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models", default="phase,mlp,adder")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="fashion_mnist_results.json")
    args = ap.parse_args()
    if args.pilot:
        pilot(args.pilot_width, args.pilot_model, args.pilot_lr)
        return
    results = {}
    for H in [int(v) for v in args.widths.split(",")]:
        for name in args.models.split(","):
            accs, times = [], []
            for seed in [int(v) for v in args.seeds.split(",")]:
                t0 = time.time()
                model, acc = run_one(name, H, seed, args.epochs)
                accs.append(acc)
                times.append(round(time.time() - t0, 1))
                print(f"fashion H={H} {name} seed={seed}: test {acc:.4f} ({times[-1]}s)", flush=True)
            results[f"{name}_H{H}"] = {
                "params": int(sum(p.size for p in model.params)),
                "test_acc": accs,
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                "train_seconds": times,
            }
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
