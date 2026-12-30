"""Full-MNIST retrain: 60,000 training images, 10,000 test, 25 epochs.

Same models as scaling_comparison.py, with one correction: MLP inputs are
standardised per pixel. On raw [-1, 1] inputs (mean -0.76) most ReLUs died
(69-81% at H=16) and the MLP baseline was meaningless; standardised inputs
with lr=0.01 gave 93.75% validation at H=16 with 0% dead ReLUs.
Phase and AdderNet keep their [-1, 1] encoding.
"""
import argparse
import json
import time

import numpy as np

import scaling_comparison as sc

data = np.load(sc.DATA)
XTR = data["x_train"].reshape(60000, -1).astype(np.float32) / 127.5 - 1.0
YTR = data["y_train"]
MU, SD = XTR.mean(0), np.maximum(XTR.std(0), 0.05)
XTR_STD = ((XTR - MU) / SD).astype(np.float32)
XTE_STD = ((sc.XTE - MU) / SD).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="16,32")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--models", default="phase,mlp,adder")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="full_mnist_results.json")
    args = ap.parse_args()
    results = {}
    for H in [int(v) for v in args.widths.split(",")]:
        for name in args.models.split(","):
            accs, times = [], []
            for seed in [int(v) for v in args.seeds.split(",")]:
                model = sc.MODELS[name](H, seed)
                if name == "mlp":
                    model.opt.lr0 = 0.01
                    X, Xte = XTR_STD, XTE_STD
                else:
                    X, Xte = XTR, sc.XTE
                t0 = time.time()
                sc.train(model, seed=seed, epochs=args.epochs, X=X, y=YTR)
                acc = sc.evaluate(model, Xte, sc.YTE)
                accs.append(acc)
                times.append(round(time.time() - t0, 1))
                print(f"full H={H} {name} seed={seed}: test {acc:.4f} ({times[-1]}s)", flush=True)
            results[f"{name}_H{H}"] = {
                "params": int(sum(p.size for p in model.params)),
                "test_acc": accs,
                "mean": float(np.mean(accs)),
                "train_seconds": times,
            }
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
