"""Scaling comparison: phase-only wave net vs MLP vs honest AdderNet-style net.

Same protocol for every model: 20,000 MNIST training images (fixed subset,
seed 0, same as mnist_comparison.py), full 10,000-image test set, 25 epochs,
batch 128, Adam with cosine LR decay to 10% of the initial rate.
Widths H in {16, 32, 64, 128}, seeds {0, 1}.

AdderNet note: the first attempt (mnist_comparison.py) stacked two L1-distance
layers with no normalisation and collapsed to 11.27%. The mean absolute
distance over 784 pixels concentrates tightly, so hidden activations are
almost constant across samples and the second distance layer sees almost no
signal. The original AdderNet recipe puts BatchNorm + ReLU after the adder
layer and keeps a conventional linear classifier; that is what is implemented
here. The hidden layer itself uses only subtraction, absolute value and
addition; the classifier (H x 10) multiplies, exactly as in AdderNet.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

DATA = os.environ.get(
    "MNIST_PATH", str(Path(__file__).resolve().parent / "data" / "mnist.npz")
)
EPOCHS = 25
BATCH = 128


def load_data():
    data = np.load(DATA)
    Xtr, ytr, Xte, yte = data["x_train"], data["y_train"], data["x_test"], data["y_test"]
    idx = np.random.default_rng(0).permutation(len(Xtr))[:20000]
    Xtr, ytr = Xtr[idx], ytr[idx]
    Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32) / 127.5 - 1.0
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32) / 127.5 - 1.0
    return Xtr, ytr, Xte, yte


XTR, YTR, XTE, YTE = load_data()


class Adam:
    def __init__(self, params, lr):
        self.p = params
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.lr0 = lr
        self.t = 0
        self.total = 1

    def step(self, grads):
        self.t += 1
        frac = self.t / self.total
        lr = self.lr0 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9**self.t)
            vh = self.v[i] / (1 - 0.999**self.t)
            self.p[i] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)


def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    d = p.copy()
    d[np.arange(len(y)), y] -= 1
    d /= len(y)
    return loss, d


def train(model, seed, epochs=EPOCHS, X=XTR, y=YTR):
    steps_per_epoch = int(np.ceil(len(X) / BATCH))
    model.opt.total = epochs * steps_per_epoch
    rng = np.random.default_rng(seed * 7919 + 13)
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(order), BATCH):
            j = order[i : i + BATCH]
            logits, cache = model.forward(X[j], train=True)
            _, d = softmax_ce(logits, y[j])
            model.opt.step(model.backward(cache, d))
    return model


def evaluate(model, X=XTE, y=YTE):
    ok = []
    for i in range(0, len(X), 1000):
        logits, _ = model.forward(X[i : i + 1000], train=False)
        ok.append(np.argmax(logits, 1) == y[i : i + 1000])
    return float(np.mean(np.concatenate(ok)))


# ---------------- Phase-only wave network ----------------
class PhaseNet:
    """Fixed amplitudes, learned phase offsets only. See mnist_comparison.py."""

    def __init__(self, H, seed):
        rng = np.random.default_rng(seed)
        self.H = H
        # Uniform phase init. The earlier normal(0, 0.7) init concentrates
        # phases near 0, so cos(Phi) has mean ~0.78 and the 785 waves add
        # coherently: initial logits are in the hundreds and softmax is
        # saturated. On a 2k validation split (12 epochs, H=32) uniform init
        # reached 94.20% vs 88.65% for normal(0, 0.7).
        self.params = [
            rng.uniform(-np.pi, np.pi, (785, H)).astype(np.float32),
            rng.uniform(-np.pi, np.pi, (H, 10)).astype(np.float32),
        ]
        self.opt = Adam(self.params, lr=0.01)

    def forward(self, X, train=False):
        Phi, Psi = self.params
        theta = np.pi * (X + 1) / 2
        ct = np.c_[np.cos(theta), np.ones(len(X), np.float32)]
        st = np.c_[np.sin(theta), np.zeros(len(X), np.float32)]
        cp, sp = np.cos(Phi), np.sin(Phi)
        zr = ct @ cp - st @ sp
        zi = ct @ sp + st @ cp
        n = Phi.shape[0]
        mag = np.sqrt(zr * zr + zi * zi) + 1e-8
        a = mag / np.sqrt(n)
        cq, sq = np.cos(Psi), np.sin(Psi)
        wr, wi = a @ cq, a @ sq
        logits = (wr * wr + wi * wi) / self.H
        return logits, (ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi)

    def backward(self, cache, dlogits):
        ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi = cache
        dwr = 2 * wr / self.H * dlogits
        dwi = 2 * wi / self.H * dlogits
        dPsi = -sq * (a.T @ dwr) + cq * (a.T @ dwi)
        da = dwr @ cq.T + dwi @ sq.T
        n = self.params[0].shape[0]
        dzr = da * zr / (mag * np.sqrt(n))
        dzi = da * zi / (mag * np.sqrt(n))
        dPhi = -(st.T @ dzr) * cp - (ct.T @ dzr) * sp + (ct.T @ dzi) * cp - (st.T @ dzi) * sp
        return [dPhi.astype(np.float32), dPsi.astype(np.float32)]


# ---------------- Standard MLP ----------------
class MLP:
    def __init__(self, H, seed):
        rng = np.random.default_rng(seed)
        self.params = [
            rng.normal(0, np.sqrt(2 / 784), (784, H)).astype(np.float32),
            np.zeros(H, np.float32),
            rng.normal(0, np.sqrt(2 / H), (H, 10)).astype(np.float32),
            np.zeros(10, np.float32),
        ]
        self.opt = Adam(self.params, lr=0.003)

    def forward(self, X, train=False):
        W1, b1, W2, b2 = self.params
        hpre = X @ W1 + b1
        h = np.maximum(hpre, 0)
        return h @ W2 + b2, (X, hpre, h)

    def backward(self, cache, d):
        X, hpre, h = cache
        W1, b1, W2, b2 = self.params
        dW2 = h.T @ d
        db2 = d.sum(0)
        dh = (d @ W2.T) * (hpre > 0)
        return [(X.T @ dh).astype(np.float32), dh.sum(0).astype(np.float32),
                dW2.astype(np.float32), db2.astype(np.float32)]


# ---------------- AdderNet-style network (honest recipe) ----------------
class AdderNet:
    """Hidden: a_i = -mean_j |x_j - F_ji|  (subtraction/abs/addition only),
    then BatchNorm + ReLU, then a conventional linear classifier,
    following the AdderNet paper's recipe."""

    # lr=0.02 and normal init chosen on a 2k validation split (12 epochs,
    # H=32): val 94.75%, vs 93.85% at lr=0.01 and worse for prototype init.
    def __init__(self, H, seed, lr=0.02, init="normal"):
        rng = np.random.default_rng(seed)
        self.H = H
        if init == "prototype":
            F = XTR[rng.choice(len(XTR), H, replace=False)].T.copy()
            F = (F + rng.normal(0, 0.05, F.shape)).astype(np.float32)
        else:
            F = rng.normal(0, 0.5, (784, H)).astype(np.float32)
        self.params = [
            F,
            np.ones(H, np.float32),   # BN gamma
            np.zeros(H, np.float32),  # BN beta
            rng.normal(0, np.sqrt(2 / H), (H, 10)).astype(np.float32),
            np.zeros(10, np.float32),
        ]
        self.opt = Adam(self.params, lr=lr)
        self.run_mu = np.zeros(H, np.float32)
        self.run_var = np.ones(H, np.float32)

    def _adder(self, X, F):
        B, H = len(X), F.shape[1]
        a = np.empty((B, H), np.float32)
        for s in range(0, H, 32):
            D = X[:, None, :] - F[None, :, s : s + 32].transpose(0, 2, 1)
            a[:, s : s + 32] = -np.abs(D).mean(2)
        return a

    def forward(self, X, train=False):
        F, gamma, beta, W, b = self.params
        a = self._adder(X, F)
        if train:
            mu = a.mean(0)
            var = a.var(0)
            self.run_mu = 0.9 * self.run_mu + 0.1 * mu
            self.run_var = 0.9 * self.run_var + 0.1 * var
        else:
            mu, var = self.run_mu, self.run_var
        inv = 1.0 / np.sqrt(var + 1e-5)
        xhat = (a - mu) * inv
        y = gamma * xhat + beta
        h = np.maximum(y, 0)
        return h @ W + b, (X, a, mu, var, inv, xhat, y, h)

    def backward(self, cache, d):
        X, a, mu, var, inv, xhat, y, h = cache
        F, gamma, beta, W, b = self.params
        B = len(X)
        dW = h.T @ d
        db = d.sum(0)
        dy = (d @ W.T) * (y > 0)
        dgamma = (dy * xhat).sum(0)
        dbeta = dy.sum(0)
        dxhat = dy * gamma
        # BatchNorm backward
        da = inv / B * (B * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0))
        # Adder backward: da_i/dF_ji = sign(x_j - F_ji) / 784
        dF = np.empty_like(F)
        for s in range(0, self.H, 32):
            D = X[:, None, :] - F[None, :, s : s + 32].transpose(0, 2, 1)
            dF[:, s : s + 32] = np.einsum("bi,bij->ji", da[:, s : s + 32], np.sign(D)) / 784.0
        return [dF.astype(np.float32), dgamma.astype(np.float32), dbeta.astype(np.float32),
                dW.astype(np.float32), db.astype(np.float32)]


MODELS = {"phase": PhaseNet, "mlp": MLP, "adder": AdderNet}


def grad_check():
    """Finite-difference check of AdderNet (incl. BatchNorm) gradients."""
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.7, (16, 784)).astype(np.float32)
    y = rng.integers(0, 10, 16)
    model = AdderNet(8, seed=3)
    logits, cache = model.forward(X, train=True)
    _, d = softmax_ce(logits, y)
    grads = model.backward(cache, d)
    eps = 1e-3
    worst = 0.0
    for pi, param in enumerate(model.params):
        for _ in range(12):
            idx = tuple(rng.integers(0, s) for s in param.shape)
            orig = param[idx]
            param[idx] = orig + eps
            lp, _ = softmax_ce(model.forward(X, train=True)[0], y)
            param[idx] = orig - eps
            lm, _ = softmax_ce(model.forward(X, train=True)[0], y)
            param[idx] = orig
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - grads[pi][idx]) / (abs(num) + abs(grads[pi][idx]) + 1e-6))
    print(f"adder grad check: worst relative error {worst:.4f}")


def pilot():
    """Choose the AdderNet recipe on a 2k validation split, not the test set."""
    X, y = XTR[:18000], YTR[:18000]
    Xv, yv = XTR[18000:], YTR[18000:]
    for lr in (0.002, 0.005, 0.01):
        for init in ("normal", "prototype"):
            m = AdderNet(32, seed=0, lr=lr, init=init)
            train(m, seed=0, epochs=12, X=X, y=y)
            print(f"pilot adder H=32 lr={lr} init={init}: val {evaluate(m, Xv, yv):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grad-check", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--models", default="phase,mlp,adder")
    ap.add_argument("--out", default="/home/hatch/workspace/wave-neural-network/scaling_results.json")
    args = ap.parse_args()
    if args.grad_check:
        grad_check()
        return
    if args.pilot:
        pilot()
        return
    results = {}
    for H in [int(v) for v in args.widths.split(",")]:
        for name in args.models.split(","):
            accs, times = [], []
            for seed in [int(v) for v in args.seeds.split(",")]:
                t0 = time.time()
                model = train(MODELS[name](H, seed), seed=seed)
                acc = evaluate(model)
                accs.append(acc)
                times.append(round(time.time() - t0, 1))
                print(f"H={H} {name} seed={seed}: test {acc:.4f} ({times[-1]}s)", flush=True)
            results[f"{name}_H{H}"] = {
                "params": int(sum(p.size for p in model.params)),
                "test_acc": accs,
                "mean": float(np.mean(accs)),
                "train_seconds": times,
            }
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
