"""Phase convolution vs standard and AdderNet-style convolution, Fashion-MNIST.

One convolutional layer, 5x5 kernels, zero padding 2 (28x28 output),
C channels, global average pooling over positions, then a classifier.
Parameter counts are matched at C=128 (~4.6k):

- phase: each filter is 25 phase offsets + a reference wave; activation is
  the interference magnitude |sum exp(i*(theta+Phi))| / sqrt(26);
  classifier is phase interference energy, as in the dense model.
- conv: standard 5x5 convolution + bias, ReLU, linear classifier.
  Inputs standardised per pixel (same correction as the MLP baseline).
- adder: -mean|x_patch - F| per position, BatchNorm + ReLU over channels,
  linear classifier (AdderNet recipe).

Protocol matches fashion_mnist_comparison.py: 60k train, 25 epochs,
batch 128, Adam cosine decay, 5 seeds. `--pilot` checks learning rates on
an 18k/2k validation split; `--grad-check` finite-differences all models.
"""
import argparse
import json
import time

import numpy as np

import fashion_mnist_comparison as fm
import scaling_comparison as sc

K = 5          # kernel size
PAD = 2
POS = 28 * 28  # output positions


def im2col(X):
    """X: (B, 784) in [-1, 1] -> patches (B*784, 25)."""
    B = len(X)
    img = X.reshape(B, 28, 28)
    xp = np.pad(img, ((0, 0), (PAD, PAD), (PAD, PAD)))
    cols = np.empty((B, 28, 28, K * K), X.dtype)
    i = 0
    for dy in range(K):
        for dx in range(K):
            cols[:, :, :, i] = xp[:, dy:dy + 28, dx:dx + 28]
            i += 1
    return cols.reshape(B * POS, K * K)


class PhaseConv:
    def __init__(self, C, seed, lr=0.02):
        rng = np.random.default_rng(seed)
        self.C = C
        self.params = [
            rng.uniform(-np.pi, np.pi, (K * K + 1, C)).astype(np.float32),
            rng.uniform(-np.pi, np.pi, (C, 10)).astype(np.float32),
        ]
        self.opt = sc.Adam(self.params, lr=lr)

    def forward(self, X, train=False):
        Phi, Psi = self.params
        B = len(X)
        patches = im2col(X)
        theta = np.pi * (patches + 1) / 2
        ct = np.c_[np.cos(theta), np.ones(len(patches), theta.dtype)]
        st = np.c_[np.sin(theta), np.zeros(len(patches), theta.dtype)]
        cp, sp = np.cos(Phi), np.sin(Phi)
        zr = ct @ cp - st @ sp
        zi = ct @ sp + st @ cp
        n = Phi.shape[0]
        mag = np.sqrt(zr * zr + zi * zi) + 1e-8
        a = (mag / np.sqrt(n)).reshape(B, POS, self.C).mean(1)  # GAP
        cq, sq = np.cos(Psi), np.sin(Psi)
        wr, wi = a @ cq, a @ sq
        logits = (wr * wr + wi * wi) / self.C
        return logits, (B, ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi)

    def backward(self, cache, dlogits):
        B, ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi = cache
        dwr = 2 * wr / self.C * dlogits
        dwi = 2 * wi / self.C * dlogits
        dPsi = -sq * (a.T @ dwr) + cq * (a.T @ dwi)
        da = dwr @ cq.T + dwi @ sq.T                       # (B, C)
        n = self.params[0].shape[0]
        da_pos = np.repeat(da / POS, POS, axis=0)          # GAP backward
        dzr = da_pos * zr / (mag * np.sqrt(n))
        dzi = da_pos * zi / (mag * np.sqrt(n))
        dPhi = -(st.T @ dzr) * cp - (ct.T @ dzr) * sp \
            + (ct.T @ dzi) * cp - (st.T @ dzi) * sp
        return [dPhi.astype(self.params[0].dtype),
                dPsi.astype(self.params[1].dtype)]


class StdConv:
    def __init__(self, C, seed, lr=0.01):
        rng = np.random.default_rng(seed)
        self.C = C
        self.params = [
            rng.normal(0, np.sqrt(2 / (K * K)), (K * K, C)).astype(np.float32),
            np.zeros(C, np.float32),
            rng.normal(0, np.sqrt(2 / C), (C, 10)).astype(np.float32),
            np.zeros(10, np.float32),
        ]
        self.opt = sc.Adam(self.params, lr=lr)

    def forward(self, X, train=False):
        W, b, W2, b2 = self.params
        B = len(X)
        patches = im2col(X)
        hpre = patches @ W + b
        h = np.maximum(hpre, 0).reshape(B, POS, self.C).mean(1)
        return h @ W2 + b2, (B, patches, hpre, h)

    def backward(self, cache, d):
        B, patches, hpre, h = cache
        W, b, W2, b2 = self.params
        dW2 = h.T @ d
        db2 = d.sum(0)
        dh = d @ W2.T
        dh_pos = np.repeat(dh / POS, POS, axis=0) * (hpre > 0)
        dW = patches.T @ dh_pos
        db = dh_pos.sum(0)
        return [dW.astype(W.dtype), db.astype(b.dtype),
                dW2.astype(W2.dtype), db2.astype(b2.dtype)]


class AdderConv:
    def __init__(self, C, seed, lr=0.02):
        rng = np.random.default_rng(seed)
        self.C = C
        self.params = [
            rng.normal(0, 0.5, (K * K, C)).astype(np.float32),
            np.ones(C, np.float32),
            np.zeros(C, np.float32),
            rng.normal(0, np.sqrt(2 / C), (C, 10)).astype(np.float32),
            np.zeros(10, np.float32),
        ]
        self.opt = sc.Adam(self.params, lr=lr)
        self.run_mu = np.zeros(C, np.float32)
        self.run_var = np.ones(C, np.float32)

    def _adder(self, patches, F):
        out = np.empty((len(patches), F.shape[1]),
                       np.result_type(patches, F))
        for s in range(0, len(patches), 8192):
            D = patches[s:s + 8192, None, :] - F.T[None]
            out[s:s + 8192] = -np.abs(D).mean(2)
        return out

    def forward(self, X, train=False):
        F, gamma, beta, W, b = self.params
        B = len(X)
        patches = im2col(X)
        a = self._adder(patches, F)
        if train:
            mu, var = a.mean(0), a.var(0)
            self.run_mu = 0.9 * self.run_mu + 0.1 * mu
            self.run_var = 0.9 * self.run_var + 0.1 * var
        else:
            mu, var = self.run_mu, self.run_var
        inv = 1.0 / np.sqrt(var + 1e-5)
        xhat = (a - mu) * inv
        y = gamma * xhat + beta
        h = np.maximum(y, 0).reshape(B, POS, self.C).mean(1)
        return h @ W + b, (B, patches, a, mu, var, inv, xhat, y, h)

    def backward(self, cache, d):
        B, patches, a, mu, var, inv, xhat, y, h = cache
        F, gamma, beta, W, b = self.params
        N = len(patches)
        dW = h.T @ d
        db = d.sum(0)
        dh = d @ W.T
        dy = np.repeat(dh / POS, POS, axis=0) * (y > 0)
        dgamma = (dy * xhat).sum(0)
        dbeta = dy.sum(0)
        dxhat = dy * gamma
        da = inv / N * (N * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0))
        dF = np.zeros_like(F)
        for s in range(0, N, 8192):
            D = patches[s:s + 8192, None, :] - F.T[None]
            dF += np.einsum("bc,bck->kc", da[s:s + 8192], np.sign(D)) / (K * K)
        return [dF.astype(F.dtype), dgamma.astype(gamma.dtype),
                dbeta.astype(beta.dtype), dW.astype(W.dtype),
                db.astype(b.dtype)]


MODELS = {"phaseconv": PhaseConv, "conv": StdConv, "adderconv": AdderConv}
DEFAULT_LR = {"phaseconv": 0.1, "conv": 0.08, "adderconv": 0.05}


def data_for(name):
    if name == "conv":
        return fm.XTR_STD, fm.YTR, fm.XTE_STD, sc.YTE
    return fm.XTR, fm.YTR, sc.XTE, sc.YTE


def run_one(name, C, seed, epochs, lr=None, X=None, y=None, Xte=None, yte=None):
    model = MODELS[name](C, seed, lr=lr if lr is not None else DEFAULT_LR[name])
    if X is None:
        X, y, Xte, yte = data_for(name)
    sc.train(model, seed=seed, epochs=epochs, X=X, y=y)
    return model, sc.evaluate(model, Xte, yte)


def pilot(channels=128, only_model=None, only_lr=None):
    idx = np.random.default_rng(0).permutation(60000)
    tr, va = idx[:18000], idx[18000:20000]
    grid = (("phaseconv", (0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2)),
            ("conv", (0.003, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)),
            ("adderconv", (0.01, 0.02, 0.03, 0.04, 0.05, 0.08)))
    for name, lrs in grid:
        if only_model and name != only_model:
            continue
        Xall, yall, _, _ = data_for(name)
        for lr in lrs:
            if only_lr is not None and lr != only_lr:
                continue
            _, acc = run_one(name, channels, 0, 12, lr=lr,
                             X=Xall[tr], y=yall[tr], Xte=Xall[va], yte=yall[va])
            print(f"pilot fashion {name} C={channels} lr={lr}: val {acc:.4f}", flush=True)


def grad_check():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.7, (8, 784))  # float64, see below
    y = rng.integers(0, 10, 8)
    for name, cls in MODELS.items():
        model = cls(8, seed=3)
        # Float64 throughout: in float32 a 1e-4 finite-difference step is
        # below the loss noise floor (worst rel. error ~0.999 for every
        # model), while a 1e-3 step crosses |x-F| kinks in the adder
        # filter and fakes a ~1.0 error on F alone. Float64 + eps=1e-6
        # avoids both.
        model.params = [p.astype(np.float64) for p in model.params]
        logits, cache = model.forward(X, train=True)
        _, d = sc.softmax_ce(logits, y)
        grads = model.backward(cache, d)
        eps = 1e-6
        worst = 0.0
        for pi, param in enumerate(model.params):
            worst_p = 0.0
            for _ in range(8):
                idx = tuple(rng.integers(0, s) for s in param.shape)
                orig = param[idx]
                param[idx] = orig + eps
                lp, _ = sc.softmax_ce(model.forward(X, train=True)[0], y)
                param[idx] = orig - eps
                lm, _ = sc.softmax_ce(model.forward(X, train=True)[0], y)
                param[idx] = orig
                num = (lp - lm) / (2 * eps)
                err = abs(num - grads[pi][idx]) \
                    / (abs(num) + abs(grads[pi][idx]) + 1e-6)
                worst = max(worst, err)
                worst_p = max(worst_p, err)
            print(f"{name} grad check param {pi} shape {param.shape}: "
                  f"worst relative error {worst_p:.4f}", flush=True)
        print(f"{name} grad check: worst relative error {worst:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--grad-check", action="store_true")
    ap.add_argument("--pilot-model", default=None)
    ap.add_argument("--pilot-lr", type=float, default=None)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models", default="phaseconv,conv,adderconv")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="phase_conv_results.json")
    args = ap.parse_args()
    if args.grad_check:
        grad_check()
        return
    if args.pilot:
        pilot(args.channels, args.pilot_model, args.pilot_lr)
        return
    results = {}
    for name in args.models.split(","):
        accs, times = [], []
        for seed in [int(v) for v in args.seeds.split(",")]:
            t0 = time.time()
            model, acc = run_one(name, args.channels, seed, args.epochs)
            accs.append(acc)
            times.append(round(time.time() - t0, 1))
            print(f"fashion {name} C={args.channels} seed={seed}: test {acc:.4f} ({times[-1]}s)", flush=True)
        results[f"{name}_C{args.channels}"] = {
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
