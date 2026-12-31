"""Five phase-native frame variants on the CIFAR-10 pilot protocol.

Same test as cifar10_comparison.py pilot: 45k train / 5k validation,
12 epochs, base 32, depth 3 (channels 32 -> 64 -> 128, pools between),
AdamW cosine, batch 128, same augmentation. Only the phase frame changes:

v1 complex    - complex signal carried between blocks (phase not discarded)
v2 residual   - v1 + complex residual connection inside each block
v3 normgain   - v1 + per-channel normalization (BN on re/im) + learnable gain
v4 multifreq  - two harmonics (phi and 2*phi), half channels each
v5 satphase   - magnitude soft-saturated via tanh, phase preserved

Input pixels encode as unit waves exp(i*pi*(v+1)/2). A phase conv rotates
each incoming wave by a learned phase offset and adds them; the complex
sum (scaled by 1/sqrt(N), plus a reference wave) is the output signal.
Classifier: phase interference energy on the pooled complex signal.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cifar10_comparison import get_data, param_count

torch.set_num_threads(4)


class ComplexPhaseConv(nn.Module):
    """Rotate incoming complex waves by learned phases and add them."""

    def __init__(self, cin, cout, kernel=3, padding=1, harmonic=1):
        super().__init__()
        self.padding = padding
        self.harmonic = harmonic
        self.phi = nn.Parameter(
            torch.empty(cout, cin, kernel, kernel).uniform_(-math.pi, math.pi))
        self.ref = nn.Parameter(
            torch.empty(cout).uniform_(-math.pi, math.pi))
        self.n = cin * kernel * kernel + 1

    def forward(self, zr, zi):
        phi = self.phi * self.harmonic
        cp, sp = torch.cos(phi), torch.sin(phi)
        # rotate: (zr + i zi) * exp(i phi), summed over the patch
        out_r = F.conv2d(zr, cp, padding=self.padding) \
            - F.conv2d(zi, sp, padding=self.padding) \
            + torch.cos(self.ref)[None, :, None, None]
        out_i = F.conv2d(zr, sp, padding=self.padding) \
            + F.conv2d(zi, cp, padding=self.padding) \
            + torch.sin(self.ref)[None, :, None, None]
        scale = 1.0 / math.sqrt(self.n)
        return out_r * scale, out_i * scale


class Block(nn.Module):
    def __init__(self, variant, cin, cout):
        super().__init__()
        self.variant = variant
        if variant == "v4":
            half = cout // 2
            self.conv_a = ComplexPhaseConv(cin, half, harmonic=1)
            self.conv_b = ComplexPhaseConv(cin, cout - half, harmonic=2)
        else:
            self.conv = ComplexPhaseConv(cin, cout)
        if variant == "v2":
            self.conv2 = ComplexPhaseConv(cout, cout)
            self.skip = ComplexPhaseConv(cin, cout, kernel=1, padding=0) \
                if cin != cout else None
        if variant == "v3":
            self.bn_r = nn.BatchNorm2d(cout)
            self.bn_i = nn.BatchNorm2d(cout)
            self.gain = nn.Parameter(torch.ones(cout))

    def forward(self, zr, zi):
        if self.variant == "v4":
            ar, ai = self.conv_a(zr, zi)
            br, bi = self.conv_b(zr, zi)
            return torch.cat([ar, br], 1), torch.cat([ai, bi], 1)
        hr, hi = self.conv(zr, zi)
        if self.variant == "v1":
            return hr, hi
        if self.variant == "v5":
            mag = torch.sqrt(hr * hr + hi * hi + 1e-8)
            s = torch.tanh(mag) / mag
            return hr * s, hi * s
        if self.variant == "v3":
            g = self.gain[None, :, None, None]
            return self.bn_r(hr) * g, self.bn_i(hi) * g
        if self.variant == "v2":
            sr, si = (zr, zi) if self.skip is None else self.skip(zr, zi)
            hr, hi = self.conv2(hr, hi)
            return hr + sr, hi + si
        raise ValueError(self.variant)


class VariantNet(nn.Module):
    def __init__(self, variant, base=32, depth=3):
        super().__init__()
        self.variant = variant
        chans = [3] + [base * (2 ** i) for i in range(depth)]
        self.blocks = nn.ModuleList(
            Block(variant, chans[i], chans[i + 1]) for i in range(depth))
        last = chans[-1]
        self.psi = nn.Parameter(
            torch.empty(10, last).uniform_(-math.pi, math.pi))
        self.last = last

    def forward(self, x):
        theta = math.pi * (x + 1) / 2
        zr, zi = torch.cos(theta), torch.sin(theta)
        for i, block in enumerate(self.blocks):
            zr, zi = block(zr, zi)
            if i < len(self.blocks) - 1:
                zr = F.max_pool2d(zr, 2)
                zi = F.max_pool2d(zi, 2)
        zr = zr.mean(dim=(2, 3))
        zi = zi.mean(dim=(2, 3))
        cp, sp = torch.cos(self.psi), torch.sin(self.psi)
        wr = zr @ cp.T - zi @ sp.T
        wi = zr @ sp.T + zi @ cp.T
        return (wr * wr + wi * wi) / self.last


def train_eval(variant, lr, seed=0, epochs=12):
    torch.manual_seed(seed)
    train_ds, eval_ds = get_data(pilot=True)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=True,
                          num_workers=2)
    eval_dl = DataLoader(eval_ds, batch_size=256, num_workers=2)
    model = VariantNet(variant)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * len(train_dl))
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for x, y in train_dl:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in eval_dl:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return {"kind": variant, "base": 32, "depth": 3, "seed": seed,
            "epochs": epochs, "lr": lr, "pilot": True,
            "params": param_count(model), "acc": correct / total,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["v1", "v2", "v3", "v4", "v5"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = train_eval(args.variant, args.lr)
    print(json.dumps(result), flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"```json\n{json.dumps(result)}\n```\n")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
