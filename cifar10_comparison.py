"""CIFAR-10 depth/width scaling: phase conv vs standard conv vs AdderNet.

Three blocks of 3x3 convolutions with max-pooling between them
(32 -> 16 -> 8), channels base -> 2*base -> 4*base, global average
pooling, classifier. Depth ablation uses 1/2/3 blocks; width ablation
scales base channels. Parameter budgets are matched approximately:
phase filters hold one phase per kernel element plus a reference wave,
the classifier is phase interference energy as in the dense model.

Phase encoding: pixel/activation value v in [-1, 1] maps to a wave
exp(i*pi*(v+1)/2). Each phase conv adds waves with learned phase
offsets; the block output is the interference magnitude rescaled to
[-1, 1] via 2*tanh(a/sqrt(N)) - 1 before the next encoding.

Protocol: 45k train / 5k validation for pilots (12 epochs), full 50k
train for the main matrix, 10k test, AdamW cosine, batch 128, light
augmentation (random crop with padding + horizontal flip) for all.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.set_num_threads(4)


class PhaseConv2d(nn.Module):
    def __init__(self, cin, cout, kernel=3, padding=1):
        super().__init__()
        self.padding = padding
        self.phi = nn.Parameter(
            torch.empty(cout, cin, kernel, kernel).uniform_(-math.pi, math.pi))
        self.ref = nn.Parameter(
            torch.empty(cout).uniform_(-math.pi, math.pi))
        self.n = cin * kernel * kernel + 1

    def forward(self, x):  # x in [-1, 1]
        theta = math.pi * (x + 1) / 2
        ct, st = torch.cos(theta), torch.sin(theta)
        cp, sp = torch.cos(self.phi), torch.sin(self.phi)
        zr = F.conv2d(ct, cp, padding=self.padding) \
            - F.conv2d(st, sp, padding=self.padding) \
            + torch.cos(self.ref)[None, :, None, None]
        zi = F.conv2d(ct, sp, padding=self.padding) \
            + F.conv2d(st, cp, padding=self.padding) \
            + torch.sin(self.ref)[None, :, None, None]
        mag = torch.sqrt(zr * zr + zi * zi + 1e-8) / math.sqrt(self.n)
        return 2 * torch.tanh(mag) - 1


class PhaseClassifier(nn.Module):
    def __init__(self, cin, classes=10):
        super().__init__()
        self.psi = nn.Parameter(
            torch.empty(classes, cin).uniform_(-math.pi, math.pi))
        self.cin = cin

    def forward(self, a):  # a in [-1, 1], (B, cin)
        theta = math.pi * (a + 1) / 2
        ct, st = torch.cos(theta), torch.sin(theta)
        cp, sp = torch.cos(self.psi), torch.sin(self.psi)
        wr = ct @ cp.T - st @ sp.T
        wi = ct @ sp.T + st @ cp.T
        return (wr * wr + wi * wi) / self.cin


class AdderConv2d(nn.Module):
    """-mean|x_patch - F| per position (AdderNet), unfold implementation."""

    def __init__(self, cin, cout, kernel=3, padding=1):
        super().__init__()
        self.padding = padding
        self.kernel = kernel
        self.weight = nn.Parameter(torch.randn(cout, cin, kernel, kernel) * 0.5)

    def forward(self, x):
        B, C, H, W = x.shape
        patches = F.unfold(x, self.kernel, padding=self.padding)
        patches = patches.view(B, C * self.kernel * self.kernel, H * W)
        f = self.weight.view(self.weight.shape[0], -1)
        # chunk over positions to bound memory
        outs = []
        for s in range(0, H * W, 256):
            d = patches[:, :, s:s + 256].unsqueeze(1) - f[None, :, :, None]
            outs.append(-d.abs().mean(2))
        return torch.cat(outs, dim=2).view(B, -1, H, W)


def make_block(kind, cin, cout):
    if kind == "phase":
        return nn.Sequential(PhaseConv2d(cin, cout))
    if kind == "conv":
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                             nn.BatchNorm2d(cout), nn.ReLU())
    if kind == "adder":
        return nn.Sequential(AdderConv2d(cin, cout),
                             nn.BatchNorm2d(cout), nn.ReLU())
    raise ValueError(kind)


class Net(nn.Module):
    def __init__(self, kind, base=32, depth=3):
        super().__init__()
        self.kind = kind
        chans = [3] + [base * (2 ** i) for i in range(depth)]
        blocks = []
        for i in range(depth):
            blocks.append(make_block(kind, chans[i], chans[i + 1]))
            if i < depth - 1:
                blocks.append(nn.MaxPool2d(2))
        self.blocks = nn.Sequential(*blocks)
        last = chans[-1]
        self.head = PhaseClassifier(last) if kind == "phase" \
            else nn.Linear(last, 10)

    def forward(self, x):
        h = self.blocks(x)
        h = h.mean(dim=(2, 3))
        return self.head(h)


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def get_data(pilot=False):
    aug = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    plain = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train = datasets.CIFAR10("data", train=True, download=True, transform=aug)
    test = datasets.CIFAR10("data", train=False, download=True, transform=plain)
    if pilot:
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(train), generator=g).tolist()
        val = datasets.CIFAR10("data", train=True, download=True, transform=plain)
        return Subset(train, idx[:45000]), Subset(val, idx[45000:])
    return train, test


def train_eval(kind, base, depth, seed, epochs, lr, pilot=False):
    torch.manual_seed(seed)
    train_ds, eval_ds = get_data(pilot=pilot)
    train_dl = DataLoader(train_ds, batch_size=128, shuffle=True,
                          num_workers=2)
    eval_dl = DataLoader(eval_ds, batch_size=256, num_workers=2)
    model = Net(kind, base=base, depth=depth)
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
    return {"kind": kind, "base": base, "depth": depth, "seed": seed,
            "epochs": epochs, "lr": lr, "pilot": pilot,
            "params": param_count(model), "acc": correct / total,
            "seconds": round(time.time() - t0, 1)}


DEFAULT_LR = {"phase": 0.01, "conv": 0.003, "adder": 0.01}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--kind", default="phase")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.kind]
    epochs = 12 if args.pilot else args.epochs
    result = train_eval(args.kind, args.base, args.depth, args.seed,
                        epochs, lr, pilot=args.pilot)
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
