"""Leave-one-domain-out training for domain generalization (ERM, CORAL, Mixup, GroupDRO, VREx).

Expects one ImageFolder per domain:  <root>/<dataset>/<domain>/<class>/*.jpg
Writes the accuracy of every method on every held-out domain to a JSON file, from which the
per-domain gains over ERM are passed to next_domain.py.

    python train_dg.py --root data --dataset PACS --methods erm coral --seeds 0 1 2
    python train_dg.py --smoke
"""
import argparse
import copy
import itertools
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from next_domain import next_domain


def loaders(root, dataset, domains, bs, seed, size, smoke=False):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr = transforms.Compose([transforms.RandomResizedCrop(size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                             transforms.ColorJitter(0.3, 0.3, 0.3, 0.3), transforms.RandomGrayscale(),
                             transforms.ToTensor(), norm])
    te = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])
    out = {}
    for i, d in enumerate(domains):
        if smoke:
            full_tr = datasets.FakeData(64, (3, size, size), 3, transforms.ToTensor(), random_offset=i * 64)
            full_te = full_tr
        else:
            path = os.path.join(root, dataset, d)
            full_tr, full_te = datasets.ImageFolder(path, tr), datasets.ImageFolder(path, te)
        idx = np.random.default_rng(seed).permutation(len(full_tr))
        k = int(0.8 * len(idx))
        g = torch.Generator().manual_seed(seed + i)
        out[d] = dict(train=DataLoader(Subset(full_tr, idx[:k]), bs, shuffle=True, drop_last=True,
                                       num_workers=0 if smoke else 4, generator=g),
                      val=DataLoader(Subset(full_te, idx[k:]), 128),
                      test=DataLoader(full_te, 128, num_workers=0 if smoke else 4))
    return out


def endless(loader):
    while True:
        yield from loader


def build(arch, n_classes, pretrained):
    w = "IMAGENET1K_V1" if pretrained else None
    net = getattr(models, arch)(weights=w)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, nn.Linear(dim, n_classes)


def coral(a, b):
    ma, mb = a.mean(0, keepdim=True), b.mean(0, keepdim=True)
    ca = (a - ma).T @ (a - ma) / (len(a) - 1)
    cb = (b - mb).T @ (b - mb) / (len(b) - 1)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


def objective(method, body, head, xs, ys, state, rng):
    n = len(xs)
    if method == "erm":
        return F.cross_entropy(head(body(torch.cat(xs))), torch.cat(ys))
    if method == "coral":
        f = [body(x) for x in xs]
        ce = sum(F.cross_entropy(head(fi), y) for fi, y in zip(f, ys)) / n
        pen = sum(coral(f[i], f[j]) for i, j in itertools.combinations(range(n), 2))
        return ce + pen / (n * (n - 1) / 2)
    if method == "mixup":
        perm, loss = rng.permutation(n), 0.0
        for k in range(n):
            i, j = perm[k], perm[(k + 1) % n]
            lam = float(rng.beta(0.2, 0.2))
            out = head(body(lam * xs[i] + (1 - lam) * xs[j]))
            loss = loss + lam * F.cross_entropy(out, ys[i]) + (1 - lam) * F.cross_entropy(out, ys[j])
        return loss / n
    losses = torch.stack([F.cross_entropy(head(body(x)), y) for x, y in zip(xs, ys)])
    if method == "groupdro":
        state["q"] = state["q"] * torch.exp(0.01 * losses.detach())
        state["q"] = state["q"] / state["q"].sum()
        return (state["q"] * losses).sum()
    if method == "vrex":
        lam = 1.0 if state["step"] < 500 else 10.0
        return losses.mean() + lam * ((losses - losses.mean()) ** 2).mean()
    raise ValueError(method)


@torch.no_grad()
def accuracy(body, head, loader, dev):
    body.eval()
    hit = tot = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        hit += (head(body(x)).argmax(1) == y).sum().item()
        tot += len(y)
    body.train()
    return hit / tot


def train_fold(method, data, sources, target, args, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    body, head = build(args.arch, args.classes, not args.smoke)
    body, head = body.to(dev), head.to(dev)
    params = list(body.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=0.0)
    ema_b, ema_h = copy.deepcopy(body), copy.deepcopy(head)
    its = [endless(data[d]["train"]) for d in sources]
    state = {"q": torch.full((len(sources),), 1 / len(sources), device=dev), "step": 0}
    for step in range(args.steps):
        state["step"] = step
        batch = [next(it) for it in its]
        xs = [x.to(dev) for x, _ in batch]
        ys = [y.to(dev) for _, y in batch]
        loss = objective(method, body, head, xs, ys, state, rng)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for e, p in zip(list(ema_b.parameters()) + list(ema_h.parameters()), params):
                e.mul_(args.ema).add_(p, alpha=1 - args.ema)
            for e, b in zip(ema_b.buffers(), body.buffers()):
                e.copy_(b)
    return {"test": accuracy(body, head, data[target]["test"], dev),
            "test_ema": accuracy(ema_b, ema_h, data[target]["test"], dev),
            "val": float(np.mean([accuracy(body, head, data[d]["val"], dev) for d in sources]))}


DOMAINS = {"PACS": ["art_painting", "cartoon", "photo", "sketch"],
           "VLCS": ["Caltech101", "LabelMe", "SUN09", "VOC2007"],
           "OfficeHome": ["Art", "Clipart", "Product", "Real World"],
           "TerraIncognita": ["location_100", "location_38", "location_43", "location_46"]}
CLASSES = {"PACS": 7, "VLCS": 5, "OfficeHome": 65, "TerraIncognita": 10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--dataset", default="PACS")
    ap.add_argument("--methods", nargs="+", default=["erm", "coral"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.arch, args.steps, args.bs, args.size, args.seeds = "resnet18", 3, 8, 32, [0]
        doms, args.classes = ["d0", "d1", "d2", "d3"], 3
    else:
        doms, args.classes = DOMAINS[args.dataset], CLASSES[args.dataset]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    res = {}
    for seed in args.seeds:
        data = loaders(args.root, args.dataset, doms, args.bs, seed, args.size, args.smoke)
        for target in doms:
            sources = [d for d in doms if d != target]
            for m in args.methods:
                r = train_fold(m, data, sources, target, args, seed, dev)
                res.setdefault(m, {}).setdefault(target, []).append(r)
                print(f"seed {seed}  target {target:14s} {m:9s} test {r['test']:.4f}  ema {r['test_ema']:.4f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)

    if "erm" in res:
        for m in res:
            if m == "erm":
                continue
            g = [100 * (np.mean([r["test_ema"] for r in res[m][d]]) - np.mean([r["test_ema"] for r in res["erm"][d]]))
                 for d in doms]
            (lo, hi), p = next_domain(g, 0.9)
            print(f"{m} vs erm: gains {np.round(g, 2)}  90% range [{lo:+.2f}, {hi:+.2f}]  P(win) {p:.2f}")


if __name__ == "__main__":
    main()
