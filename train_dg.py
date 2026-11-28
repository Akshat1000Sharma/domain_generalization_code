"""Leave-one-domain-out training of DG methods; each fold model is also tested on domains outside the benchmark.

    python train_dg.py --dataset PACS --methods erm coral mixup --seeds 0 1 2
    python train_dg.py --dataset TerraIncognita --domains location_38 location_43 location_46 location_100 \
                       --external location_0 location_7 --methods erm dsu dsu_t coral
    python train_dg.py --smoke
"""
import argparse
import copy
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

import datasets as dsets
from dg_methods import ALGORITHMS, build
from next_domain import next_domain


def backbone(arch, pretrained, freeze_below=None):
    w = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2", "vit_b_16": "IMAGENET1K_V1"}[arch] if pretrained else None
    net = getattr(models, arch)(weights=w)
    if arch.startswith("vit"):
        dim = net.heads.head.in_features
        net.heads = nn.Identity()
        if freeze_below:
            for p in net.conv_proj.parameters():
                p.requires_grad = False
            for blk in net.encoder.layers[:freeze_below]:
                for p in blk.parameters():
                    p.requires_grad = False
        return net, dim
    dim = net.fc.in_features
    net.fc = nn.Identity()
    if freeze_below:
        for name in ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"][:freeze_below]:
            for p in getattr(net, name).parameters():
                p.requires_grad = False
    return net, dim


def freeze_bn(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


class EMA:
    def __init__(self, model, decay):
        self.decay, self.model = decay, copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


@torch.no_grad()
def evaluate(model, loader, dev, amp):
    model.eval()
    hit = tot = 0
    nll = 0.0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            out = model(x).float()
        hit += (out.argmax(1) == y).sum().item()
        nll += nn.functional.cross_entropy(out, y, reduction="sum").item()
        tot += len(y)
    model.train()
    return hit / tot, nll / tot


def train_fold(method, data, sources, targets, args, seed, dev):
    torch.manual_seed(seed)
    feat, dim = backbone(args.arch, not args.smoke, args.freeze)
    algo = build(method, feat, nn.Linear(dim, args.n_classes), len(sources), seed=seed).to(dev)
    params = [p for p in algo.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)
    ema = EMA(algo, args.ema)
    its = [dsets.endless(data[d]["train"]) for d in sources]
    amp = dev == "cuda" and args.bf16
    algo.train()
    if args.freeze_bn:
        freeze_bn(algo)
    curve, t0 = [], time.time()
    for step in range(args.steps):
        batch = [next(it) for it in its]
        xs = [x.to(dev, non_blocking=True) for x, _ in batch]
        ys = [y.to(dev, non_blocking=True) for _, y in batch]
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            loss = algo.loss(xs, ys, step)
        opt.zero_grad(set_to_none=True)
        loss.float().backward()
        if args.clip:
            nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        ema.update(algo)
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            curve.append((step + 1, float(loss)))
    rec = {"acc": {}, "acc_last": {}, "nll": {}, "train_loss": curve[-1][1], "curve": curve, "secs": time.time() - t0}
    for d in targets:
        rec["acc"][d], rec["nll"][d] = evaluate(ema.model, data[d]["test"], dev, amp)
        rec["acc_last"][d] = evaluate(algo, data[d]["test"], dev, amp)[0]
    rec["val"] = float(np.mean([evaluate(algo, data[d]["val"], dev, amp)[0] for d in sources]))
    return rec


def gains_vs(records, method, base, domains, key="acc"):
    out = []
    for d in domains:
        a = [r[key]["held"] for r in records if r["arm"] == method and r["held"] == d]
        b = [r[key]["held"] for r in records if r["arm"] == base and r["held"] == d]
        if a and b:
            out.append(100 * (np.mean(a) - np.mean(b)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--dataset", default="PACS")
    ap.add_argument("--domains", nargs="+")
    ap.add_argument("--external", nargs="*", default=[])
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["erm", "coral"], choices=sorted(ALGORITHMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--freeze-bn", action="store_true")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--eval-cap", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default="runs.jsonl")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.arch, args.steps, args.bs, args.size, args.workers, args.log_every = "resnet18", 3, 8, 32, 0, 1
        args.seeds = args.seeds[:1]
        domains, args.external = ["d0", "d1", "d2", "d3"], args.external or ["d4", "d5"]
    else:
        domains = args.domains or dsets.DOMAINS[args.dataset]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    allowed = domains + list(args.external)

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["dataset"], r["bench"], r["held"], r["seed"], r["arm"]))

    for seed in args.seeds:
        data, classes = dsets.build_loaders(args.root, args.dataset, allowed, args.bs, seed, args.size, args.cap,
                                            args.workers, args.smoke, eval_cap=args.eval_cap)
        args.n_classes = len(classes)
        for held in domains:
            sources = [d for d in domains if d != held]
            targets = [held] + list(args.external)
            for m in args.methods:
                key = (args.dataset, args.bench, held, seed, m)
                if key in done:
                    continue
                rec = train_fold(m, data, sources, targets, args, seed, dev)
                acc = {"held": rec["acc"][held], **{f"x:{d}": rec["acc"][d] for d in args.external}}
                row = {"dataset": args.dataset, "bench": args.bench, "bench_doms": domains, "held": held,
                       "seed": seed, "arm": m, "n_classes": args.n_classes, "arch": args.arch, "steps": args.steps,
                       "acc": acc, "acc_last": {"held": rec["acc_last"][held]}, "val": rec["val"],
                       "nll": {"held": rec["nll"][held]}, "train_loss": rec["train_loss"], "curve": rec["curve"],
                       "secs": round(rec["secs"], 1)}
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"seed {seed} held {held:14s} {m:9s} acc {acc['held']:.4f}  ext "
                      + " ".join(f"{v:.3f}" for k, v in acc.items() if k != "held"))

    rows = [json.loads(l) for l in open(args.out)]
    rows = [r for r in rows if r["dataset"] == args.dataset and r["bench"] == args.bench]
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    if "erm" in by:
        for m in by:
            if m == "erm":
                continue
            g = gains_vs(rows, m, "erm", domains)
            if len(g) == len(domains) and g.std(ddof=1) > 0:
                (lo, hi), p = next_domain(g, 0.9)
                print(f"{m} vs erm: gains {np.round(g, 2)}  90% range [{lo:+.2f}, {hi:+.2f}]  P(win) {p:.2f}")


if __name__ == "__main__":
    main()
