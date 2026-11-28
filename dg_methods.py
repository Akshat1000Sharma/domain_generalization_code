"""Domain generalization objectives on one minibatch per source domain."""
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def coral_penalty(a, b):
    ma, mb = a.mean(0, keepdim=True), b.mean(0, keepdim=True)
    ca = (a - ma).T @ (a - ma) / (len(a) - 1)
    cb = (b - mb).T @ (b - mb) / (len(b) - 1)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


def gaussian_kernel(a, b, gammas=(0.001, 0.01, 0.1, 1, 10, 100, 1000)):
    d = torch.cdist(a, b).pow(2)
    return sum(torch.exp(-g * d) for g in gammas)


def mmd_penalty(a, b):
    return gaussian_kernel(a, a).mean() + gaussian_kernel(b, b).mean() - 2 * gaussian_kernel(a, b).mean()


def pairwise(fn, feats):
    n = len(feats)
    if n < 2:
        return feats[0].new_zeros(())
    return sum(fn(feats[i], feats[j]) for i, j in itertools.combinations(range(n), 2)) / (n * (n - 1) / 2)


def _stats(x):
    dims = tuple(range(2, x.dim()))
    mu = x.mean(dims, keepdim=True)
    sig = (x.var(dims, keepdim=True) + 1e-6).sqrt()
    return mu, sig


def feature_stat_noise(x, gen, heavy=False, k_sources=3, clip=6.0):
    mu, sig = _stats(x)
    s_mu = (mu.var(0, keepdim=True) + 1e-6).sqrt()
    s_sig = (sig.var(0, keepdim=True) + 1e-6).sqrt()
    eps = torch.randn((2,) + tuple(mu.shape), generator=gen, device=x.device)
    if heavy:
        k = max(k_sources, 2)
        shape = (k - 1) / 2
        w = torch.distributions.Gamma(torch.tensor(shape), torch.tensor(shape)).sample(mu.shape).to(x.device)
        eps = (eps * math.sqrt(1 + 1 / k) / w.clamp_min(1e-3).sqrt()).clamp(-clip, clip)
    return (x - mu) / sig * (sig + eps[1] * s_sig) + (mu + eps[0] * s_mu)


def mixstyle(x, gen, alpha=0.1):
    mu, sig = _stats(x)
    lam = torch.distributions.Beta(alpha, alpha).sample((x.size(0),) + (1,) * (x.dim() - 1)).to(x.device)
    perm = torch.randperm(x.size(0), generator=gen).to(x.device)
    mu2, sig2 = mu[perm], sig[perm]
    return (x - mu) / sig * (lam * sig + (1 - lam) * sig2) + (lam * mu + (1 - lam) * mu2)


class StatPerturb(nn.Module):
    def __init__(self, kind, p=0.5, k_sources=3, seed=0):
        super().__init__()
        self.kind, self.p, self.k = kind, p, k_sources
        self.gen = torch.Generator().manual_seed(seed)

    def forward(self, x):
        if not self.training or torch.rand((), generator=self.gen).item() > self.p:
            return x
        if self.kind == "mixstyle":
            return mixstyle(x, self.gen)
        return feature_stat_noise(x, self.gen, heavy=self.kind == "dsu_t", k_sources=self.k)


def attach_perturb(backbone, kind, layers=("layer1", "layer2", "layer3"), **kw):
    mods = []
    for name in layers:
        layer = getattr(backbone, name, None)
        if layer is None:
            continue
        mod = StatPerturb(kind, **kw)
        layer.register_forward_hook(lambda m, i, o, mod=mod: mod(o))
        mods.append(mod)
    return mods


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Algorithm(nn.Module):
    feature_hook = None

    def __init__(self, featurizer, classifier, n_domains, hp=None):
        super().__init__()
        self.featurizer, self.classifier = featurizer, classifier
        self.n_domains = n_domains
        self.hp = dict(self.defaults(), **(hp or {}))
        self.rng = np.random.default_rng(self.hp.get("seed", 0))

    @staticmethod
    def defaults():
        return {}

    def forward(self, x):
        return self.classifier(self.featurizer(x))

    def loss(self, xs, ys, step):
        raise NotImplementedError


class ERM(Algorithm):
    def loss(self, xs, ys, step):
        return F.cross_entropy(self(torch.cat(xs)), torch.cat(ys))


class DSU(ERM):
    feature_hook = "dsu"


class DSUHeavy(ERM):
    feature_hook = "dsu_t"


class MixStyle(ERM):
    feature_hook = "mixstyle"


class CORAL(Algorithm):
    @staticmethod
    def defaults():
        return {"penalty": 1.0}

    penalty_fn = staticmethod(coral_penalty)

    def loss(self, xs, ys, step):
        f = [self.featurizer(x) for x in xs]
        ce = sum(F.cross_entropy(self.classifier(fi), y) for fi, y in zip(f, ys)) / len(xs)
        return ce + self.hp["penalty"] * pairwise(self.penalty_fn, f)


class MMD(CORAL):
    penalty_fn = staticmethod(mmd_penalty)


class Mixup(Algorithm):
    @staticmethod
    def defaults():
        return {"alpha": 0.2}

    def loss(self, xs, ys, step):
        n = len(xs)
        perm, total = self.rng.permutation(n), 0.0
        for k in range(n):
            i, j = perm[k], perm[(k + 1) % n]
            m = min(len(xs[i]), len(xs[j]))
            lam = float(self.rng.beta(self.hp["alpha"], self.hp["alpha"]))
            out = self(lam * xs[i][:m] + (1 - lam) * xs[j][:m])
            total = total + lam * F.cross_entropy(out, ys[i][:m]) + (1 - lam) * F.cross_entropy(out, ys[j][:m])
        return total / n


class GroupDRO(Algorithm):
    @staticmethod
    def defaults():
        return {"eta": 0.01}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.register_buffer("q", torch.ones(self.n_domains) / self.n_domains)

    def loss(self, xs, ys, step):
        losses = torch.stack([F.cross_entropy(self(x), y) for x, y in zip(xs, ys)])
        self.q = self.q * torch.exp(self.hp["eta"] * losses.detach())
        self.q = self.q / self.q.sum()
        return (self.q * losses).sum()


class VREx(Algorithm):
    @staticmethod
    def defaults():
        return {"penalty": 10.0, "anneal": 500}

    def loss(self, xs, ys, step):
        losses = torch.stack([F.cross_entropy(self(x), y) for x, y in zip(xs, ys)])
        lam = self.hp["penalty"] if step >= self.hp["anneal"] else 1.0
        return losses.mean() + lam * ((losses - losses.mean()) ** 2).mean()


class IRM(Algorithm):
    @staticmethod
    def defaults():
        return {"penalty": 100.0, "anneal": 500}

    @staticmethod
    def irm_penalty(logits, y):
        scale = torch.ones(1, device=logits.device, requires_grad=True)
        l1 = F.cross_entropy(logits[::2] * scale, y[::2])
        l2 = F.cross_entropy(logits[1::2] * scale, y[1::2])
        g1 = torch.autograd.grad(l1, [scale], create_graph=True)[0]
        g2 = torch.autograd.grad(l2, [scale], create_graph=True)[0]
        return (g1 * g2).sum()

    def loss(self, xs, ys, step):
        nll, pen = 0.0, 0.0
        for x, y in zip(xs, ys):
            logits = self(x)
            nll = nll + F.cross_entropy(logits, y)
            pen = pen + self.irm_penalty(logits, y)
        lam = self.hp["penalty"] if step >= self.hp["anneal"] else 1.0
        return (nll + lam * pen) / len(xs)


class DANN(Algorithm):
    @staticmethod
    def defaults():
        return {"lambda": 1.0, "hidden": 256}

    def __init__(self, featurizer, classifier, n_domains, hp=None):
        super().__init__(featurizer, classifier, n_domains, hp)
        dim = classifier.in_features
        self.discriminator = nn.Sequential(nn.Linear(dim, self.hp["hidden"]), nn.ReLU(),
                                           nn.Linear(self.hp["hidden"], n_domains))

    def loss(self, xs, ys, step):
        f = self.featurizer(torch.cat(xs))
        y = torch.cat(ys)
        d = torch.cat([torch.full((len(x),), i, dtype=torch.long, device=f.device) for i, x in enumerate(xs)])
        ce = F.cross_entropy(self.classifier(f), y)
        adv = F.cross_entropy(self.discriminator(GradReverse.apply(f, self.hp["lambda"])), d)
        return ce + adv


ALGORITHMS = {"erm": ERM, "coral": CORAL, "mmd": MMD, "dann": DANN, "irm": IRM, "vrex": VREx,
              "groupdro": GroupDRO, "mixup": Mixup, "mixstyle": MixStyle, "dsu": DSU, "dsu_t": DSUHeavy}


def build(name, featurizer, classifier, n_domains, hp=None, seed=0):
    cls = ALGORITHMS[name]
    hp = dict(hp or {}, seed=seed)
    algo = cls(featurizer, classifier, n_domains, hp)
    if cls.feature_hook:
        if any(hasattr(featurizer, l) for l in ("layer1", "layer2", "layer3")):
            attach_perturb(featurizer, cls.feature_hook, k_sources=n_domains, seed=seed)
        else:
            algo.input_perturb = StatPerturb(cls.feature_hook, k_sources=n_domains, seed=seed)
            inner = algo.featurizer
            algo.featurizer = nn.Sequential(algo.input_perturb, inner)
    return algo
