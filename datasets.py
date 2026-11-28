"""Dataset download, folder layout and per-domain loaders for leave-one-domain-out experiments."""
import argparse
import json
import os
import shutil
import tarfile
import urllib.request
import zlib
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DOMAINS = {
    "PACS": ["art_painting", "cartoon", "photo", "sketch"],
    "VLCS": ["Caltech101", "LabelMe", "SUN09", "VOC2007"],
    "OfficeHome": ["Art", "Clipart", "Product", "Real World"],
    "TerraIncognita": ["location_100", "location_38", "location_43", "location_46"],
    "DomainNet": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
}
HF_REPOS = {"PACS": "flwrlabs/pacs", "OfficeHome": "flwrlabs/office-home"}
TERRA_URLS = [
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_all_images_sm.tar.gz",
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_annotations.tar.gz",
]
TERRA_CLASSES = ["bird", "bobcat", "cat", "coyote", "dog", "empty", "opossum", "rabbit", "raccoon", "squirrel"]
DOMAINNET_URL = "http://csr.bu.edu/ftp/visda/2019/multi-source/"
DOMAINNET_FILES = {"clipart": "groundtruth/clipart.zip", "infograph": "infograph.zip",
                   "painting": "groundtruth/painting.zip", "quickdraw": "quickdraw.zip", "real": "real.zip",
                   "sketch": "sketch.zip"}
EXT = (".jpg", ".jpeg", ".png", ".bmp")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, dest)
    return dest


def extract(path, into):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(into)
    else:
        with tarfile.open(path) as t:
            t.extractall(into)


def fetch_hf(name, root):
    from datasets import load_dataset
    ds = load_dataset(HF_REPOS[name], split="train")
    names = ds.features["label"].names
    for i, row in enumerate(ds):
        d = os.path.join(root, name, str(row["domain"]), names[int(row["label"])])
        os.makedirs(d, exist_ok=True)
        fp = os.path.join(d, f"{i:06d}.jpg")
        if not os.path.exists(fp):
            row["image"].convert("RGB").save(fp, quality=95)


def fetch_terra(root, locations=("38", "43", "46", "100"), classes=TERRA_CLASSES):
    raw = os.path.join(root, "_raw", "terra")
    for url in TERRA_URLS:
        extract(download(url, os.path.join(raw, os.path.basename(url))), raw)
    ann = next(os.path.join(c, f) for c, _, fs in os.walk(raw) for f in fs if f.endswith(".json") and "annotation" in f)
    meta = json.load(open(ann))
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    imgs = {im["id"]: im for im in meta["images"]}
    src = next((os.path.join(c, "eccv_18_all_images_sm") for c, ds, _ in os.walk(raw) if "eccv_18_all_images_sm" in ds), raw)
    for a in meta["annotations"]:
        im = imgs.get(a["image_id"])
        if im is None:
            continue
        loc, cat = str(im.get("location", "")), cats.get(a["category_id"], "")
        if loc not in locations or cat not in classes:
            continue
        s = os.path.join(src, im["file_name"])
        if os.path.exists(s):
            d = os.path.join(root, "TerraIncognita", f"location_{loc}", cat)
            os.makedirs(d, exist_ok=True)
            shutil.copyfile(s, os.path.join(d, os.path.basename(im["file_name"])))


def fetch_domainnet(root):
    raw = os.path.join(root, "_raw", "domainnet")
    for dom, f in DOMAINNET_FILES.items():
        extract(download(DOMAINNET_URL + f, os.path.join(raw, os.path.basename(f))), os.path.join(root, "DomainNet"))


def fetch(name, root):
    if name in HF_REPOS:
        fetch_hf(name, root)
    elif name == "TerraIncognita":
        fetch_terra(root)
    elif name == "DomainNet":
        fetch_domainnet(root)
    else:
        raise SystemExit(f"{name}: place the images under {root}/{name}/<domain>/<class>/ by hand")


def list_images(folder):
    out = {}
    for cls in sorted(os.listdir(folder)):
        p = os.path.join(folder, cls)
        if os.path.isdir(p):
            out[cls] = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT))
    return out


def shared_classes(root, dataset, domains):
    sets = [set(c for c, f in list_images(os.path.join(root, dataset, d)).items() if f) for d in domains]
    return sorted(set.intersection(*sets))


def domain_items(root, dataset, domain, classes, cap=None, seed=0):
    files = list_images(os.path.join(root, dataset, domain))
    items = [(f, i) for i, c in enumerate(classes) for f in files.get(c, [])]
    if cap and len(items) > cap:
        idx = np.random.default_rng([seed, zlib.crc32(domain.encode())]).choice(len(items), cap, replace=False)
        items = [items[i] for i in sorted(idx)]
    return items


def split_items(items, frac=0.8, seed=0):
    idx = np.random.default_rng(seed).permutation(len(items))
    k = int(frac * len(items))
    return [items[i] for i in idx[:k]], [items[i] for i in idx[k:]]


def transform(train, size=224):
    if train:
        return transforms.Compose([transforms.RandomResizedCrop(size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.3, 0.3, 0.3, 0.3), transforms.RandomGrayscale(),
                                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ImageList(Dataset):
    def __init__(self, items, tf, cache=False):
        self.items, self.tf = items, tf
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.items)

    def load(self, i):
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        img = Image.open(self.items[i][0]).convert("RGB")
        if self.cache is not None:
            img = img.resize((256, 256))
            self.cache[i] = img
        return img

    def __getitem__(self, i):
        return self.tf(self.load(i)), self.items[i][1]


class SyntheticImages(Dataset):
    def __init__(self, n, classes, size, domain):
        g = torch.Generator().manual_seed(1000 + domain)
        self.y = torch.randint(0, classes, (n,), generator=g)
        base = torch.randn(classes, 3, size, size, generator=torch.Generator().manual_seed(7))
        shift = 0.3 * torch.randn(1, 3, 1, 1, generator=g)
        self.x = base[self.y] + shift + 0.8 * torch.randn(n, 3, size, size, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def endless(loader):
    while True:
        yield from loader


def build_loaders(root, dataset, domains, batch, seed, size=224, cap=None, workers=4, smoke=False,
                  classes=None, eval_cap=None):
    if smoke:
        classes = classes or ["c0", "c1", "c2"]
        out = {}
        for i, d in enumerate(domains):
            ds = SyntheticImages(64, len(classes), size, i)
            tr = torch.utils.data.Subset(ds, range(48))
            va = torch.utils.data.Subset(ds, range(48, 64))
            out[d] = dict(train=DataLoader(tr, batch, shuffle=True, drop_last=True,
                                           generator=torch.Generator().manual_seed(seed + i)),
                          val=DataLoader(va, 64), test=DataLoader(ds, 64))
        return out, classes
    classes = classes or shared_classes(root, dataset, domains)
    out = {}
    for i, d in enumerate(domains):
        items = domain_items(root, dataset, d, classes, cap, seed)
        tr, va = split_items(items, 0.8, seed)
        test = items if not eval_cap or len(items) <= eval_cap else split_items(items, eval_cap / len(items), 12345)[0]
        g = torch.Generator().manual_seed(seed * 100 + i)
        out[d] = dict(train=DataLoader(ImageList(tr, transform(True, size)), batch, shuffle=True, drop_last=True,
                                       num_workers=workers, generator=g, persistent_workers=workers > 0),
                      val=DataLoader(ImageList(va, transform(False, size)), 128, num_workers=workers),
                      test=DataLoader(ImageList(test, transform(False, size)), 128, num_workers=workers))
    return out, classes


def summary(root, dataset):
    doms = DOMAINS.get(dataset) or sorted(os.listdir(os.path.join(root, dataset)))
    cls = shared_classes(root, dataset, doms)
    print(f"{dataset}: {len(cls)} shared classes")
    for d in doms:
        files = list_images(os.path.join(root, dataset, d))
        print(f"  {d:16s} {sum(len(v) for v in files.values()):7d} images, {len(files)} classes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--root", default="data")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for name in a.datasets:
        if not a.check:
            fetch(name, a.root)
        summary(a.root, name)
