"""Public benchmark download, integrity recording, and fixed query splits."""
import hashlib
import json
from pathlib import Path
import urllib.request
import h5py
import numpy as np

DATASETS = {"glove-100-angular": "cosine", "sift-128-euclidean": "l2"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def prepare(name, directory, seed=42):
    if name not in DATASETS: raise ValueError("unsupported benchmark dataset")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}.hdf5"
    url = f"https://ann-benchmarks.com/{name}.hdf5"
    if not target.exists():
        partial = target.with_suffix(".part")
        print(f"Downloading {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "JouleSearch-research/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(partial, "wb") as f:
            count, last = 0, 0
            while b := r.read(4 * 1024 * 1024):
                f.write(b); count += len(b)
                if count - last >= 64 * 1024 * 1024:
                    print(f"{name}: {count / 1048576:.0f} MiB", flush=True); last = count
        partial.replace(target)
    with h5py.File(target, "r") as f:
        n, d = f["train"].shape
        nq = len(f["test"])
        if nq != 10000: raise ValueError("expected exactly 10000 benchmark queries")
        if len(f["neighbors"]) != nq: raise ValueError("invalid ground truth shape")
    ids = np.random.default_rng(seed).permutation(nq)
    manifest = {"dataset": name, "url": url, "sha256": sha256(target),
                "database_count": n, "dimensions": d, "metric": DATASETS[name], "seed": seed,
                "splits": {"calibration": ids[:1000].tolist(), "development": ids[1000:2000].tolist(), "test": ids[2000:].tolist()}}
    path = directory / f"{name}.manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {name}: {n:,} vectors, {d} dimensions", flush=True)
    return manifest


def read_dataset(name, directory, split):
    root = Path(directory)
    manifest = json.loads((root / f"{name}.manifest.json").read_text())
    if split not in manifest["splits"]: raise ValueError("invalid split")
    ids = np.asarray(manifest["splits"][split])
    with h5py.File(root / f"{name}.hdf5", "r") as f:
        x = f["train"][:].astype(np.float32)
        q = f["test"][:][ids].astype(np.float32)
        neighbors = f["neighbors"][:][ids, :10].astype(np.int32)
    return x, q, neighbors, manifest


def recall_at_k(actual, expected):
    if actual.shape != expected.shape: raise ValueError("neighbor arrays differ in shape")
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / len(a) for a, b in zip(actual, expected)]))
