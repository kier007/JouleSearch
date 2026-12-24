"""Deterministic reference implementation and optional packed CUDA backend."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
import numpy as np


@dataclass(frozen=True)
class Config:
    seed: int = 42
    tile_size: int = 256
    kind: str = "progressive"
    backend: str = "cpu"
    build_chunk: int = 8192

    def __post_init__(self):
        if self.kind not in {"progressive", "int4", "int8", "fp32"}:
            raise ValueError("kind must be progressive, int4, int8, or fp32")
        if self.backend not in {"cpu", "cuda"}:
            raise ValueError("backend must be cpu or cuda")
        if self.tile_size != 256:
            raise ValueError("this format uses 256-vector tiles")
        if self.build_chunk < 1:
            raise ValueError("build_chunk must be positive")


@dataclass
class SearchResult:
    ids: np.ndarray
    distances: np.ndarray
    stats: dict


def checked_matrix(x, name="vectors"):
    x = np.asarray(x)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"{name} must be a nonempty 2D matrix")
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError(f"{name} must be real numbers")
    x = np.asarray(x, dtype=np.float32, order="C")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain only finite float32 values")
    return x


def normalized(x, metric):
    if metric == "cosine":
        n = np.linalg.norm(x.astype(np.float64), axis=1)
        if (n == 0).any():
            raise ValueError("cosine similarity is undefined for zero vectors")
        return np.ascontiguousarray(x / n[:, None], dtype=np.float32)
    return x


def pack4(codes):
    c = np.asarray(codes)
    if c.ndim != 2 or c.shape[1] % 2:
        raise ValueError("4-bit codes need an even column count")
    if not np.issubdtype(c.dtype, np.integer) or (c < 0).any() or (c > 15).any():
        raise ValueError("codes must be integers in [0, 15]")
    c = c.astype(np.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def unpack4(packed):
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((len(p), p.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2], out[:, 1::2] = p & 15, p >> 4
    return out


def quantize(x, bits):
    limit = 7 if bits == 4 else 127
    scale = np.max(np.abs(x), axis=1) / limit
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(x / scale[:, None]), -limit, limit).astype(np.int8)
    encoded = pack4((q.astype(np.int16) + 8).astype(np.uint8)) if bits == 4 else q
    return encoded, scale.astype(np.float32), q.astype(np.float32) * scale[:, None]


def stable_topk(scores, k):
    """Descending score with ascending vector ID as the deterministic tie break."""
    ids = np.arange(len(scores), dtype=np.int32)
    # Include all boundary ties so argpartition never chooses arbitrary tied IDs.
    boundary = np.partition(scores, len(scores) - k)[len(scores) - k]
    candidates = ids[scores >= boundary]
    return candidates[np.lexsort((candidates, -scores[candidates]))[:k]]


class Index:
    def __init__(self, arrays, metric, config, original_dim, build_seconds=0.0):
        self.arrays = arrays
        self.metric, self.config, self.original_dim = metric, config, original_dim
        self.n, self.d = len(arrays["norms"]), arrays["rotation"].shape[0]
        self.build_seconds = build_seconds
        self._gpu = None
        if config.backend == "cuda":
            self.to_gpu()

    @property
    def resident_bytes(self):
        """Serialized numeric arrays, including the host-side query rotation."""
        return sum(a.nbytes for a in self.arrays.values())

    @property
    def gpu_index_bytes(self):
        return int(self._gpu.index_bytes) if self._gpu else 0

    def to_gpu(self):
        try:
            from . import _cuda
        except ImportError as e:
            raise RuntimeError("CUDA extension unavailable; run scripts/build_cuda.py") from e
        a = self.arrays
        self._gpu = _cuda.NativeIndex(
            a.get("base", np.empty((0, 0), np.uint8)),
            a.get("residual", np.empty((0, 0), np.uint8)),
            a.get("q8", np.empty((0, 0), np.int8)),
            a.get("fp32", np.empty((0, 0), np.float32)),
            a.get("scale", np.empty(0, np.float32)),
            a.get("res_scale", np.empty(0, np.float32)),
            a.get("error", np.empty(0, np.float32)), a["norms"], self.d,
            self.metric == "cosine", self.config.kind)
        return self

    def close(self):
        self._gpu = None

    def search(self, queries, k=10, mode="energy", budget=0.25,
               cost_intercept=1.0, cost_slope=1.0, profile=False, shortlist=256, scorer="auto"):
        start = time.perf_counter()
        q = checked_matrix(queries, "queries")
        if q.shape[1] != self.original_dim:
            raise ValueError("query dimension differs from index")
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= min(self.n, 100):
            raise ValueError("k must be in [1, min(n, 100)]")
        if mode not in {"base", "full", "uncertainty", "energy", "shortlist"}:
            raise ValueError("invalid refinement mode")
        if not np.isfinite(budget) or not 0 <= budget <= 1:
            raise ValueError("budget must lie in [0,1]")
        if not np.isfinite([cost_intercept, cost_slope]).all() or cost_intercept <= 0 or cost_slope < 0:
            raise ValueError("cost coefficients must be finite; intercept > 0, slope >= 0")
        if scorer not in {"auto", "legacy", "tiled"}:
            raise ValueError("scorer must be auto, legacy, or tiled")
        if mode == "shortlist":
            if self.config.kind != "progressive": raise ValueError("shortlist needs a progressive index")
            if not isinstance(shortlist, (int, np.integer)) or isinstance(shortlist, bool) or shortlist < k:
                raise ValueError("shortlist must be an integer >= k")
            shortlist = min(int(shortlist), self.n)
        scorer = ("tiled" if mode == "shortlist" else "legacy") if scorer == "auto" else scorer
        q = normalized(q, self.metric)
        if q.shape[1] < self.d:
            q = np.pad(q, ((0, 0), (0, self.d - q.shape[1])))
        q = np.ascontiguousarray(q @ self.arrays["rotation"], dtype=np.float32)
        if self._gpu is not None:
            ids, scores, stats = self._gpu.search(q, int(k), mode, float(budget),
                                                float(cost_intercept), float(cost_slope), bool(profile), int(shortlist), scorer == "tiled")
        else:
            ids, scores, stats = self._cpu(q, k, mode, budget, cost_intercept, cost_slope, shortlist)
        distances = (1.0 - scores) if self.metric == "cosine" else np.maximum(-scores, 0)
        stats["elapsed_seconds"] = time.perf_counter() - start
        stats["resident_index_bytes"] = self.resident_bytes
        stats["backend"] = "cuda" if self._gpu is not None else "cpu"
        return SearchResult(ids, distances, stats)

    def _decode(self, start, end, residual=False):
        a = self.arrays
        if residual:
            return (unpack4(a["residual"][start:end]).astype(np.float32) - 8) * a["res_scale"][start:end, None]
        if self.config.kind == "fp32":
            return a["fp32"][start:end]
        if self.config.kind == "int8":
            return a["q8"][start:end].astype(np.float32) * a["scale"][start:end, None]
        return (unpack4(a["base"][start:end]).astype(np.float32) - 8) * a["scale"][start:end, None]

    def _cpu(self, q, k, mode, budget, intercept, slope, shortlist=256):
        results, values = [], []
        refined = 0
        selected_tiles = 0
        for query in q:
            scores = np.empty(self.n, np.float32)
            qnorm = float(query @ query)
            factor = 1.0 if self.metric == "cosine" else 2.0
            for lo in range(0, self.n, self.config.build_chunk):
                hi = min(self.n, lo + self.config.build_chunk)
                scores[lo:hi] = factor * (self._decode(lo, hi) @ query)
                if self.metric == "l2":
                    scores[lo:hi] -= self.arrays["norms"][lo:hi] + qnorm
            if mode == "shortlist":
                candidates = stable_topk(scores, shortlist)
                correction = (unpack4(self.arrays["residual"][candidates]).astype(np.float32) - 8) * self.arrays["res_scale"][candidates, None]
                corrected = scores[candidates] + factor * (correction @ query)
                order = np.lexsort((candidates, -corrected))[:k]
                results.append(candidates[order]); values.append(corrected[order])
                refined += len(candidates)
                continue
            if self.config.kind == "progressive" and mode != "base":
                if mode == "full":
                    mask = np.ones(self.n, dtype=bool)
                    selected_tiles += (self.n + 255) // 256
                else:
                    tau = scores[stable_topk(scores, k)[-1]]
                    radius = factor * np.sqrt(qnorm) * self.arrays["error"]
                    uncertainty = np.maximum(0, radius - np.abs(scores - tau))
                    eligible = uncertainty > 0
                    starts = np.arange(0, self.n, 256)
                    risk = np.add.reduceat(uncertainty, starts)
                    counts = np.add.reduceat(eligible.astype(np.float32), starts)
                    priority = risk / (intercept + slope * counts) if mode == "energy" else risk
                    order = np.lexsort((np.arange(len(starts)), -priority))
                    chosen = order[:int(np.ceil(len(starts) * budget))]
                    chosen = chosen[priority[chosen] > 0]
                    tiles = np.zeros(len(starts), bool)
                    tiles[chosen] = True
                    mask = eligible & tiles[np.arange(self.n) // 256]
                    selected_tiles += len(chosen)
                refined += int(mask.sum())
                for lo in range(0, self.n, self.config.build_chunk):
                    hi = min(self.n, lo + self.config.build_chunk)
                    local = mask[lo:hi]
                    if local.any():
                        delta = self._decode(lo, hi, True) @ query
                        scores[lo:hi] += factor * np.where(local, delta, 0)
            top = stable_topk(scores, k)
            results.append(top)
            values.append(scores[top])
        return np.asarray(results), np.asarray(values), {
            "refined_vectors": refined, "selected_tiles": selected_tiles,
            "residual_payload_bytes": refined * (self.d // 2 + 4),
            "refinement_fraction": refined / (len(q) * self.n),
            "tracked_peak_gpu_bytes": 0,
        }

    def save(self, path):
        metadata = {"schema": 1, "metric": self.metric, "config": asdict(self.config),
                    "original_dim": self.original_dim, "build_seconds": self.build_seconds}
        with open(path, "wb") as f:
            np.savez(f, metadata=np.array(json.dumps(metadata)), **self.arrays)


def load(path, backend="cpu"):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta["schema"] != 1:
            raise ValueError("unsupported index format")
        config = Config(**{**meta["config"], "backend": backend})
        arrays = {key: np.ascontiguousarray(z[key]) for key in z.files if key != "metadata"}
    n, d = len(arrays["norms"]), arrays["rotation"].shape[0]
    if arrays["rotation"].shape != (d, d) or not 0 < meta["original_dim"] <= d or d % 2 or n == 0:
        raise ValueError("invalid index dimensions")
    required = {"norms": (n,), "rotation": (d, d)}
    if config.kind == "fp32": required["fp32"] = (n, d)
    else:
        required["scale"] = (n,)
        required["q8" if config.kind == "int8" else "base"] = (n, d if config.kind == "int8" else d // 2)
    if config.kind == "progressive":
        required.update(residual=(n, d // 2), res_scale=(n,), error=(n,))
    for name, shape in required.items():
        expected = np.uint8 if name in {"base", "residual"} else np.int8 if name == "q8" else np.float32
        if name not in arrays or arrays[name].shape != shape or arrays[name].dtype != expected:
            raise ValueError(f"invalid index array: {name}")
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"nonfinite index array: {name}")
    return Index(arrays, meta["metric"], config, meta["original_dim"], meta["build_seconds"])


def build(vectors, metric="cosine", config=None):
    start = time.perf_counter()
    config = config or Config()
    if metric not in {"cosine", "l2"}:
        raise ValueError("metric must be cosine or l2")
    x = checked_matrix(vectors)
    n, original_dim = x.shape
    d = original_dim + original_dim % 2
    if config.kind == "fp32":
        rotation = np.eye(d, dtype=np.float32)
    else:
        rng = np.random.default_rng(config.seed)
        rotation = np.linalg.qr(rng.standard_normal((d, d)))[0].astype(np.float32)
    arrays = {"rotation": rotation, "norms": np.empty(n, np.float32)}
    if config.kind == "fp32": arrays["fp32"] = np.empty((n, d), np.float32)
    else:
        arrays["scale"] = np.empty(n, np.float32)
        arrays["q8" if config.kind == "int8" else "base"] = np.empty((n, d if config.kind == "int8" else d // 2), np.int8 if config.kind == "int8" else np.uint8)
    if config.kind == "progressive":
        arrays.update(residual=np.empty((n, d // 2), np.uint8), res_scale=np.empty(n, np.float32), error=np.empty(n, np.float32))
    for lo in range(0, n, config.build_chunk):
        hi = min(n, lo + config.build_chunk)
        chunk = normalized(x[lo:hi], metric)
        if original_dim < d: chunk = np.pad(chunk, ((0, 0), (0, d - original_dim)))
        chunk = np.asarray(chunk @ rotation, dtype=np.float32)
        arrays["norms"][lo:hi] = np.einsum("ij,ij->i", chunk, chunk)
        if config.kind == "fp32": arrays["fp32"][lo:hi] = chunk
        else:
            key = "q8" if config.kind == "int8" else "base"
            bits = 8 if config.kind == "int8" else 4
            code, scale, reconstructed = quantize(chunk, bits)
            arrays[key][lo:hi], arrays["scale"][lo:hi] = code, scale
            if config.kind == "progressive":
                residual = chunk - reconstructed
                code, scale, _ = quantize(residual, 4)
                arrays["residual"][lo:hi], arrays["res_scale"][lo:hi] = code, scale
                arrays["error"][lo:hi] = np.linalg.norm(residual, axis=1)
    return Index(arrays, metric, config, original_dim, time.perf_counter() - start)
