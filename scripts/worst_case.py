"""Post-study stress diagnostic; not an energy-efficiency experiment."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joulesearch import Config, build

parser = argparse.ArgumentParser()
parser.add_argument("--output", default="results/worst_case.json")
args = parser.parse_args()
v = np.random.default_rng(57).normal(size=(1, 100)).astype(np.float32)
vectors = np.repeat(v, 65536, axis=0)
queries = np.repeat(v, 32, axis=0)
index = build(vectors, "cosine")
# Ensure genuinely equal encoded scores, independent of BLAS row-rounding.
for name, array in index.arrays.items():
    if name != "rotation": array[:] = array[0]
index.to_gpu()
rows = []
for mode in ["full", "uncertainty", "energy"]:
    for _ in range(10): index.search(queries, mode=mode, budget=1)
    calls = []
    for _ in range(100):
        r = index.search(queries, mode=mode, budget=1)
        assert r.stats["refined_vectors"] == len(vectors) * len(queries)
        np.testing.assert_array_equal(r.ids, np.tile(np.arange(10), (32, 1)))
        calls.append(r.stats["elapsed_seconds"])
    rows.append({"mode": mode, "refinement_fraction": 1., "calls_seconds": calls,
                 "median_batch_ms": float(np.median(calls) * 1000),
                 "p95_batch_ms": float(np.percentile(calls, 95) * 1000)})
record = {"database_count": len(vectors), "dimensions": 100, "batch_size": 32,
          "construction": "Identical nontrivial vectors with encoded rows copied from the first row to remove BLAS row-rounding differences: every coarse score ties at the top-k boundary; every residual bound is positive.",
          "repetitions": 100, "warmup_calls": 10, "rows": rows,
          "energy_claim": False,
          "scope": "Latency diagnostic with fixed method order; not the randomized five-round energy experiment."}
out = Path(args.output);out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2), encoding="utf-8")
print(json.dumps({**record, "rows": [{k:v for k,v in r.items() if k != "calls_seconds"} for r in rows]}, indent=2))
