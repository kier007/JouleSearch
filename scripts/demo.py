"""Small deterministic API demo; run --cuda after building the extension."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joulesearch import Config, build, load

parser = argparse.ArgumentParser()
parser.add_argument("--cuda", action="store_true")
parser.add_argument("--output", default="demo-index.npz")
args = parser.parse_args()
rng = np.random.default_rng(42)
vectors = rng.normal(size=(4096, 100)).astype(np.float32)
queries = rng.normal(size=(3, 100)).astype(np.float32)
backend = "cuda" if args.cuda else "cpu"
index = build(vectors, "cosine", Config(backend=backend))
result = index.search(queries, k=10, mode="energy", budget=.25)
index.save(args.output)
restored = load(args.output, backend)
np.testing.assert_array_equal(result.ids, restored.search(queries, k=10, mode="energy", budget=.25).ids)
print(json.dumps({"backend": backend, "vectors": len(vectors), "dimensions": 100,
                  "index_bytes": index.resident_bytes,
                  "first_query_neighbors": result.ids[0].tolist(),
                  "stats": result.stats, "serialization_verified": True,
                  "note": "Small functional demo; coefficients are uncalibrated. See the full study for performance."}, indent=2))
