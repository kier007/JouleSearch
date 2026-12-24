"""Explain FP32 membership-recall differences using original-vector distances."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--results", default="results")
args = parser.parse_args()
folder = Path(args.results) / "sift-128-euclidean"
audits = {}
with h5py.File(Path(args.data) / "sift-128-euclidean.hdf5", "r") as data:
    all_truth = data["neighbors"][:, :10]
    for batch in [1, 32]:
        with np.load(folder / f"neighbors-b{batch}-fp32.npz", allow_pickle=False) as z:
            actual, query_ids = z["ids"], z["query_ids"]
        truth = all_truth[query_ids]
        records = []
        for row, query_id in enumerate(query_ids):
            extra = set(actual[row].tolist()) - set(truth[row].tolist())
            missing = set(truth[row].tolist()) - set(actual[row].tolist())
            if not extra: continue
            ids = np.union1d(actual[row], truth[row])
            vectors = data["train"][ids].astype(np.float64)
            query = data["test"][query_id].astype(np.float64)
            squared = np.sum((vectors-query)**2, axis=1)
            distances = dict(zip(ids.tolist(), squared.tolist()))
            boundary = max(distances[int(i)] for i in truth[row])
            ties = all(distances[i] == boundary for i in extra | missing)
            records.append({"query_id":int(query_id),"returned_extra_ids":sorted(extra),
                            "reference_missing_ids":sorted(missing),"boundary_squared_l2":boundary,
                            "all_differences_are_boundary_ties":ties})
        audits[str(batch)] = {"checked_method":"FP32 cuBLAS", "batch_size":batch,
                              "distance_recalculation":"float64 squared Euclidean on original vectors",
                              "queries_with_different_neighbor_ids":len(records),
                              "differing_neighbor_count":sum(len(r["returned_extra_ids"]) for r in records),
                              "all_differences_are_boundary_ties":all(r["all_differences_are_boundary_ties"] for r in records),
                              "records":records}
out = folder / "exact_tie_audit.json"
out.write_text(json.dumps(audits,indent=2),encoding="utf-8")
print(json.dumps({k:{name:value for name,value in a.items() if name != "records"} for k,a in audits.items()},indent=2))
