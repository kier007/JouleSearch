"""Independently check saved neighbor IDs, power integration and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joulesearch.experiment import source_hash
from joulesearch.report import aggregate


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(data_dir, result_dir):
    root = Path(result_dir)
    summary = aggregate(root)
    assert summary["environment"]["source_sha256"] == source_hash(), "computation source changed"
    quality_checks = energy_checks = 0
    datasets = sorted({r["dataset"] for r in summary["rows"]})
    for name in datasets:
        directory = root / name
        manifest = json.loads((directory / "dataset_manifest.json").read_text())
        dataset_path = Path(data_dir) / f"{name}.hdf5"
        assert digest(dataset_path) == manifest["sha256"], "dataset integrity mismatch"
        split_ids = manifest["splits"]
        assert [len(split_ids[s]) for s in ["calibration", "development", "test"]] == [1000, 1000, 8000]
        assert sorted(i for s in split_ids.values() for i in s) == list(range(10000))
        query_ids = np.asarray(split_ids["test"])
        with h5py.File(dataset_path, "r") as f:
            truth = f["neighbors"][:, :10][query_ids]
        frozen = json.loads((directory / "frozen.json").read_text())
        assert frozen["source_sha256"] == source_hash()
        assert frozen["dataset_sha256"] == manifest["sha256"]
        for path in directory.glob("quality-*.json"):
            record = json.loads(path.read_text())
            neighbor_path = path.with_name(path.stem.replace("quality-", "neighbors-") + ".npz")
            with np.load(neighbor_path, allow_pickle=False) as arrays:
                ids = arrays["ids"]
                np.testing.assert_array_equal(arrays["query_ids"], query_ids)
            assert ids.shape == truth.shape == (8000, 10)
            assert ((ids >= 0) & (ids < manifest["database_count"])).all()
            assert all(len(set(row)) == 10 for row in ids)
            # Independent broadcast membership calculation, not recall_at_k.
            recall = np.any(ids[:, :, None] == truth[:, None, :], axis=2).mean()
            assert np.isclose(recall, record["recall_at_10"], atol=1e-12)
            assert path.stat().st_mtime >= frozen["frozen_at_unix_seconds"]
            quality_checks += 1
        for path in directory.glob("power-*.json"):
            r = json.loads(path.read_text())
            t = np.asarray([s["seconds"] for s in r["samples"]])
            p = np.asarray([s["watts"] for s in r["samples"]])
            assert len(t) >= 2 and np.all(np.diff(t) > 0)
            assert t[0] >= 0 and t[-1] <= r["seconds"]
            assert np.isfinite(p).all() and (p >= 0).all()
            # Integrate the stored relative timestamps using explicit trapezoids.
            integrated = p[0] * t[0] + np.sum((p[:-1] + p[1:]) / 2 * np.diff(t))
            integrated += p[-1] * (r["seconds"] - t[-1])
            assert np.isclose(integrated, r["joules"], rtol=1e-8)
            assert r["queries"] == sum(c[1] for c in r["calls"])
            assert r["queries"] % 128 == 0 and r["seconds"] >= 30
            assert np.isclose(r["joules_per_query"], integrated / r["queries"])
            assert r["workload_query_ids"] == split_ids["test"][:128]
            assert len(r["telemetry_errors"]) == 0, "telemetry errors need investigation"
            energy_checks += 1
    record = {"passed": True, "quality_files_checked": quality_checks,
              "energy_windows_checked": energy_checks,
              "dataset_hashes_checked": len(datasets), "source_sha256": source_hash(),
              "checks": ["all held-out IDs and recall", "all power-sample integrals",
                         "matched workload IDs", "query counts and window durations",
                         "disjoint splits", "dataset and frozen source hashes"]}
    (root / "validation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    verify(args.data, args.results)
