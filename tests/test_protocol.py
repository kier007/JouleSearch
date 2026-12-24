import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from joulesearch.data import prepare, recall_at_k
from joulesearch.energy import PowerMonitor
from joulesearch.experiment import nnls_small
from joulesearch.report import aggregate, ORDER


def test_power_integration_includes_window_edges():
    # No NVML/device access: a known linear power trace integrates to 220 J.
    monitor = object.__new__(PowerMonitor)
    monitor.start, monitor.end = 10.0, 14.0
    monitor.errors = []
    monitor.samples = [
        {"seconds": 10.5, "watts": 20.0, "used_bytes": 100},
        {"seconds": 13.5, "watts": 90.0, "used_bytes": 200},
    ]
    result = monitor.result()
    assert result["joules"] == pytest.approx(220.0)
    assert result["average_watts"] == pytest.approx(55.0)
    assert result["device_peak_used_bytes"] == 200
    assert result["max_sample_gap_seconds"] == 3
    monitor.samples = []
    with pytest.raises(RuntimeError, match="insufficient"):
        monitor.result()


def test_nonnegative_cost_fit_and_boundary_solution():
    a = np.array([[1, 0, 0], [1, 2, 0], [1, 0, 3], [1, 2, 3]], float)
    coef, error = nnls_small(a, a @ np.array([2., 3., 4.]))
    np.testing.assert_allclose(coef, [2, 3, 4], atol=1e-12)
    assert error < 1e-20
    coef, _ = nnls_small(np.eye(3), np.array([-3., 2., 4.]))
    np.testing.assert_array_equal(coef, [0, 2, 4])


def test_dataset_splits_are_disjoint_complete_and_repeatable(tmp_path):
    path = tmp_path / "glove-100-angular.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("train", data=np.ones((20, 4), np.float32))
        f.create_dataset("test", data=np.ones((10000, 4), np.float32))
        f.create_dataset("neighbors", data=np.zeros((10000, 10), np.int32))
    a = prepare("glove-100-angular", tmp_path)
    b = prepare("glove-100-angular", tmp_path)
    assert a == b
    parts = list(a["splits"].values())
    assert [len(p) for p in parts] == [1000, 1000, 8000]
    assert sorted(x for p in parts for x in p) == list(range(10000))
    assert a["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_recall_uses_neighbor_sets_and_penalizes_duplicates():
    actual = np.array([[1, 1, 3], [6, 5, 4]])
    expected = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k(actual, expected) == pytest.approx(5 / 6)


@pytest.fixture
def report_records(tmp_path):
    def write(path, value):
        path.write_text(json.dumps(value))
    write(tmp_path / "environment.json", {"rounds": 5})
    for dataset in ["glove-100-angular", "sift-128-euclidean"]:
        folder = tmp_path / dataset
        folder.mkdir()
        write(folder / "dataset_manifest.json", {"database_count": 100, "dimensions": 4, "metric": "l2"})
        write(folder / "complete.json", {"complete": True})
        write(folder / "frozen.json", {"configurations": {"1": {}, "32": {}}})
        frozen_hash = hashlib.sha256((folder / "frozen.json").read_bytes()).hexdigest()
        for batch in [1, 32]:
            for method in ORDER:
                write(folder / f"quality-b{batch}-{method}.json", {
                    "query_count": 8000, "frozen_sha256": frozen_hash,
                    "recall_at_10": .80 if method == "int4" else .97,
                    "resident_index_bytes": 1600 if method == "fp32" else 500,
                    "gpu_index_bytes": 1600 if method == "fp32" else 500,
                    "tracked_peak_gpu_bytes": 2000, "settings": {},
                })
                for round_id in range(5):
                    write(folder / f"power-b{batch}-r{round_id}-{method}.json", {
                        "frozen_sha256": frozen_hash, "seconds": 30,
                        "joules_per_query": .8 if method == "energy" else 1.,
                        "queries_per_second": 100., "calls": [[0, batch, .01]],
                        "refinement_fraction": .1, "residual_payload_bytes_per_query": 20,
                        "device_peak_used_bytes": 2000, "max_sample_gap_seconds": .1,
                        "telemetry_errors": [], "queries": 3000,
                    })
    return tmp_path


def test_report_classifies_targets_and_rejects_incomplete_evidence(report_records):
    result = aggregate(report_records)
    assert result["all_targets_pass"]
    assert len(result["rows"]) == 24
    c = result["groups"][0]["comparison"]
    assert c["static_reference"] == "int8"
    assert c["energy_saving_fraction"] == pytest.approx(.2)
    assert c["memory_ratio"] == pytest.approx(3.2)
    missing = report_records / "glove-100-angular" / "power-b1-r0-energy.json"
    missing.unlink()
    with pytest.raises(ValueError, match="fewer than five"):
        aggregate(report_records)


def test_report_rejects_changed_frozen_configuration(report_records):
    path = report_records / "glove-100-angular" / "frozen.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        aggregate(report_records)


def test_report_retains_negative_results(report_records):
    folder = report_records / "glove-100-angular"
    for path in folder.glob("power-b1-*-energy.json"):
        record = json.loads(path.read_text())
        record["joules_per_query"] = 1.5
        record["calls"] = [[0, 1, .02]]
        path.write_text(json.dumps(record))
    result = aggregate(report_records)
    assert not result["all_targets_pass"]
    comparison = result["groups"][0]["comparison"]
    assert not comparison["energy_pass"]
    assert not comparison["latency_pass"]
    assert comparison["energy_saving_fraction"] == pytest.approx(-.5)
