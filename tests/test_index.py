import numpy as np
import pytest
from joulesearch import Config, build, load
from joulesearch.index import pack4, unpack4, stable_topk


def test_pack_roundtrip():
    c = np.random.default_rng(1).integers(0, 16, (31, 100), dtype=np.uint8)
    np.testing.assert_array_equal(c, unpack4(pack4(c)))
    with pytest.raises(ValueError): pack4(np.array([[16, 0]]))
    with pytest.raises(ValueError): pack4(np.ones((3, 3), dtype=int))


@pytest.mark.parametrize("metric", ["cosine", "l2"])
@pytest.mark.parametrize("dim", [3, 16, 101])
def test_exact_and_padding(metric, dim):
    rng = np.random.default_rng(3)
    x, q = rng.normal(size=(73, dim)), rng.normal(size=(5, dim))
    index = build(x, metric, Config(kind="fp32"))
    if metric == "cosine":
        expected = 1 - (q / np.linalg.norm(q, axis=1)[:, None]) @ (x / np.linalg.norm(x, axis=1)[:, None]).T
    else:
        expected = ((q[:, None] - x) ** 2).sum(axis=2)
    ids = np.argsort(expected, axis=1, kind="stable")[:, :10]
    result = index.search(q)
    np.testing.assert_array_equal(result.ids, ids)
    np.testing.assert_allclose(result.distances, np.take_along_axis(expected, ids, 1), atol=1e-4)


def test_rotation_preserves_norms_and_determinism():
    x = np.random.default_rng(7).normal(size=(51, 19))
    a, b = build(x, "l2"), build(x, "l2")
    for key in a.arrays: np.testing.assert_array_equal(a.arrays[key], b.arrays[key])
    r = a.arrays["rotation"]
    np.testing.assert_allclose(r.T @ r, np.eye(20), atol=3e-7)


@pytest.mark.parametrize("kind", ["fp32", "int8", "int4", "progressive"])
def test_serialization(tmp_path, kind):
    rng = np.random.default_rng(2)
    x, q = rng.normal(size=(300, 13)), rng.normal(size=(3, 13))
    a = build(x, config=Config(kind=kind))
    p = tmp_path / "index.npz"
    a.save(p)
    b = load(p)
    np.testing.assert_array_equal(a.search(q).ids, b.search(q).ids)
    np.testing.assert_array_equal(a.search(q).distances, b.search(q).distances)
    assert a.resident_bytes == b.resident_bytes


def test_zero_duplicate_and_ties():
    with pytest.raises(ValueError): build(np.zeros((10, 4)))
    a = build(np.zeros((20, 4)), "l2")
    result = a.search(np.zeros((1, 4)))
    np.testing.assert_array_equal(result.ids, np.arange(10)[None])
    np.testing.assert_array_equal(result.distances, np.zeros((1, 10)))
    b = build(np.tile([1, 2, 3], (300, 1)))
    np.testing.assert_array_equal(b.search([[1, 2, 3]], mode="full").ids, np.arange(10)[None])
    np.testing.assert_array_equal(stable_topk(np.array([1, 1, 2, 2, 0]), 3), [2, 3, 0])


def test_invalid_inputs():
    for x in [[], [[1, np.nan]], [[np.inf]], [[1 + 2j]], [1, 2]]:
        with pytest.raises(ValueError): build(x)
    with pytest.raises(ValueError): build([[1, 2]], metric="bad")
    a = build(np.ones((12, 2)))
    for kw in [{"k": 0}, {"k": 13}, {"budget": -1}, {"budget": np.nan}, {"mode": "bad"}, {"cost_intercept": 0}]:
        with pytest.raises(ValueError): a.search([[1, 2]], **kw)
    with pytest.raises(ValueError): a.search([[1, 2, 3]])
    with pytest.raises(ValueError): a.search([[0, 0]])


def test_full_refinement_and_zero_budget():
    rng = np.random.default_rng(11)
    a = build(rng.normal(size=(1027, 20)))
    q = rng.normal(size=(4, 20))
    base = a.search(q, mode="base")
    for mode in ["energy", "uncertainty"]:
        np.testing.assert_array_equal(base.ids, a.search(q, mode=mode, budget=0).ids)
    full = a.search(q, mode="full")
    assert full.stats["refined_vectors"] == 1027 * 4
    assert full.stats["refinement_fraction"] == 1
    # Equal tile costs must produce the uncertainty-only ordering.
    np.testing.assert_array_equal(a.search(q, mode="energy", cost_slope=0).ids,
                                  a.search(q, mode="uncertainty").ids)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_adversarial_all_candidates_need_refinement(backend):
    if backend == "cuda":
        pytest.importorskip("joulesearch._cuda")
    # Identical nontrivial vectors create equal coarse scores and positive
    # residual bounds. Every candidate overlaps the kth-score boundary.
    vector = np.random.default_rng(57).normal(size=(1, 17))
    a = build(np.repeat(vector, 2049, axis=0))
    # BLAS rotation can differ by an ULP across row microkernels. Make the
    # encoded rows exactly identical so this fixture truly tests score ties.
    for name, array in a.arrays.items():
        if name != "rotation": array[:] = array[0]
    if backend == "cuda": a.to_gpu()
    for mode in ["uncertainty", "energy"]:
        r = a.search(vector, mode=mode, budget=1)
        assert r.stats["refined_vectors"] == 2049
        assert r.stats["refinement_fraction"] == 1
        np.testing.assert_array_equal(r.ids, np.arange(10)[None])
        np.testing.assert_allclose(r.distances, a.search(vector, mode="full").distances, atol=1e-6)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_duplicate_input_repeatability_with_float_roundoff(backend):
    if backend == "cuda": pytest.importorskip("joulesearch._cuda")
    vector = np.random.default_rng(57).normal(size=(1, 17))
    a = build(np.repeat(vector, 2049, axis=0), config=Config(backend=backend))
    full = a.search(vector, mode="full")
    for mode in ["uncertainty", "energy"]:
        first = a.search(vector, mode=mode, budget=1)
        repeated = a.search(vector, mode=mode, budget=1)
        np.testing.assert_array_equal(first.ids, repeated.ids)
        np.testing.assert_array_equal(first.ids, full.ids)
        np.testing.assert_allclose(first.distances, full.distances, atol=1e-6)
        assert first.stats["refinement_fraction"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("metric", ["cosine", "l2"])
@pytest.mark.parametrize("kind", ["fp32", "int8", "int4", "progressive"])
def test_cuda_reference(metric, kind):
    pytest.importorskip("joulesearch._cuda")
    rng = np.random.default_rng(13)
    x, q = rng.normal(size=(1031, 19)), rng.normal(size=(7, 19))
    a = build(x, metric, Config(kind=kind))
    for mode in ["base", "full", "uncertainty", "energy"]:
        a.close(); cpu = a.search(q, mode=mode, budget=.4)
        a.to_gpu(); gpu = a.search(q, mode=mode, budget=.4)
        np.testing.assert_array_equal(cpu.ids, gpu.ids)
        np.testing.assert_allclose(cpu.distances, gpu.distances, atol=5e-5)
        assert cpu.stats["refined_vectors"] == gpu.stats["refined_vectors"]
        assert gpu.stats["tracked_peak_gpu_bytes"] >= a.gpu_index_bytes


@pytest.mark.gpu
def test_cuda_ties_and_small_database():
    pytest.importorskip("joulesearch._cuda")
    for n in [1, 7, 255, 257, 700]:
        a = build(np.zeros((n, 4)), "l2", Config(backend="cuda"))
        for mode in ["full", "energy"]:
            r = a.search(np.zeros((2, 4)), k=min(n, 10), mode=mode)
            np.testing.assert_array_equal(r.ids, np.tile(np.arange(min(n, 10)), (2, 1)))


@pytest.mark.gpu
@pytest.mark.parametrize("k", [1, 10, 100])
def test_cuda_multilevel_topk(k):
    pytest.importorskip("joulesearch._cuda")
    rng = np.random.default_rng(110)
    a = build(rng.normal(size=(20003, 17)), "l2")
    q = rng.normal(size=(2, 17))
    expected = a.search(q, k=k, mode="full")
    a.to_gpu()
    actual = a.search(q, k=k, mode="full")
    np.testing.assert_array_equal(actual.ids, expected.ids)
    np.testing.assert_allclose(actual.distances, expected.distances, atol=3e-5)
