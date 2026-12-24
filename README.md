# JouleSearch

JouleSearch is an experimental GPU vector search engine. It scores every vector using a compact 4-bit representation, shortlists the closest candidates and uses another 4 bits per coordinate to refine only those scores. The project includes a NumPy reference implementation and CUDA kernels.

[Benchmark results](results/summary.csv) · [Recorded walkthrough](demo/JouleSearch-v2-demo.mp4) · [CUDA implementation](native/optimized.cuh) · [Tests](tests/) · [MIT license](LICENSE)

## Measured results

On a **GeForce GTX 1060 6 GB**, the compressed indexes used **71–72% less GPU index memory** than FP32 across 2.18 million vectors. The two datasets had 872 held-out queries each. Recall@10 records how many of the ten reference neighbors the search recovered on average.

| Dataset | Vectors | FP32 index | JouleSearch index | Memory saved | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe, 100 dimensions | 1,183,514 | 456.0 MiB | 130.9 MiB | 71.3% | 98.2% |
| SIFT, 128 dimensions | 1,000,000 | 492.1 MiB | 137.3 MiB | 72.1% | 95.8% |

**Energy depends on the batch size and baseline.** With 32 queries per batch, the shortlist method used 23.0% less GPU energy per query on GloVe and 21.0% less on SIFT than the optimized INT8 baseline. Single-query savings were below the 10% target on both datasets. FP32 used less energy per query for batches of 32 on this hardware, at the cost of a larger index.

See the [full measurements](results/summary.json), [frozen configuration](results/frozen.json) and [validation results](results/validation.json). Open [the interactive report](results/report.html) locally after cloning. The [original research notes](docs/RESEARCH.md) and [earlier protocol](docs/REPRODUCTION.md) provide context for the v2 implementation.

## Try it on a CPU

Use Python 3.10 or later in a virtual environment. From the repository root, install the project and run the small synthetic example. It checks that saving and loading an index preserves its search results.

```shell
python -m pip install -e ".[dev]"
python scripts/demo.py --output demo-index.npz
python -m pytest -q
```

The demo above exercises the original energy policy. To try the v2 shortlist directly, run this Python example.

```python
import numpy as np
from joulesearch import build

rng = np.random.default_rng(42)
vectors = rng.normal(size=(4096, 100)).astype(np.float32)
queries = rng.normal(size=(3, 100)).astype(np.float32)
index = build(vectors, metric="cosine")
result = index.search(queries, k=10, mode="shortlist", shortlist=256)
print(result.ids[0])
```

## Build the CUDA extension

The benchmark used Python 3.12, CUDA 12.8 and a GTX 1060 on Windows. The [build script](scripts/build_cuda.py) targets `sm_61` and uses MSVC on Windows. Set `JOULESEARCH_CUDA` or `JOULESEARCH_VCVARS` if the build tools are installed elsewhere. The repository ships source code, so build the extension locally before running the GPU tests.

```shell
python scripts/build_cuda.py
python -m pytest -q
python scripts/demo.py --cuda --output demo-index.npz
```

## How the shortlist works

The original energy-priority policy missed its energy target. Version 2 keeps the index format and changes how the GPU selects and reranks candidates.

- Optional CUDA-event timings for individual search stages.
- A fixed-size coarse shortlist, followed by residual correction and final top-k only on that shortlist.
- Four radix histogram passes select the coarse-score boundary without globally sorting every score. A prefix scan resolves boundary ties by ascending original vector ID. Candidate compaction order may vary, but result ordering is deterministic for equal computed scores.
- A shared-memory scorer reuses a decoded 32-vector, 32-coordinate tile across eight queries. Small batches use eight cooperating lanes per vector. The full index is never expanded into floating point.
- INT8 and full-residual baselines receive the same scorer. The FP32 L2 path reuses precomputed query norms.
- An ablation runs the original energy-priority policy with the improved scorer, separating execution improvements from candidate-selection changes.

The original uncertainty/energy modes retain their behavior with `scorer="legacy"`. `mode="shortlist"` defaults to the improved scorer. A shortlist can miss true neighbors outside its coarse candidates; quality must be measured rather than assumed.

## Search and profile a saved index

After creating `demo-index.npz` above, run the following example on a CUDA system.

```python
from joulesearch import load
index = load("demo-index.npz", backend="cuda")
result = index.search(queries, k=10, mode="shortlist", shortlist=256)
profile = index.search(queries, k=10, mode="shortlist", shortlist=256, profile=True)
print(result.ids, result.distances)
print(profile.stats["stages_ms"])
```

The example shortlist size is illustrative. Use the frozen size for the matching dataset and batch when reproducing a measured result. `shortlist` must be an integer at least k and is capped at the database size. Search k remains limited to 100. Scorers are `auto`, `legacy` and `tiled`; `tiled` selects the eight-lane kernel below batch eight and the shared-memory kernel at batch eight or larger. Existing save/load index artifacts remain compatible.

For the command-line interface, save the example query array with `np.save("queries.npy", queries)`.

```powershell
python -m joulesearch search demo-index.npz queries.npy --backend cuda --mode shortlist --shortlist 256 --profile --output neighbors.npz
```

Do not include profiling instrumentation in energy comparisons. CUDA-event times include stream gaps and launch overhead; they are not isolated per-kernel energy measurements.

## Reproduce the v2 benchmark

The preparation script downloads the public ANN-Benchmarks GloVe-100-angular and SIFT-128-euclidean datasets and rebuilds all indexes locally. The repository includes the measured results, source and frozen settings. It omits the original datasets, generated indexes and compiled binaries. Run these commands with the virtual environment active and a compatible NVIDIA GPU.

```powershell
python scripts/prepare_followup.py --data data --indexes indexes --manifest results-new/artifact_manifest.json
python scripts/run_followup.py develop --data data --indexes indexes --original-results reference/original-results --results results-new
python scripts/stabilize_selection.py --results results-new
python scripts/run_followup.py confirm --data data --indexes indexes --original-results reference/original-results --results results-new
python scripts/verify_followup.py --data data --results results-new
python scripts/report_followup.py --results results-new
```

After selection, resume only the `confirm` step. The full run takes over an hour and includes 24 development energy windows and at least 120 confirmation energy windows, each lasting at least 30 seconds, plus quality evaluation, warming and transfers. Avoid competing GPU work. Runs resume only with matching computation and runner fingerprints. Use a new result directory after an algorithm change. The old `study` and `report` CLI commands still implement the original six-method protocol; use the scripts above for v2.

### Query separation and selection

The original seeded split reserved 1,000 calibration queries but measured only its first 128. This follow-up uses its remaining **872 previously unused queries per dataset** for confirmation. They are disjoint from the original 1,000 development and 8,000 test queries. The original development queries choose among shortlist sizes 32, 64, 128, 256, 512 and 1,024. Settings reaching 0.96 development recall are eligible when attainable, otherwise the floor is 0.95. A documented amendment, applied before any confirmation, chooses the highest recall within 5% of the lowest eligible energy; the smallest shortlist breaks equal-recall ties. This 5% band is an engineering tolerance, not a confidence interval. The initial choices remain in `development_selection_initial.json`. Failure to reach 0.95 is retained as a failed quality target. All four choices are frozen before any confirmation result.

Quality uses all 872 confirmation queries. Energy uses matched repetitions of the first 128 confirmation IDs, completing whole cycles. Five randomized rounds compare FP32, INT8, full residual decoding, the original energy policy, that policy with the improved scorer, and candidate-only refinement. INT4 receives quality evaluation and would receive energy windows if it reached 0.95 recall. Each window is at least 30 seconds; raw power samples and every call latency are retained.

### Comparison criteria

The original study set four targets, including at least 2x smaller GPU index than FP32, recall at least 0.95, at least 10% lower GPU joules/query than the lowest-energy quality-qualified static quantized baseline, and p95 latency no more than 10% higher than that baseline. The follow-up conservatively includes full residual decoding alongside INT8/eligible INT4 in that static comparison. FP32 results are shown separately, even when they are better.

The report also compares against the original policy rerun on the same fresh workload. That comparison includes scorer improvements and must not be presented as evidence that the original energy-priority rule worked.

## Evidence and limits

- `results/profile-original.json`: development-only diagnostic stage timings before optimization. Instrumented source snapshots are under `results/profile-source/`.
- `results/probe-development.json`: first candidate implementation using a full radix sort; its source snapshot is in `results/sort-prototype-source/`.
- `results/probe-radix-development.json`: revised threshold-selector diagnostics on the same development workload.
- `results/frozen.json`: all selected configurations, source fingerprints, dataset hashes and confirmation IDs.
- `results/<dataset>/development-*.json`: all tuning outcomes, including poor-recall settings.
- `results/<dataset>/quality-*.json` and `neighbors-*.npz`: actual confirmation results for independent recall computation.
- `results/<dataset>/power-*.json`: raw NVML samples, latency calls, matched query IDs and frozen-setting hashes.
- `results/validation.json`: independent checks of freshness, dataset/source hashes, neighbors, whole cycles, window duration and numerical power integration.
- `results/summary.csv`, `summary.json`, `figures/` and `report.html`: derived findings.
- `results/tests.xml`: CPU/CUDA, tie, padding, invalid-input, serialization, full-refinement and profiling checks.

Energy is gross GPU-board energy, not wall-plug electricity. Owned GPU allocation counters include buffers and explicit CUB scratch, but exclude the CUDA context, cuBLAS internals and internal Thrust allocations. Device-wide sampled NVML peaks are kept separately. Payload counts describe requested residual bytes, not physical DRAM transactions. Index-build cost and encoding are unchanged; this follow-up makes no new build-energy claim.

The base representation is still scanned exhaustively. Cluster routing/IVF is a separate potential continuation with different candidate coverage and matched routed baselines. It is not implemented or included in the v2 efficiency claim. The original and follow-up public datasets do not establish generalization to all retrieval workloads.

## Sources

- [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks): datasets and reference neighbors.
- [CUDA 12.8 event management](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-runtime-api/group__CUDART__EVENT.html): timing API.
- [NVIDIA CCCL/CUB](https://github.com/NVIDIA/cccl): prefix scan implementation and the initial sort prototype.
- [Faiss indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes): background for future cluster routing.
- `docs/RESEARCH.md` retains the original TurboQuant/RaBitQ/FaTRQ literature comparison and contribution boundary.
