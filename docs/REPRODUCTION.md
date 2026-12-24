> Archived original-study documentation. For the candidate-only follow-up and its separate confirmation protocol, see the root README and results/report.html.

# Reproduction and evidence guide

## What a completed run contains

The implementation is a local research package, not a hosted service. The CUDA extension performs packed-code scoring and refinement directly. Python supplies validation, query rotation, calibration, orchestration and reports. No LLM, cloud account or power-limit change is involved.

The original six-week plan maps to these concrete artifacts:

| Planned deliverable | Artifact |
|---|---|
| Literature comparison and hypothesis | `docs/RESEARCH.md` |
| CUDA build and telemetry checks | `build/build_info.json`, `results/environment.json`, `results/toolchain.json` |
| Dataset integrity and query splits | `results/<dataset>/dataset_manifest.json` |
| Exact and quantized baselines | `joulesearch/index.py`, `native/search.cu` |
| NumPy reference and calibration | `joulesearch/index.py`, `joulesearch/experiment.py` |
| GPU selective refinement | `native/search.cu` |
| Frozen experiments and raw measurements | `results/<dataset>/frozen.json`, `quality-*.json`, `power-*.json` |
| Technical report and local viewer | `results/report.html`, `results/summary.csv` |
| Tests and independent result audit | `tests/`, `scripts/verify_results.py`, `results/validation.json` |
| Worst-case behavior | `scripts/worst_case.py`, `results/worst_case.json` |
| Runnable and recorded demonstrations | `scripts/demo.py`, `demo/JouleSearch-demo.mp4` |

This is a feasibility evaluation on one GPU. It is not an exhaustive novelty review, a multi-hardware replication or evidence of production readiness.

## Clean reproduction

Use the setup commands in the main README. The tested extension requires CPython 3.12 on 64-bit Windows and CUDA 12.8 runtime DLLs. Rebuild from source for another compatible setup; the supplied Windows build script targets Pascal compute capability 6.1. CPU tests can run without compiling CUDA:

```powershell
python -m pytest -m "not gpu" -q
python scripts/demo.py --output demo-index.npz
```

The primary measurements use one OpenBLAS thread. Set `OPENBLAS_NUM_THREADS=1` before Python starts; `scripts/run_study.py` also sets it before importing NumPy. Keep GPU applications idle, use the same display/power settings and let the runner finish whole windows. Do not change GPU power limits for this study.

Use a fresh results directory when changing the algorithm, compiler, workload or machine. The runner checks the computation-source hash on resumption; it does not guarantee that every environmental detail is unchanged. Preserve the original results directory as an immutable experiment record. Do not place a new experiment's measurements beside old ones.

## What the measurements mean

- **Quality:** membership Recall@10 against ANN-Benchmarks' supplied neighbors for every one of the 8,000 held-out queries. Distance ties can produce an equivalent ordering with slightly lower membership recall; retain the exact-FP32 control to expose that effect.
- **Energy:** gross GPU-board watt samples integrated over repeated workloads. Each final window cycles over the same 128 held-out query IDs and completes whole cycles. Divide by completed individual queries, including when the API processes 32 at once.
- **Latency:** elapsed wall time for one synchronous API call, including host preparation, transfers and result copying. Report per-batch median and p95, not kernel-only time.
- **Index memory:** all packed code, scale, norm and residual-bound arrays. Vector IDs are implicit row numbers. GPU index bytes exclude the host-side rotation matrix; resident host-array bytes include it. Both copies remain resident in this prototype.
- **Peak memory:** owned GPU buffers are counted exactly. NVML samples device-wide used memory, including other processes and context allocations; sampled peaks may miss brief allocations. Thrust and cuBLAS internal allocations are not included in owned-buffer counts.
- **Residual traffic:** counts requested residual code bytes plus residual scales. It is not a hardware DRAM counter and excludes cache-line overfetch, score buffers and other metadata reads.
- **Build cost:** CPU encoding wall time plus a separately recorded board-energy window that includes GPU construction/upload. GPU joules omit the CPU's compression electricity.

Build costs are single observations in the fixed order FP32, INT8, INT4, progressive; they do not use the five-round randomized query protocol. Startup state can affect those one-off observations. Treat them as recorded setup costs, not a statistically controlled build-energy comparison.

Every final energy JSON retains sample timestamps, watts, temperatures, utilization, device-used memory, query counts and per-call durations. The technical report's variability uses all five rounds, not the best run. The paired interval is descriptive and approximate with only five rounds.

## Audit a completed run

```powershell
python scripts/verify_results.py --data data --results results
python -m joulesearch report --results results
```

The verifier independently recomputes recall from saved neighbor arrays and integrates every power trace from its relative timestamps. It checks dataset hashes, split disjointness, fixed workload IDs, source fingerprints and minimum durations. The report refuses incomplete datasets, changed frozen settings or fewer than five rounds.

To run the all-candidate stress diagnostic, wait until energy measurement finishes, then run `python scripts/worst_case.py --output results/worst_case.json` and regenerate the report. Do not run tests or demos that use CUDA concurrently with the primary benchmark.

## Honest portfolio wording

Describe this work as a proposed and evaluated energy-informed refinement policy. Report the measured encoding size, held-out recall and comparison outcome. If the energy or latency target fails, say that the experiment rejected the complete hypothesis on the measured hardware. A negative result with reproducible code and controlled comparisons remains a concrete engineering result.
