> Archived original-study documentation. For the candidate-only follow-up and its separate confirmation protocol, see the root README and results/report.html.

# JouleSearch research design

JouleSearch tests whether selective residual decoding can reduce GPU energy per vector query while keeping retrieval quality and memory usage within explicit constraints. It is a research prototype. It does not establish a new state-of-the-art quantizer or an improvement over TurboQuant.

## Related work and contribution boundary

| Work | Established contribution | Relationship to this prototype |
|---|---|---|
| [TurboQuant](https://arxiv.org/abs/2504.19874) | Random rotations, scalar quantization, and a residual QJL estimator for inner products, with distortion analysis | Rotation and residual correction are prior art. JouleSearch uses ordinary symmetric min/max quantization and does not implement TurboQuant's estimator or inherit its guarantees. |
| [Extended RaBitQ](https://arxiv.org/abs/2409.09913) and the [RaBitQ library](https://vectordb-ntu.github.io/RaBitQ-Library/rabitq/estimator/) | Multi-bit randomized vector codes, distance estimators and progressive reranking | Approximation followed by selective refinement is established. JouleSearch does not claim that concept as novel. |
| [FaTRQ](https://arxiv.org/abs/2601.09985) | Tiered residual codes, progressive distance refinement, early termination and a CXL accelerator | Residual refinement and hardware-aware data movement are also prior art. This study instead keeps both code streams in one consumer GPU. |
| [IVF-RaBitQ (GPU)](https://arxiv.org/abs/2602.23999) | GPU-native low-bit encoding and fused distance/search kernels integrated with IVF | Quantized vector search on GPUs is established. JouleSearch does not claim to be the first GPU implementation of randomized quantization. |
| [Jasper](https://arxiv.org/abs/2601.07048) | GPU Vamana graph search with RaBitQ codes and kernels designed around GPU utilization | GPU layout and execution are important prior work. This study uses exhaustive compressed scanning, not a competing graph index. |
| [RaBitQ-SSD](https://arxiv.org/abs/2610.02652) | Split codes, bound-guided pruning and asynchronous scheduling of additional reads | Selectively fetching more code precision to reduce data movement is established beyond GPU memory. The study's empirical energy cost model is the narrower experimental variable. |

The narrower hypothesis is that tile ranking using measured refinement costs improves GPU joules per query over ranking by uncertainty alone. The search of these sources did not establish an identical implementation, but it is not an exhaustive novelty review. An experimental contribution is not evidence of patent novelty or a new theoretical result. The report therefore describes an evaluated hypothesis, not an invented breakthrough.

The literature check was updated on 2026-11-05. It included searches for GPU vector-search energy, adaptive precision, tile refinement and progressive RaBitQ codes, then checked the primary papers and author documentation above. No claim that RaBitQ lacks GPU support is made: the 2026 GPU papers directly contradict that premise. Newer search and storage systems should be evaluated as future baselines before making a broader efficiency claim.

No paper's published energy or speed numbers are inserted into the measured comparison. The paper discussions provide context; all quantitative comparisons in this package run on the same GPU and inputs.

## Encoding

For each vector, zero-pad an odd dimension to an even dimension. A seeded QR decomposition produces a fixed orthogonal matrix R. Cosine vectors are normalized first; Euclidean vectors retain their original norm. Transform z = xR.

Encode the base as q0 = round(z / s0), where s0 = max(abs(z))/7 and q0 is clipped to [-7,7]. Store q0 + 8 in packed nibbles. Quantize the residual z - s0*q0 with the same procedure, producing q1 and s1. Store the original squared norm and the base reconstruction-error norm in float32. The quantizer's scale for an all-zero vector is one.

For d dimensions, the progressive GPU index contains d bytes of codes and 16 bytes of metadata per vector. The implicit row number is the vector ID, so there is no additional ID array. The host also holds R and a copy of the index arrays. Reports distinguish these arrays, GPU buffers, serialization size and device-wide memory samples.

This is an **8-bit-per-coordinate progressive representation**, consisting of two 4-bit streams. Calling it a 4-bit total index would be incorrect. Metadata and padding reduce the nominal fourfold compression relative to FP32.

## Search rule

Higher scores rank first. Cosine uses q dot x; Euclidean uses 2(q dot x) - ||x||² - ||q||². The stored original norm is used in all quantized Euclidean methods.

Let tau be the kth base score. For vector i, radius_i is ||q|| times the stored base error norm, doubled for Euclidean scoring. Define ambiguity_i = max(0, radius_i - abs(base_score_i - tau)).

A tile contains 256 consecutive vectors. Its risk is the sum of ambiguity over its eligible vectors. Its estimated refinement cost is a + b*c, where c is the eligible-vector count and a,b are nonnegative coefficients derived from calibration measurements. Rank tiles by risk/cost; the uncertainty ablation ranks by risk alone. Decode corrections only for eligible vectors in selected tiles, then recompute top-k. Ties resolve to the lowest vector ID.

The interval motivates an ambiguity heuristic. The resulting approximate algorithm does **not** guarantee exact top-k: decisions use the original coarse threshold, retained scores can have different precision, and the residual is itself quantized. Returning a bounded-error candidate is not equivalent to guaranteeing retrieval recall.

Cost estimation fits E/query = c0 + c1*selected_tiles + c2*refined_vectors using nonnegative least squares on calibration workloads. If differential cost cannot be identified, all tiles receive equal cost and the energy rule reduces to uncertainty ranking. The serialized calibration records expose this case.

## Experimental protocol

Use the complete GloVe-100-angular and SIFT-128-euclidean databases. Split the 10,000 official queries by a seed-42 permutation into 1,000 calibration, 1,000 development and 8,000 final-test queries. Save hashes and exact query IDs.

Calibrate costs on the calibration split. On the development split, search refinement budgets 0.025, 0.05, 0.1, 0.25, 0.5 and 1.0. Select the lowest measured-energy candidate reaching Recall@10 >= 0.95. If none qualifies, retain the highest recall and explicitly mark target failure. Write frozen settings and hash them before the first final-test result.

Every power window, including calibration and development, repeats the first 128 query IDs from its respective split. Thus 872 of the 1,000 reserved calibration queries are unused in this implementation. Development recall uses all 1,000 development queries; final recall uses all 8,000 test queries. The energy sample and the quality evaluation have different coverage, which must remain explicit in reported results.

Measure final retrieval quality over all 8,000 held-out queries. Energy windows cycle over the same first 128 held-out query IDs for every method, finishing complete cycles. Report this subset rather than implying energy was measured separately on every held-out query. Run batches of one and 32, at least 30 seconds per window, five randomized rounds per method. Do not run competing GPU work while reproducing the study.

Power is sampled approximately every 100 ms with NVML, using a background thread while native kernels release the Python GIL. Integrate the gross GPU-board watt samples over elapsed time and divide by completed queries. Preserve all samples and per-call latencies. CUDA kernels, top-k, host query preparation, transfers and waiting contribute to the measured wall-clock window. Model building and index transfer occur outside query windows and are reported separately.

## Limits and rejection conditions

This study uses one consumer GPU under Windows WDDM. It cannot establish performance on modern datacenter GPUs, power at the wall socket, cloud-billing savings, or general superiority over production ANN indexes. The baselines scan the entire database; graph and inverted-file indexes are outside the measured comparison.

Selective refinement adds a risk scan, tile sorting, another kernel and another top-k pass. On a small GPU, these costs may exceed savings from reading fewer residuals. A finding of lower memory but higher energy rejects the joint efficiency hypothesis for the measured setting.

Primary targets are >=2x lower index storage than FP32, Recall@10 >=0.95, >=10% lower joules/query than the lowest-energy qualifying static quantized baseline, and p95 latency within 10% of that baseline. These are evaluation criteria, not results. Report every failed criterion.

## Worst-case verification

Identical encoded copies of a nontrivial vector produce equal coarse scores and positive residual-error bounds. All candidates then overlap the kth-score threshold. Tests require the selective path at budget 1 to refine every candidate and resolve distance ties deterministically. `scripts/worst_case.py` additionally records 100 warmed latency samples for full decoding and both selective rules on 65,536 such vectors. It deliberately makes no energy claim: this diagnostic does not use the randomized 30-second power protocol. Its result belongs beside the main report as evidence of refinement overhead.

The stress fixture copies the first encoded row into every row to create exact computed-score ties. Ordinary BLAS rotation of duplicate input rows can differ by one floating-point unit across row kernels; CPU and GPU dot-product reductions can then order those nearly equal scores differently. A separate duplicate-input test checks repeatability and agreement with full decoding on each backend. The lowest-ID tie rule applies to equal computed scores, not every mathematically equal original-vector distance under floating-point approximation.

## Interpreting the energy ablation

Each rule selects its own budget on development data, as required by the quality-constrained protocol. The final uncertainty/energy comparison therefore evaluates the tuned policies as a whole. It does not isolate tile order at a fixed budget. The saved development grid provides that same-budget comparison on development queries only. Cost coefficients are fitted from four calibration windows and can be unstable when tiles and candidate counts are correlated or differential cost is small. The report preserves the coefficients, fit error and energy variability so those weaknesses remain inspectable.

## Failure analysis and a possible next experiment

The primary report evaluates each target separately. A development recall just above 0.95 can fall below it on held-out queries; selecting a feasible development budget is not a guarantee of test quality. Any later change motivated by the final results must use a fresh holdout for an unbiased confirmation. Do not silently retune the frozen run.

Budget search is a fixed, coarse six-point grid. In particular, it jumps from 0.5 to 1.0, so a better intermediate tradeoff could remain untested. Failure on this grid rejects the measured configuration's claim; it does not prove that every possible implementation or budget must fail.

The selective implementation has substantial fixed work even when very few residuals are read: a complete packed-base scan, coarse top-k, an uncertainty scan, tile ordering, a refinement launch and a second top-k. The fully decoded baseline fuses both code streams into one scoring pass and performs top-k once. Consequently, requested residual payload can fall sharply while total latency and energy rise. This is an implementation-based explanation to investigate, not a measured attribution of joules to individual kernels. The worst-case diagnostic exposes the extra latency when no residual reads can be avoided.

The packed scorer assigns one warp to each vector-query pair and does not explicitly share decoded vector data across queries. The FP32 baseline instead uses cuBLAS matrix multiplication. Different reuse and execution strategies are a plausible contributor to the batch-size results; this experiment does not isolate that cause. Poor performance of these packed kernels is not evidence that quantization is inherently less efficient.

A follow-up should profile individual kernel stages before changing the policy. Candidate experiments include reusing coarse top-k work, merging a compact refined candidate list, and fitting a cost model that separates fixed selection overhead from marginal residual work. Add stronger GPU ANN baselines before broad performance claims. Each follow-up needs a new configuration freeze and new result directory; the current negative results must remain intact.
