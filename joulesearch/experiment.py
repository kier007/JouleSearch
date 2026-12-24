"""Frozen calibration/development/test protocol and auditable power measurements."""
from __future__ import annotations
import gc
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time
import numpy as np

from .data import DATASETS, read_dataset, recall_at_k, sha256
from .energy import PowerMonitor, hardware
from .index import build, load, Config

METHODS = ["fp32", "int8", "int4", "full", "uncertainty", "energy"]
BUDGETS = [.025, .05, .1, .25, .5, 1.0]


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def source_hash():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    critical=[root/"joulesearch"/name for name in ["__init__.py","index.py","data.py","energy.py","experiment.py"]]
    for p in sorted([*critical, *root.glob("native/*.cu"), *root.glob("native/*.cuh")]):
        h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def quality(index, queries, truth, batch_size, settings):
    ids, latencies = [], []
    refinement, peak = 0, 0
    for lo in range(0, len(queries), batch_size):
        r = index.search(queries[lo:lo+batch_size], **settings)
        ids.append(r.ids); latencies.append(r.stats["elapsed_seconds"])
        refinement += r.stats["refined_vectors"]
        peak = max(peak, r.stats["tracked_peak_gpu_bytes"])
    all_ids = np.concatenate(ids)
    return {"recall_at_10": recall_at_k(all_ids, truth),
            "query_count": len(queries), "median_latency_ms": float(np.median(latencies)*1000),
            "p95_latency_ms": float(np.percentile(latencies,95)*1000),
            "refinement_fraction": refinement/(len(queries)*index.n),
            "tracked_peak_gpu_bytes": peak}, all_ids


def measure(index, queries, batch_size, settings, seconds=30.0):
    """Complete whole cycles of an identical 128-query workload for every method."""
    workload = queries[:128]
    for lo in range(0, len(workload), batch_size): index.search(workload[lo:lo+batch_size], **settings)
    calls, count, refined, tiles, residual_bytes = [], 0, 0, 0, 0
    with PowerMonitor() as monitor:
        start = time.perf_counter()
        while True:
            for lo in range(0, len(workload), batch_size):
                result = index.search(workload[lo:lo+batch_size], **settings)
                size = len(workload[lo:lo+batch_size])
                calls.append([lo, size, result.stats["elapsed_seconds"]])
                count += size
                refined += result.stats["refined_vectors"]
                tiles += result.stats["selected_tiles"]
                residual_bytes += result.stats["residual_payload_bytes"]
            if time.perf_counter()-start >= seconds: break
    power = monitor.result()
    durations = np.asarray([x[2] for x in calls])
    return {**power, "queries": count, "calls": calls,
            "joules_per_query": power["joules"]/count,
            "queries_per_second": count/power["seconds"],
            "median_latency_ms": float(np.median(durations)*1000),
            "p95_latency_ms": float(np.percentile(durations,95)*1000),
            "refined_vectors_per_query": refined/count,
            "selected_tiles_per_query": tiles/count,
            "residual_payload_bytes_per_query": residual_bytes/count,
            "refinement_fraction": refined/(count*index.n)}


def nnls_small(a, b):
    """Exact active-set enumeration for three nonnegative coefficients."""
    best = np.zeros(a.shape[1]); best_error = float(b@b)
    for mask in itertools.product([False, True], repeat=a.shape[1]):
        if not any(mask): continue
        columns = np.flatnonzero(mask)
        solution = np.linalg.lstsq(a[:,columns], b, rcond=None)[0]
        if (solution < 0).any(): continue
        full = np.zeros(a.shape[1]); full[columns]=solution
        error = float(np.sum((a@full-b)**2))
        if error < best_error: best, best_error = full, error
    return best, best_error


def calibrate_cost(index, q, batch_size, output, seconds):
    rows=[]
    for budget in [.025,.1,.5,1.0]:
        settings={"mode":"uncertainty","budget":budget}
        print(f"  cost calibration budget={budget}",flush=True)
        path=output/f"cost-b{batch_size}-{budget}.json"
        if path.exists(): r=json.loads(path.read_text())
        else:
            r=measure(index,q,batch_size,settings,seconds)
            write_json(path,r)
        rows.append(r)
    a=np.asarray([[1,r["selected_tiles_per_query"],r["refined_vectors_per_query"]] for r in rows])
    b=np.asarray([r["joules_per_query"] for r in rows])
    scale=np.maximum(np.max(a,axis=0),1)
    coef,error=nnls_small(a/scale,b);coef=coef/scale
    if coef[1]+coef[2] <= 1e-12:
        intercept,slope=1.0,0.0
        status="No identifiable positive differential refinement cost; equal costs used."
    else:
        normalizer=max(coef[1],coef[2],1e-12)
        intercept=max(float(coef[1]/normalizer),1e-6)
        slope=float(coef[2]/normalizer)
        status="Nonnegative empirical cost model; coefficients are estimates, not per-tile power measurements."
    return {"cost_intercept":intercept,"cost_slope":slope,
            "coefficients_joules":coef.tolist(),"residual_sum_squares":error,"status":status,
            "calibration_window_seconds":seconds}


def choose_settings(index,q,truth,batch_size,cost,output,seconds):
    selected={}
    for mode in ["uncertainty","energy"]:
        candidates=[]
        for budget in BUDGETS:
            settings={"mode":mode,"budget":budget,
                      "cost_intercept":cost["cost_intercept"],"cost_slope":cost["cost_slope"]}
            path=output/f"dev-b{batch_size}-{mode}-{budget}.json"
            if path.exists(): record=json.loads(path.read_text())
            else:
                qa,_=quality(index,q,truth,batch_size,settings)
                # Measure every candidate, including failed recall targets, to retain tradeoffs.
                measured=measure(index,q,batch_size,settings,seconds)
                record={"settings":settings,"quality":qa,"measurement":measured}
                write_json(path,record)
            candidates.append(record)
            print(f"  development {mode} budget={budget}: recall={record['quality']['recall_at_10']:.4f}, J/q={record['measurement']['joules_per_query']:.6f}",flush=True)
        feasible=[r for r in candidates if r["quality"]["recall_at_10"]>=.95]
        if feasible:
            winner=min(feasible,key=lambda r:r["measurement"]["joules_per_query"])
            reason="minimum development energy among candidates with recall >= 0.95"
        else:
            winner=min(candidates,key=lambda r:(-r["quality"]["recall_at_10"],r["measurement"]["joules_per_query"]))
            reason="recall target not reached; highest-recall candidate retained, then lowest energy"
        selected[mode]={"settings":winner["settings"],"selection_reason":reason,
                        "development_recall":winner["quality"]["recall_at_10"],
                        "development_joules_per_query":winner["measurement"]["joules_per_query"]}
    return selected


def study(data_dir,index_dir,result_dir,seconds=30.0,rounds=5,datasets=None):
    if seconds < 30 or rounds < 5: raise ValueError("study requires >=30-second windows and >=5 rounds")
    data_dir,index_dir,result_dir=map(Path,(data_dir,index_dir,result_dir))
    index_dir.mkdir(parents=True,exist_ok=True);result_dir.mkdir(parents=True,exist_ok=True)
    environment={"hardware":hardware(),"python":platform.python_version(),"numpy":np.__version__,
                 "source_sha256":source_hash(),"window_seconds":seconds,"rounds":rounds,
                 "power_limit_changes":False,"query_transfer_and_preprocessing_included":True}
    env_path=result_dir/"environment.json"
    if env_path.exists():
        prior=json.loads(env_path.read_text())
        if prior["source_sha256"]!=environment["source_sha256"]:
            raise ValueError("source changed since experiment began; use a new result directory")
    else: write_json(env_path,environment)
    for name in datasets or list(DATASETS):
        print(f"DATASET {name}",flush=True)
        out=result_dir/name;out.mkdir(exist_ok=True)
        x,calq,_,manifest=read_dataset(name,data_dir,"calibration")
        write_json(out/"dataset_manifest.json",manifest)
        if sha256(data_dir/f"{name}.hdf5")!=manifest["sha256"]:raise ValueError("dataset hash mismatch")
        paths={kind:index_dir/f"{name}-{kind}.npz" for kind in ["fp32","int8","int4","progressive"]}
        for kind,path in paths.items():
            if not path.exists():
                print(f"  build {kind}",flush=True)
                with PowerMonitor() as monitor:
                    ix=build(x,manifest["metric"],Config(kind=kind,backend="cuda"))
                record={"build_seconds":ix.build_seconds,"resident_bytes":ix.resident_bytes,
                        "gpu_index_bytes":ix.gpu_index_bytes,"measurement":monitor.result()}
                ix.save(path);write_json(out/f"build-{kind}.json",record);ix.close();del ix;gc.collect()
        del x;gc.collect()
        # Read query arrays without loading the database a second time.
        import h5py
        with h5py.File(data_dir/f"{name}.hdf5","r") as f:
            allq=f["test"][:].astype(np.float32);alltruth=f["neighbors"][:,:10].astype(np.int32)
        dev_ids=np.asarray(manifest["splits"]["development"])
        test_ids=np.asarray(manifest["splits"]["test"])
        devq,devtruth=allq[dev_ids],alltruth[dev_ids]
        frozen_path=out/"frozen.json"
        if frozen_path.exists():
            frozen=json.loads(frozen_path.read_text())
        else:
            frozen={"source_sha256":environment["source_sha256"],"dataset_sha256":manifest["sha256"],
                    "selection_split":"development","cost_split":"calibration","configurations":{}}
            ix=load(paths["progressive"],backend="cuda")
            for batch in [1,32]:
                print(f"  CALIBRATION batch={batch}",flush=True)
                cost=calibrate_cost(ix,calq,batch,out,seconds)
                selected=choose_settings(ix,devq,devtruth,batch,cost,out,seconds)
                frozen["configurations"][str(batch)]={"cost_model":cost,**selected}
            ix.close();del ix;gc.collect()
            frozen["frozen_at_unix_seconds"]=time.time();write_json(frozen_path,frozen)
        frozen_hash=sha256(frozen_path)
        testq,testtruth=allq[test_ids],alltruth[test_ids]
        for batch in [1,32]:
            for method in METHODS:
                record_path=out/f"quality-b{batch}-{method}.json"
                if record_path.exists():continue
                kind=method if method in {"fp32","int8","int4"} else "progressive"
                ix=load(paths[kind],backend="cuda")
                settings=frozen["configurations"][str(batch)][method]["settings"] if method in {"uncertainty","energy"} else {"mode":"full" if method=="full" else "base"}
                qa,ids=quality(ix,testq,testtruth,batch,settings)
                record={**qa,"method":method,"batch_size":batch,"settings":settings,"frozen_sha256":frozen_hash,
                        "resident_index_bytes":ix.resident_bytes,"gpu_index_bytes":ix.gpu_index_bytes}
                write_json(record_path,record)
                np.savez_compressed(out/f"neighbors-b{batch}-{method}.npz",ids=ids,query_ids=test_ids)
                print(f"  FINAL QUALITY batch={batch} {method}: recall={qa['recall_at_10']:.4f}",flush=True)
                ix.close();del ix;gc.collect()
            rng=np.random.default_rng(42+batch)
            for round_id in range(rounds):
                for method in rng.permutation(METHODS):
                    path=out/f"power-b{batch}-r{round_id}-{method}.json"
                    if path.exists():continue
                    kind=method if method in {"fp32","int8","int4"} else "progressive"
                    ix=load(paths[kind],backend="cuda")
                    settings=frozen["configurations"][str(batch)][method]["settings"] if method in {"uncertainty","energy"} else {"mode":"full" if method=="full" else "base"}
                    print(f"  ENERGY batch={batch} round={round_id+1}/{rounds} method={method}",flush=True)
                    record=measure(ix,testq,batch,settings,seconds)
                    record.update(method=str(method),batch_size=batch,round=round_id,settings=settings,frozen_sha256=frozen_hash,
                                  workload_query_ids=test_ids[:128].tolist())
                    write_json(path,record)
                    print(f"    {record['joules_per_query']:.6f} J/query; {record['queries_per_second']:.1f} query/s",flush=True)
                    ix.close();del ix;gc.collect()
        write_json(out/"complete.json",{"complete":True,"frozen_sha256":frozen_hash,"source_sha256":environment["source_sha256"]})
    print("STUDY COMPLETE",flush=True)
