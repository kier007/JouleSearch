"""Generate a self-contained, source-linked results viewer from raw measurements."""
from __future__ import annotations
import base64
import csv
import html
import json
from pathlib import Path
import numpy as np

LABELS={"fp32":"FP32 exact","int8":"INT8","int4":"INT4","full":"Full residual","uncertainty":"Uncertainty","energy":"Energy rule"}
ORDER=list(LABELS)


def aggregate(root):
    root=Path(root)
    environment=json.loads((root/"environment.json").read_text())
    rows=[];groups=[];builds=[]
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/"dataset_manifest.json").exists():continue
        manifest=json.loads((directory/"dataset_manifest.json").read_text())
        if not (directory/"complete.json").exists():raise ValueError(f"study incomplete: {directory.name}")
        frozen=json.loads((directory/"frozen.json").read_text())
        tie_audit=json.loads((directory/"exact_tie_audit.json").read_text()) if (directory/"exact_tie_audit.json").exists() else {}
        for path in sorted(directory.glob("build-*.json")):
            build=json.loads(path.read_text())
            builds.append({"dataset":directory.name,"kind":path.stem.removeprefix("build-"),
                           "build_seconds":build["build_seconds"],"gpu_index_bytes":build["gpu_index_bytes"],
                           "gpu_board_joules":build["measurement"]["joules"],
                           "measured_seconds":build["measurement"]["seconds"]})
        import hashlib
        frozen_hash=hashlib.sha256((directory/"frozen.json").read_bytes()).hexdigest()
        for batch in [1,32]:
            members=[]
            development=[]
            for path in sorted(directory.glob(f"dev-b{batch}-*.json")):
                record=json.loads(path.read_text())
                development.append({"mode":record["settings"]["mode"],"budget":record["settings"]["budget"],
                                    "recall_at_10":record["quality"]["recall_at_10"],
                                    "joules_per_query":record["measurement"]["joules_per_query"]})
            for method in ORDER:
                quality=json.loads((directory/f"quality-b{batch}-{method}.json").read_text())
                records=[json.loads(p.read_text()) for p in sorted(directory.glob(f"power-b{batch}-r*-{method}.json"))]
                if len(records)<5:raise ValueError("fewer than five rounds")
                if quality["query_count"]!=8000:raise ValueError("incomplete final quality evaluation")
                if quality["frozen_sha256"]!=frozen_hash or any(r["frozen_sha256"]!=frozen_hash for r in records):
                    raise ValueError("frozen configuration hash mismatch")
                if any(r["seconds"]<30 for r in records):raise ValueError("short measurement window")
                energy=np.asarray([r["joules_per_query"] for r in records])
                qps=np.asarray([r["queries_per_second"] for r in records])
                durations=np.asarray([c[2] for r in records for c in r["calls"]])
                row={"dataset":directory.name,"batch_size":batch,"method":method,"label":LABELS[method],
                     "recall_at_10":quality["recall_at_10"],"resident_index_bytes":quality["resident_index_bytes"],
                     "gpu_index_bytes":quality["gpu_index_bytes"],"tracked_peak_gpu_bytes":quality["tracked_peak_gpu_bytes"],
                     "energy_mean_joules_per_query":float(energy.mean()),"energy_sd":float(energy.std(ddof=1)),
                     "energy_rounds":energy.tolist(),"qps_mean":float(qps.mean()),
                     "median_latency_ms":float(np.median(durations)*1000),"p95_latency_ms":float(np.percentile(durations,95)*1000),
                     "refinement_fraction":float(np.mean([r["refinement_fraction"] for r in records])),
                     "residual_payload_bytes_per_query":float(np.mean([r["residual_payload_bytes_per_query"] for r in records])),
                     "device_peak_used_bytes":max(r["device_peak_used_bytes"] for r in records),
                     "max_sample_gap_seconds":max(r["max_sample_gap_seconds"] for r in records),
                     "telemetry_error_count":sum(len(r["telemetry_errors"]) for r in records),
                     "round_count":len(records),"measured_query_count":sum(r["queries"] for r in records),
                     "settings":quality["settings"]}
                members.append(row);rows.append(row)
            exact=next(r for r in members if r["method"]=="fp32")
            proposed=next(r for r in members if r["method"]=="energy")
            qualifying=[r for r in members if r["method"] in {"int4","int8","full"} and r["recall_at_10"]>=.95]
            reference=min(qualifying,key=lambda r:r["energy_mean_joules_per_query"]) if qualifying else None
            memory_ratio=exact["gpu_index_bytes"]/proposed["gpu_index_bytes"]
            comparison={"memory_ratio":memory_ratio,"memory_pass":memory_ratio>=2,
                        "recall_pass":proposed["recall_at_10"]>=.95,"static_reference":reference["method"] if reference else None}
            if reference:
                savings=1-proposed["energy_mean_joules_per_query"]/reference["energy_mean_joules_per_query"]
                ratios=1-np.asarray(proposed["energy_rounds"])/np.asarray(reference["energy_rounds"])
                uncertainty=2.776*float(ratios.std(ddof=1))/np.sqrt(len(ratios)) if len(ratios)==5 else 1.96*float(ratios.std(ddof=1))/np.sqrt(len(ratios))
                latency=proposed["p95_latency_ms"]/reference["p95_latency_ms"]
                comparison.update(energy_saving_fraction=float(savings),energy_pass=savings>=.1,
                                  paired_saving_mean=float(ratios.mean()),paired_saving_95_interval=[float(ratios.mean()-uncertainty),float(ratios.mean()+uncertainty)],
                                  p95_ratio=float(latency),latency_pass=latency<=1.1)
            else: comparison.update(energy_pass=False,latency_pass=False)
            comparison["all_targets_pass"]=all(comparison[k] for k in ["memory_pass","recall_pass","energy_pass","latency_pass"])
            groups.append({"dataset":directory.name,"batch_size":batch,"database_count":manifest["database_count"],
                           "gpu":environment.get("hardware",{}).get("gpu","GPU not recorded"),
                           "dimensions":manifest["dimensions"],"metric":manifest["metric"],"rows":members,
                           "comparison":comparison,"calibration":frozen["configurations"][str(batch)],
                           "development_grid":development,"exact_tie_audit":tie_audit.get(str(batch))})
    if len(groups)!=4:raise ValueError("both datasets and both batch sizes must be complete")
    worst=json.loads((root/"worst_case.json").read_text()) if (root/"worst_case.json").exists() else None
    return {"complete":True,"environment":environment,"groups":groups,"rows":rows,"builds":builds,"worst_case":worst,
            "all_targets_pass":all(g["comparison"]["all_targets_pass"] for g in groups),
            "interpretation":"Measured feasibility study; neither algorithmic novelty nor universal savings is established."}


def figure(group,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=group["rows"];x=np.arange(len(rows))
    labels=["FP32\nexact","INT8","INT4","Full\nresidual","Uncertainty","Energy\nrule"]
    colors=["#8593a8","#8593a8","#8593a8","#356b96","#6c83b5","#167d73"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(13,8.2),layout="constrained")
    series=[([r["gpu_index_bytes"]/1048576 for r in rows],"Resident GPU index","MiB"),
            ([r["recall_at_10"] for r in rows],"Held-out retrieval quality","Recall@10"),
            ([r["energy_mean_joules_per_query"] for r in rows],"GPU board energy","Joules / query"),
            ([r["p95_latency_ms"] for r in rows],"Query-batch latency","p95 milliseconds")]
    for ax,(y,title,ylabel) in zip(axes.flat,series):
        errors=[r["energy_sd"] for r in rows] if title=="GPU board energy" else None
        ax.bar(x,y,color=colors,yerr=errors,capsize=4 if errors else 0,width=.65)
        ax.set_xticks(x,labels);ax.set_title(title,loc="left",fontweight="bold");ax.set_ylabel(ylabel)
        ax.set_axisbelow(True);ax.grid(axis="y",alpha=.18)
        if ylabel=="Recall@10":ax.set_ylim(0,1.05);ax.axhline(.95,ls="--",lw=1,color="#c46532")
    fig.suptitle(f"{group['dataset']}  |  batch {group['batch_size']}  |  {group['gpu']}",fontsize=15,fontweight="bold")
    fig.supxlabel("Energy bars show the mean and sample SD of five >=30-second rounds. All methods run on the same GPU.",fontsize=9)
    fig.savefig(path,dpi=160);fig.savefig(path.with_suffix(".svg"));plt.close(fig)


def generate(result_dir,tariff=None,currency="currency units"):
    if tariff is not None and (not np.isfinite(tariff) or tariff<0):raise ValueError("tariff must be a nonnegative finite price per kWh")
    root=Path(result_dir);summary=aggregate(root)
    summary["electricity_tariff"]={"price_per_kwh":tariff,"currency":currency}
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    columns=[k for k in summary["rows"][0] if k not in {"settings","energy_rounds"}]
    with open(root/"summary.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore");writer.writeheader();writer.writerows(summary["rows"])
    assets=root/"figures";assets.mkdir(exist_ok=True)
    for g in summary["groups"]:
        path=assets/f"{g['dataset']}-b{g['batch_size']}.png";figure(g,path)
        g["figure_data"]="data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()
    data=json.dumps(summary).replace("<","\\u003c")
    page=HTML.replace("__DATA__",data)
    (root/"report.html").write_text(page,encoding="utf-8")
    print(root/"report.html")
    return summary


HTML=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>JouleSearch research results</title><style>
:root{color-scheme:light;--ink:#162534;--muted:#536475;--accent:#126d64}*{box-sizing:border-box}
body{margin:0;background:#f3f5f7;color:var(--ink);font:16px/1.6 system-ui,Segoe UI,sans-serif}
main{max-width:1200px;margin:auto;padding:44px 32px 80px}header{border-bottom:2px solid #d5dfe6;padding-bottom:24px;margin-bottom:28px}
.eyebrow{font-size:13px;color:var(--accent);font-weight:700;letter-spacing:.12em}h1{font-size:40px;line-height:1.15;letter-spacing:-.035em;margin:12px 0}
h2{font-size:24px;line-height:1.25;margin:32px 0 12px}h3{font-size:18px;margin:24px 0 8px}p{max-width:940px;margin:10px 0 16px}.muted,small{color:var(--muted)}
.controls{display:flex;gap:24px;align-items:end;margin:22px 0;flex-wrap:wrap}label{display:block;font-size:14px;font-weight:600}
select,input{display:block;padding:10px 12px;border:1px solid #aebdc8;border-radius:5px;background:white;font:inherit;color:inherit}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:24px;border-block:1px solid #ced8df;padding:20px 0;margin:24px 0}
.value{font-size:28px;line-height:1.25;font-weight:700}.label{font-size:13px;color:var(--muted)}.pass{color:#167444}.fail{color:#a04425}
figure{margin:26px 0;background:white}figure img{display:block;width:100%;height:auto}figcaption{padding:0 16px 14px;color:var(--muted);font-size:13px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:white;font-size:14px}th,td{text-align:right;padding:11px 10px;border-bottom:1px solid #dce3e8;white-space:nowrap}th{background:#e7edf1}th:first-child,td:first-child{text-align:left}tr.proposed{background:#e8f4f0}
a{color:#145d8c}code{background:#e5ebef;padding:2px 5px;border-radius:3px}details{border-top:1px solid #ccd7df;padding:14px 0}summary{font-weight:650;cursor:pointer}pre{overflow:auto;background:#e6ecef;padding:16px;font-size:12px}ul{padding-left:22px}button{border:0;background:var(--accent);color:white;padding:11px 16px;border-radius:4px;font:inherit;cursor:pointer}
@media(max-width:700px){main{padding:24px 16px}h1{font-size:31px}.metrics{grid-template-columns:repeat(2,1fr)}.value{font-size:23px}}
@media print{body{background:white}main{padding:0}.controls,button{display:none}details{break-inside:avoid}figure{break-inside:avoid}}
</style><main><header><div class="eyebrow">RESEARCH PROTOTYPE · MEASURED RESULTS</div><h1>JouleSearch</h1><p>Compressed GPU vector search with selective residual refinement.</p><p class="muted" id="hardware-title"></p></header>
<h2 id="verdict"></h2><p id="intro"></p>
<div class="controls"><label>Dataset<select id="dataset"><option value="glove-100-angular">GloVe · cosine similarity</option><option value="sift-128-euclidean">SIFT · squared Euclidean distance</option></select></label><label>Queries per batch<select id="batch"><option value="1">1</option><option value="32">32</option></select></label><button onclick="window.print()">Print this view</button></div>
<p id="context" class="muted"></p><div class="metrics" id="metrics"></div>
<p id="comparison"></p><figure><img id="chart" alt="Four charts comparing memory, recall, energy and p95 latency"><figcaption>Resident index memory includes packed codes, scales and norms. Energy error bars are sample standard deviations across five rounds. The dashed recall line marks the 0.95 target.</figcaption></figure>
<h2>Measured comparison</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Index MiB</th><th>Recall@10</th><th>J/query ± SD</th><th>Queries/s</th><th>Median ms</th><th>p95 ms</th><th>Refined</th></tr></thead><tbody id="rows"></tbody></table></div><p class="muted"><small>Latency is per completed query batch, including host preprocessing and transfers. GPU energy is per individual query. Mixed-precision scores are approximate; recall is measured against the supplied exact-neighbor reference.</small></p>
<p id="ties" class="muted"></p>
<h2>What was tested</h2><p>Every vector has a packed 4-bit base and a separate 4-bit residual correction. The proposed rule scans base scores, estimates ambiguity near the top-k boundary, ranks 256-vector tiles by uncertainty divided by estimated refinement cost, and reads corrections only for selected candidates. A separate ablation ranks tiles by uncertainty alone.</p><p>Both streams remain stored. The representation uses eight code bits per coordinate plus metadata. Compression reduces storage; selective reading is an attempt to reduce energy and computation.</p>
<details><summary>Build cost and memory accounting</summary><p>Build time covers CPU encoding; the GPU-energy window also includes creating and uploading the GPU index. Build energy is GPU-board energy only, so it omits the CPU work used for compression. A resident host copy of the numeric index arrays is retained in addition to the GPU copy.</p><div class="scroll"><table><thead><tr><th>Encoding</th><th>Build seconds</th><th>Measured GPU joules</th><th>GPU index MiB</th></tr></thead><tbody id="builds"></tbody></table></div><div class="scroll"><table><thead><tr><th>Method</th><th>Host arrays MiB</th><th>Owned GPU peak MiB</th><th>Device-wide sampled peak MiB</th></tr></thead><tbody id="memory"></tbody></table></div></details>
<h2>Interpretation and limits</h2><p id="interpretation"></p><ul><li>Rotation, scalar quantization and residual refinement are established techniques. This study does not establish algorithmic novelty or superiority over TurboQuant or RaBitQ.</li><li>All measured baselines scan the database on this same GPU. Production graph and inverted-file ANN indexes are outside this comparison.</li><li>NVML measures estimated GPU-board energy. These figures exclude CPU electricity, power-supply losses and the rest of the computer.</li><li>Tracked memory covers owned GPU buffers; CUDA context, cuBLAS workspace and Thrust temporary allocations are excluded. Device-wide NVML peaks are available in the raw records.</li><li>Residual-byte counters count requested code payload, not measured physical DRAM traffic.</li></ul>
<h2>Reproducible protocol</h2><p>A seed-42 query split reserves 1,000 queries for cost calibration, 1,000 for budget selection and 8,000 for final retrieval evaluation. Calibration and development power windows use the first 128 IDs from their respective splits; 872 reserved calibration queries are unused. Development recall uses all 1,000 queries. Frozen settings and source hashes precede the final test. Final energy runs repeat the same 128 held-out query IDs, complete whole cycles, and use five randomized rounds of at least 30 seconds per method and batch size. Final recall uses all 8,000 test queries. Power is sampled approximately every 100 ms.</p><p id="telemetry"></p>
<details><summary>When every candidate needs refinement</summary><p id="worst"></p><p>Equal coarse scores with positive error bounds make every candidate eligible. This exposes the extra risk scan, sorting and second top-k pass. These warmed latency samples are a diagnostic, not an energy experiment.</p><a href="worst_case.json">Inspect all worst-case latency samples</a></details>
<details><summary>Frozen configuration for this workload</summary><pre id="settings"></pre></details><details><summary>Hardware and source fingerprint</summary><pre id="environment"></pre></details>
<details><summary>Development budget tradeoffs</summary><p>These results selected the settings before final testing. They are not held-out evidence. Each budget uses one power window, so small energy differences can reflect measurement noise.</p><div class="scroll"><table><thead><tr><th>Rule</th><th>Tile budget</th><th>Development recall</th><th>Development J/query</th></tr></thead><tbody id="development"></tbody></table></div></details>
<details><summary>Variation and uncertainty-only ablation</summary><p id="variation"></p><p id="ablation"></p><p>The interval uses paired per-round percentage differences and a Student-t approximation across five rounds. It describes this run; five rounds do not establish broad generalization. Budget selection uses single development windows and can select a noisy minimum.</p></details>
<h2>Optional GPU electricity estimate</h2><p class="muted">Enter your own tariff to estimate the GPU portion of electricity for one million queries. This is not a whole-computer bill or cloud price.</p><div class="controls"><label>Price per kWh<input id="tariff" type="number" min="0" step="0.01" placeholder="Your tariff"></label><label>Currency label<input id="currency" type="text" value="currency units" maxlength="20"></label></div><p id="cost"></p>
<h2>Sources and evidence</h2><ul><li><a href="https://arxiv.org/abs/2504.19874">TurboQuant</a>: randomized vector quantization and residual correction.</li><li><a href="https://arxiv.org/abs/2409.09913">Extended RaBitQ</a> and <a href="https://vectordb-ntu.github.io/RaBitQ-Library/rabitq/estimator/">estimator documentation</a>: multi-bit codes and progressive refinement.</li><li><a href="https://arxiv.org/abs/2601.09985">FaTRQ</a>: residual refinement in a different memory and accelerator setting.</li><li><a href="https://github.com/erikbern/ann-benchmarks">ANN-Benchmarks</a>: datasets and reference neighbors.</li><li><a href="summary.csv">Download the comparison CSV</a> · <a href="summary.json">Inspect summary JSON</a> · <a href="../docs/RESEARCH.md">Read the algorithm and protocol</a></li></ul><p id="evidence"></p>
</main><script>const data=__DATA__;
const byId=id=>document.getElementById(id);const fmt=(x,n=3)=>Number(x).toLocaleString(undefined,{minimumFractionDigits:n,maximumFractionDigits:n});
const passedWorkloads=data.groups.filter(g=>g.comparison.all_targets_pass).length;
byId('verdict').textContent=data.all_targets_pass?'The measured targets were met in every workload.':passedWorkloads===0?'No tested workload met all four targets.':`${passedWorkloads} of ${data.groups.length} workloads met all four targets.`;
byId('intro').textContent='The report separates memory savings from energy and latency. A smaller index alone does not establish lower electricity use. Select a dataset and batch size to inspect the evidence.';
byId('environment').textContent=JSON.stringify(data.environment,null,2);
byId('hardware-title').textContent=(data.environment.hardware?.gpu||'GPU not recorded')+' · Complete GloVe and SIFT databases · 8,000 held-out quality queries per dataset';
byId('worst').textContent=data.worst_case?`${data.worst_case.database_count.toLocaleString()} identical vectors, ${data.worst_case.dimensions} dimensions, batch ${data.worst_case.batch_size}, ${data.worst_case.repetitions} measured calls per method. Median batch latency: ${data.worst_case.rows.map(r=>r.mode+' '+fmt(r.median_batch_ms,2)+' ms').join('; ')}. Every candidate was refined.`:'The separate stress diagnostic has not been attached to this report.';
if(data.electricity_tariff.price_per_kwh!==null)byId('tariff').value=data.electricity_tariff.price_per_kwh;byId('currency').value=data.electricity_tariff.currency;
function update(){const g=data.groups.find(g=>g.dataset===byId('dataset').value&&g.batch_size===Number(byId('batch').value));const r=g.rows.find(r=>r.method==='energy');const c=g.comparison;
byId('context').textContent=`${g.database_count.toLocaleString()} database vectors · ${g.dimensions} dimensions · batch ${g.batch_size} · 8,000 final quality queries`;
byId('ties').textContent=g.exact_tie_audit?.all_differences_are_boundary_ties?`The FP32 reference differs on ${g.exact_tie_audit.differing_neighbor_count} neighbor IDs. Recalculation in float64 confirmed that every difference is an equal-distance tie at the top-10 boundary; membership recall counts these equivalent alternatives as misses.`:'';
const cards=[['Index compression',fmt(c.memory_ratio,2)+'×',c.memory_pass],['Recall@10',fmt(r.recall_at_10,4),c.recall_pass],['GPU energy / query',fmt(r.energy_mean_joules_per_query)+' J',c.energy_pass],['Batch p95 latency',fmt(r.p95_latency_ms,2)+' ms',c.latency_pass]];
byId('metrics').replaceChildren(...cards.map(([label,value,pass])=>{let div=document.createElement('div');let v=document.createElement('div');v.className='value '+(pass?'pass':'fail');v.textContent=value;let l=document.createElement('div');l.className='label';l.textContent=label+' · '+(pass?'target met':'target missed');div.append(v,l);return div}));
const ref=g.rows.find(x=>x.method===c.static_reference);byId('comparison').textContent=ref?`Compared with ${ref.label}, the lowest-energy static quantized baseline reaching 0.95 recall, the energy rule used ${fmt(Math.abs(c.energy_saving_fraction)*100,1)}% ${c.energy_saving_fraction>=0?'less':'more'} GPU energy per query and ${fmt(c.p95_ratio,2)}× its p95 latency.`:'No static quantized baseline reached the recall requirement; the energy target cannot be established.';
byId('chart').src=g.figure_data;byId('rows').replaceChildren(...g.rows.map(row=>{let tr=document.createElement('tr');if(row.method==='energy')tr.className='proposed';[row.label,fmt(row.gpu_index_bytes/1048576,2),fmt(row.recall_at_10,4),fmt(row.energy_mean_joules_per_query)+' ± '+fmt(row.energy_sd),fmt(row.qps_mean,1),fmt(row.median_latency_ms,2),fmt(row.p95_latency_ms,2),fmt(row.refinement_fraction*100,2)+'%'].forEach(value=>{let td=document.createElement('td');td.textContent=value;tr.append(td)});return tr}));
byId('interpretation').textContent=(c.all_targets_pass?'This workload meets the numerical targets set before testing on the measured hardware. Generalization and novelty remain unestablished.':'This workload does not support the complete memory–quality–energy–latency claim. The result is retained as evidence of the tradeoff; it is not presented as an energy-saving breakthrough.')+` The energy rule refined ${fmt(r.refinement_fraction*100,3)}% of database vectors on the repeated energy workload, requesting ${fmt(r.residual_payload_bytes_per_query/1024,2)} KiB of residual payload per query. It still scans every base vector and adds uncertainty scoring, tile sorting and a second top-k pass. Lower requested residual traffic therefore does not by itself establish lower total energy.`;
byId('telemetry').textContent=`Largest observed sample gap: ${fmt(Math.max(...g.rows.map(r=>r.max_sample_gap_seconds)),3)} seconds. Telemetry errors: ${g.rows.reduce((s,r)=>s+r.telemetry_error_count,0)}. Energy variability is shown rather than hidden by a single best run.`;
byId('settings').textContent=JSON.stringify(g.calibration,null,2);
function fillRows(id,rows){byId(id).replaceChildren(...rows.map(values=>{let tr=document.createElement('tr');values.forEach(value=>{let td=document.createElement('td');td.textContent=value;tr.append(td)});return tr}));}
fillRows('builds',data.builds.filter(x=>x.dataset===g.dataset).map(x=>[x.kind,fmt(x.build_seconds,2),fmt(x.gpu_board_joules,2),fmt(x.gpu_index_bytes/1048576,2)]));
fillRows('memory',g.rows.map(x=>[x.label,fmt(x.resident_index_bytes/1048576,2),fmt(x.tracked_peak_gpu_bytes/1048576,2),fmt(x.device_peak_used_bytes/1048576,2)]));
fillRows('development',g.development_grid.map(x=>[x.mode,fmt(x.budget*100,1)+'%',fmt(x.recall_at_10,4),fmt(x.joules_per_query)]));
byId('variation').textContent=c.paired_saving_95_interval?`Paired mean energy reduction versus the selected static baseline: ${fmt(c.paired_saving_mean*100,1)}%; approximate 95% interval: ${fmt(c.paired_saving_95_interval[0]*100,1)}% to ${fmt(c.paired_saving_95_interval[1]*100,1)}%. Negative values mean greater energy use.`:'';
const ablation=g.rows.find(x=>x.method==='uncertainty');byId('ablation').textContent=`The uncertainty-only ablation reached ${fmt(ablation.recall_at_10,4)} recall at ${fmt(ablation.energy_mean_joules_per_query)} J/query. The energy rule reached ${fmt(r.recall_at_10,4)} recall at ${fmt(r.energy_mean_joules_per_query)} J/query. Each mode selected its own budget on development queries; differences cannot be attributed solely to tile ordering.`+(g.calibration.cost_model?.cost_slope===0?' The calibrated candidate-cost coefficient is zero for this workload, so the energy rule uses the same tile ordering as uncertainty-only refinement. It is not a distinct ordering improvement here.':'')+(g.calibration.energy?.settings.budget===1&&g.calibration.uncertainty?.settings.budget===1?' Both tuned policies select every eligible tile, so tile ordering has no effect at their frozen budgets.':'');
byId('evidence').replaceChildren();const evidenceLinks=[[g.dataset+'/frozen.json','Frozen settings'],[g.dataset+'/dataset_manifest.json','Dataset hash and query IDs'],['validation.json','Independent result audit'],['toolchain.json','Compiler and binary fingerprint'],['tests.xml','Test results']];evidenceLinks.forEach(([url,label],i)=>{if(i)byId('evidence').append(' · ');let link=document.createElement('a');link.href=url;link.textContent=label;byId('evidence').append(link)});
const tariff=byId('tariff').value;byId('cost').textContent=tariff!==''&&Number(tariff)>=0?`Energy rule: ${fmt(r.energy_mean_joules_per_query*1e6/3.6e6*Number(tariff),2)} ${byId('currency').value} per million queries (GPU only).`:'';
}['dataset','batch','tariff','currency'].forEach(id=>byId(id).addEventListener('input',update));update();</script></html>'''
