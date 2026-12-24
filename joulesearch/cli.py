import argparse
import json
from pathlib import Path
import numpy as np
from . import Config, build, load


def main():
    p=argparse.ArgumentParser(prog="joulesearch",description="Reproducible progressive vector quantization research")
    subs=p.add_subparsers(dest="command",required=True)
    d=subs.add_parser("prepare",help="download a benchmark and write fixed split manifests")
    d.add_argument("dataset",choices=["glove-100-angular","sift-128-euclidean"]);d.add_argument("--data",default="data")
    d=subs.add_parser("index",help="build an index from a float32 .npy matrix")
    d.add_argument("vectors");d.add_argument("output");d.add_argument("--metric",choices=["cosine","l2"],default="cosine")
    d.add_argument("--kind",choices=["progressive","fp32","int8","int4"],default="progressive")
    d.add_argument("--backend",choices=["cpu","cuda"],default="cpu")
    d=subs.add_parser("search",help="search a saved index using a .npy query matrix")
    d.add_argument("index");d.add_argument("queries");d.add_argument("--output",default="neighbors.npz")
    d.add_argument("--backend",choices=["cpu","cuda"],default="cpu")
    d.add_argument("--mode",choices=["base","full","uncertainty","energy","shortlist"],default="full")
    d.add_argument("--budget",type=float,default=.25);d.add_argument("--k",type=int,default=10)
    d.add_argument("--shortlist",type=int,default=256);d.add_argument("--scorer",choices=["auto","legacy","tiled"],default="auto")
    d.add_argument("--profile",action="store_true")
    d.add_argument("--settings",help="JSON object containing frozen search settings")
    d=subs.add_parser("calibrate",help="calibrate a progressive index on official development splits")
    d.add_argument("dataset");d.add_argument("index");d.add_argument("--data",default="data")
    d.add_argument("--output",default="calibration");d.add_argument("--batch",type=int,choices=[1,32],default=1)
    d=subs.add_parser("benchmark",help="measure a saved index on a fixed .npy query workload")
    d.add_argument("index");d.add_argument("queries");d.add_argument("--output",default="measurement.json")
    d.add_argument("--batch",type=int,choices=[1,32],default=1)
    d.add_argument("--mode",choices=["base","full","uncertainty","energy","shortlist"],default="full")
    d.add_argument("--settings");d.add_argument("--seconds",type=float,default=30)
    d.add_argument("--shortlist",type=int,default=256);d.add_argument("--scorer",choices=["auto","legacy","tiled"],default="auto")
    d=subs.add_parser("study",help="run the complete frozen two-dataset experiment")
    d.add_argument("--data",default="data");d.add_argument("--indexes",default="indexes");d.add_argument("--results",default="results")
    d.add_argument("--dataset",action="append",choices=["glove-100-angular","sift-128-euclidean"])
    d=subs.add_parser("report",help="generate the technical report and local results viewer")
    d.add_argument("--results",default="results");d.add_argument("--tariff",type=float,help="optional currency units per kWh")
    d.add_argument("--currency",default="currency units")
    a=p.parse_args()
    if a.command=="prepare":
        from .data import prepare
        prepare(a.dataset,a.data)
    elif a.command=="index":
        ix=build(np.load(a.vectors,allow_pickle=False),a.metric,Config(kind=a.kind,backend=a.backend));ix.save(a.output)
        print(json.dumps({"resident_bytes":ix.resident_bytes,"build_seconds":ix.build_seconds}))
    elif a.command=="search":
        ix=load(a.index,a.backend)
        settings=json.loads(Path(a.settings).read_text()) if a.settings else {"mode":a.mode,"budget":a.budget,"shortlist":a.shortlist,"scorer":a.scorer,"profile":a.profile}
        r=ix.search(np.load(a.queries,allow_pickle=False),k=a.k,**settings)
        np.savez(a.output,ids=r.ids,distances=r.distances,stats=np.array(json.dumps(r.stats)))
        print(json.dumps(r.stats,indent=2))
    elif a.command=="calibrate":
        from .data import read_dataset
        from .experiment import calibrate_cost,choose_settings,write_json
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
        _,q,_,_=read_dataset(a.dataset,a.data,"calibration")
        ix=load(a.index,"cuda");cost=calibrate_cost(ix,q,a.batch,out,30)
        _,q,truth,_=read_dataset(a.dataset,a.data,"development")
        selected=choose_settings(ix,q,truth,a.batch,cost,out,30)
        write_json(out/"selection.json",{"cost_model":cost,**selected})
    elif a.command=="benchmark":
        from .experiment import measure,write_json
        if not np.isfinite(a.seconds) or a.seconds<30:p.error("benchmark windows must be finite and at least 30 seconds")
        q=np.load(a.queries,allow_pickle=False)
        if len(q)<128:p.error("provide at least 128 workload queries")
        settings=json.loads(Path(a.settings).read_text()) if a.settings else {"mode":a.mode,"shortlist":a.shortlist,"scorer":a.scorer}
        write_json(a.output,measure(load(a.index,"cuda"),q,a.batch,settings,a.seconds))
    elif a.command=="study":
        from .experiment import study
        study(a.data,a.indexes,a.results,datasets=a.dataset)
    elif a.command=="report":
        from .report import generate
        generate(a.results,a.tariff,a.currency)


if __name__=="__main__":main()
