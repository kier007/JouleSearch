"""Development selection, then a separate frozen confirmation on unused queries."""
import argparse,gc,json,time,hashlib
from pathlib import Path
import numpy as np
import h5py
from joulesearch import load
from joulesearch.data import sha256
from joulesearch.energy import hardware
from joulesearch.experiment import source_hash,write_json,quality,measure

NAMES=['glove-100-angular','sift-128-euclidean']
GRID=[32,64,128,256,512,1024]
ROOT=Path(__file__).resolve().parents[1]

def fingerprint():
    return {'computation':source_hash(),'runner':sha256(__file__)}

def inputs(a,name,split):
    manifest=json.loads((a.data/f'{name}.manifest.json').read_text())
    ids=manifest['splits']['development'] if split=='development' else manifest['splits']['calibration'][128:]
    assert len(ids)==(1000 if split=='development' else 872)
    with h5py.File(a.data/f'{name}.hdf5') as f:
        q=f['test'][:][ids].astype(np.float32);truth=f['neighbors'][:,:10][ids].astype(np.int32)
    return q,truth,ids,manifest

def get_index(a,name,method):
    kind=method if method in ['fp32','int8','int4'] else 'progressive'
    return load(a.indexes/f'{name}-{kind}.npz',backend='cuda')

def develop(a):
    current=fingerprint();state=a.results/'development_environment.json'
    if state.exists():
        assert json.loads(state.read_text())['fingerprint']==current,'Source changed: use a fresh result directory'
    else:write_json(state,{'fingerprint':current,'hardware':hardware(),'started_unix':time.time(),'seconds':a.seconds})
    chosen={}
    for name in NAMES:
        q,truth,ids,manifest=inputs(a,name,'development')
        assert sha256(a.data/f'{name}.hdf5')==manifest['sha256']
        out=a.results/name;out.mkdir(parents=True,exist_ok=True)
        write_json(out/'dataset_manifest.json',manifest)
        ix=get_index(a,name,'shortlist');chosen[name]={}
        for b in [1,32]:
            records=[]
            order=np.random.default_rng(571+b).permutation(GRID)
            for length in order:
                setting={'mode':'shortlist','shortlist':int(length),'scorer':'tiled'}
                path=out/f'development-b{b}-L{length}.json'
                if path.exists():r=json.loads(path.read_text())
                else:
                    qa,neighbors=quality(ix,q,truth,b,setting)
                    power=measure(ix,q,b,setting,a.seconds)
                    r={'settings':setting,'quality':qa,'power':power,'query_ids':ids,'energy_query_ids':ids[:128],'fingerprint':current}
                    write_json(path,r)
                    np.savez_compressed(out/f'development-b{b}-L{length}-neighbors.npz',ids=neighbors,query_ids=ids)
                assert r['fingerprint']==current
                records.append(r)
                print(f"DEVELOP {name} b{b} L{length}: recall={r['quality']['recall_at_10']:.5f}, J/q={r['power']['joules_per_query']:.5f}",flush=True)
            target=.96 if any(r['quality']['recall_at_10']>=.96 for r in records) else .95
            feasible=[r for r in records if r['quality']['recall_at_10']>=target]
            winner=min(feasible,key=lambda r:r['power']['joules_per_query']) if feasible else min(records,key=lambda r:(-r['quality']['recall_at_10'],r['power']['joules_per_query']))
            chosen[name][str(b)]={'settings':winner['settings'],'development_recall':winner['quality']['recall_at_10'],'selection_quality_floor':target,'feasible':bool(feasible),'rule':'minimum measured development J/query among quality-qualified candidates; 0.96 margin when attainable, otherwise 0.95'}
        ix.close();del ix;gc.collect()
    old={name:json.loads((a.original_results/name/'frozen.json').read_text()) for name in NAMES}
    frozen={'fingerprint':current,'frozen_unix':time.time(),'configurations':chosen,'original_configurations':old,'confirmation_ids':{n:inputs(a,n,'confirmation')[2] for n in NAMES},'dataset_sha256':{n:json.loads((a.data/f'{n}.manifest.json').read_text())['sha256'] for n in NAMES},'rounds':a.rounds,'window_seconds':a.seconds,'energy_query_count':128,'quality_query_count':872,'selection_uses_confirmation':False}
    path=a.results/'frozen.json'
    if path.exists():
        existing=json.loads(path.read_text());assert existing['fingerprint']==current and existing['configurations']==chosen
    else:write_json(path,frozen)
    print('DEVELOPMENT COMPLETE; ALL SETTINGS FROZEN',flush=True)

def methods(frozen,name,b):
    old=frozen['original_configurations'][name]['configurations'][str(b)]['energy']['settings']
    return {
        'fp32':{'mode':'full','scorer':'tiled'},
        'int8':{'mode':'full','scorer':'tiled'},
        'int4':{'mode':'full','scorer':'tiled'},
        'full':{'mode':'full','scorer':'tiled'},
        'energy-original':{**old,'scorer':'legacy'},
        'energy-tiled':{**old,'scorer':'tiled'},
        'shortlist':frozen['configurations'][name][str(b)]['settings']}

def confirm(a):
    path=a.results/'frozen.json';frozen=json.loads(path.read_text());freezehash=sha256(path)
    assert frozen['fingerprint']==fingerprint(),'Computation or runner changed after freeze'
    assert a.rounds==frozen['rounds'] and a.seconds==frozen['window_seconds']
    total=0
    for name in NAMES:
        q,truth,ids,manifest=inputs(a,name,'confirmation')
        assert ids==frozen['confirmation_ids'][name]
        assert sha256(a.data/f'{name}.hdf5')==frozen['dataset_sha256'][name]
        out=a.results/name
        # Evaluate every quality baseline before deciding whether INT4 needs energy windows.
        for b in [1,32]:
            settings=methods(frozen,name,b)
            for method,setting in settings.items():
                target=out/f'quality-b{b}-{method}.json'
                if target.exists():continue
                ix=get_index(a,name,method)
                qa,neighbors=quality(ix,q,truth,b,setting)
                np.savez_compressed(out/f'neighbors-b{b}-{method}.npz',ids=neighbors,query_ids=ids)
                write_json(target,{**qa,'settings':setting,'query_ids':ids,'frozen_sha256':freezehash,'fingerprint':fingerprint(),'gpu_index_bytes':ix.gpu_index_bytes,'resident_bytes':ix.resident_bytes})
                print(f"QUALITY {name} b{b} {method}: {qa['recall_at_10']:.5f}",flush=True)
                ix.close();del ix;gc.collect()
            power_methods=list(settings)
            if json.loads((out/f'quality-b{b}-int4.json').read_text())['recall_at_10']<.95:power_methods.remove('int4')
            rounds=[]
            for round_id in range(a.rounds):
                order=np.random.default_rng(20261106+round_id*83+b).permutation(power_methods).tolist()
                rounds.append(order)
                for method in order:
                    target=out/f'power-b{b}-r{round_id}-{method}.json'
                    if target.exists():continue
                    assert frozen['fingerprint']==fingerprint()
                    ix=get_index(a,name,method)
                    result=measure(ix,q,b,settings[method],a.seconds)
                    write_json(target,{**result,'method':method,'batch':b,'round':round_id,'settings':settings[method],'query_ids':ids[:128],'frozen_sha256':freezehash,'fingerprint':fingerprint()})
                    total+=1
                    print(f"POWER {name} b{b} round {round_id+1}/{a.rounds} {method}: {result['joules_per_query']:.5f} J/q",flush=True)
                    ix.close();del ix;gc.collect()
            write_json(out/f'round-order-b{b}.json',rounds)
    write_json(a.results/'completion.json',{'finished_unix':time.time(),'fingerprint':fingerprint(),'frozen_sha256':freezehash,'new_power_windows':total})
    print('CONFIRMATION COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['develop','confirm'])
    for name in ['data','indexes','original-results','results']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=30);p.add_argument('--rounds',type=int,default=5)
    a=p.parse_args();assert a.seconds>=30 and a.rounds>=5
    a.results.mkdir(parents=True,exist_ok=True)
    develop(a) if a.phase=='develop' else confirm(a)
