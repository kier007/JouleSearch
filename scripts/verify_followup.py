"""Independently check held-out neighbors, raw power integrals and frozen inputs."""
import argparse,json,hashlib
from pathlib import Path
import h5py
import numpy as np
from joulesearch.data import sha256
from joulesearch.experiment import source_hash,write_json

def verify(data,results):
    frozen=json.loads((results/'frozen.json').read_text())
    freezehash=sha256(results/'frozen.json')
    root=Path(__file__).resolve().parents[1]
    assert frozen['fingerprint']['computation']==source_hash()
    assert frozen['fingerprint']['runner']==sha256(root/'scripts/run_followup.py')
    if 'selection_amendment' in frozen:
        assert frozen['selection_amendment']['script_sha256']==sha256(root/'scripts/stabilize_selection.py')
        assert frozen['selection_amendment']['uses_confirmation'] is False
    quality_count=power_count=0;errors=[]
    for name in frozen['configurations']:
        manifest=json.loads((data/f'{name}.manifest.json').read_text())
        assert sha256(data/f'{name}.hdf5')==frozen['dataset_sha256'][name]
        confirmation=manifest['splits']['calibration'][128:]
        used=set(manifest['splits']['calibration'][:128]+manifest['splits']['development']+manifest['splits']['test'])
        assert len(confirmation)==len(set(confirmation))==872
        assert not used.intersection(confirmation)
        assert confirmation==frozen['confirmation_ids'][name]
        with h5py.File(data/f'{name}.hdf5') as f:truth=f['neighbors'][:,:10];n=f['train'].shape[0]
        out=results/name
        for path in out.glob('quality-*.json'):
            record=json.loads(path.read_text());assert record['fingerprint']==frozen['fingerprint']
            assert record['frozen_sha256']==freezehash and record['query_ids']==confirmation
            neighbor=path.with_name(path.name.replace('quality-','neighbors-')).with_suffix('.npz')
            with np.load(neighbor,allow_pickle=False) as z:ids=z['ids'];queries=z['query_ids']
            assert ids.shape==(872,10) and np.array_equal(queries,confirmation)
            assert ((ids>=0)&(ids<n)).all()
            assert all(len(set(row))==10 for row in ids)
            per_query=[np.isin(row,truth[q]).sum()/10 for row,q in zip(ids,queries)]
            assert abs(np.mean(per_query)-record['recall_at_10'])<1e-12
            quality_count+=1
        for batch in [1,32]:
            order=json.loads((out/f'round-order-b{batch}.json').read_text())
            assert len(order)==5
            for round_id,methods in enumerate(order):
                assert len(methods)==len(set(methods))
                for method in methods:
                    path=out/f'power-b{batch}-r{round_id}-{method}.json'
                    r=json.loads(path.read_text())
                    assert r['fingerprint']==frozen['fingerprint'] and r['frozen_sha256']==freezehash
                    assert r['query_ids']==confirmation[:128] and r['seconds']>=30
                    assert r['round']==round_id and r['batch']==batch and r['method']==method
                    assert r['queries']==sum(c[1] for c in r['calls']) and r['queries']%128==0
                    expected=[(start,batch) for start in range(0,128,batch)]
                    assert [(c[0],c[1]) for c in r['calls']]==expected*(r['queries']//128)
                    samples=r['samples'];t=np.asarray([s['seconds'] for s in samples]);w=np.asarray([s['watts'] for s in samples])
                    assert len(t)>2 and np.all(np.diff(t)>0)
                    assert t[0]>=0 and t[-1]<=r['seconds'] and np.all(w>=0)
                    energy=float(np.trapezoid(np.r_[w[0],w,w[-1]],np.r_[0,t,r['seconds']]))
                    assert np.isclose(energy,r['joules'],rtol=1e-9)
                    assert np.isclose(energy/r['queries'],r['joules_per_query'],rtol=1e-9)
                    assert np.isclose(np.percentile([c[2] for c in r['calls']],95)*1000,r['p95_latency_ms'])
                    errors.extend(r['telemetry_errors']);power_count+=1
    result={'passed':True,'quality_files':quality_count,'energy_windows':power_count,'telemetry_errors':errors,'new_confirmation_queries_per_dataset':872,'freshness':'Disjoint from all original development/test queries and the 128 used original calibration queries.','frozen_sha256':freezehash,'fingerprint':frozen['fingerprint']}
    write_json(results/'validation.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--results',type=Path,required=True)
    a=p.parse_args();verify(a.data,a.results)
