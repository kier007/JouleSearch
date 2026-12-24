"""CUDA-event diagnostics on development queries, never on the fresh holdout."""
import argparse
import gc
import json
from pathlib import Path
import h5py
import numpy as np
from joulesearch import load
from joulesearch.experiment import source_hash, write_json

p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True)
p.add_argument('--indexes',type=Path,required=True)
p.add_argument('--original-results',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--repeats',type=int,default=8)
a=p.parse_args()
records=[]
for name in ['glove-100-angular','sift-128-euclidean']:
    manifest=json.loads((a.data/f'{name}.manifest.json').read_text())
    with h5py.File(a.data/f'{name}.hdf5') as f:
        q=f['test'][:][manifest['splits']['development'][:128]]
    frozen=json.loads((a.original_results/name/'frozen.json').read_text())
    for method in ['fp32','int8','full','energy']:
        kind=method if method in ['fp32','int8'] else 'progressive'
        ix=load(a.indexes/f'{name}-{kind}.npz',backend='cuda')
        for b in [1,32]:
            settings=frozen['configurations'][str(b)]['energy']['settings'] if method=='energy' else {'mode':'full'}
            for _ in range(3): ix.search(q[:b],**settings)
            samples=[]
            for repeat in range(a.repeats):
                start=(repeat*b) % (len(q)-b+1)
                r=ix.search(q[start:start+b],profile=True,**settings)
                samples.append({'stages_ms':r.stats['stages_ms'],'wall_ms':r.stats['elapsed_seconds']*1000})
            stages={key:float(np.median([r['stages_ms'][key] for r in samples])) for key in samples[0]['stages_ms']}
            record={'dataset':name,'batch':b,'method':method,'settings':settings,'stages_median_ms':stages,'wall_median_ms':float(np.median([s['wall_ms'] for s in samples])),'samples':samples}
            records.append(record)
            print(name,b,method,json.dumps(stages),flush=True)
        ix.close();del ix;gc.collect()
write_json(a.output,{'source_sha256':source_hash(),'scope':'Diagnostic CUDA-event timings include launch gaps; instrumented runs are not energy benchmarks. Development queries only.','records':records})
