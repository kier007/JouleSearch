"""Development-only performance diagnostic, no power or holdout claims."""
import argparse,json,gc
from pathlib import Path
import numpy as np
import h5py
from joulesearch import load
from joulesearch.data import recall_at_k
from joulesearch.experiment import write_json,source_hash
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True);p.add_argument('--indexes',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();records=[]
for name in ['glove-100-angular','sift-128-euclidean']:
    m=json.loads((a.data/f'{name}.manifest.json').read_text())
    ids=m['splits']['development'][:128]
    with h5py.File(a.data/f'{name}.hdf5') as f:q=f['test'][:][ids];truth=f['neighbors'][:,:10][ids]
    for kind in ['int8','progressive']:
        ix=load(a.indexes/f'{name}-{kind}.npz',backend='cuda')
        settings=[{'mode':'full','scorer':s} for s in ['legacy','tiled']]
        if kind=='progressive':settings += [{'mode':'shortlist','shortlist':l,'scorer':'tiled'} for l in [32,128,512,1024]]
        for b in [1,32]:
            for setting in settings:
                for _ in range(2):ix.search(q[:b],**setting)
                neighbors=[];latencies=[]
                for start in range(0,len(q),b):
                    r=ix.search(q[start:start+b],**setting)
                    neighbors.append(r.ids);latencies.append(r.stats['elapsed_seconds']*1000)
                prof=[ix.search(q[:b],profile=True,**setting).stats['stages_ms'] for _ in range(3)]
                record={'dataset':name,'batch':b,'kind':kind,'settings':setting,'recall':recall_at_k(np.concatenate(neighbors),truth),'median_ms':float(np.median(latencies)),'stages_ms':{key:float(np.median([x[key] for x in prof])) for key in prof[0]}}
                records.append(record);print(json.dumps(record),flush=True)
        ix.close();del ix;gc.collect()
write_json(a.output,{'source_sha256':source_hash(),'scope':'128 development queries only; latency diagnostic, not energy measurement','records':records})
