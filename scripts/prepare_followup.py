"""Prepare the same public datasets/indexes without running the original study."""
import argparse,gc,json,time
from pathlib import Path
import h5py
from joulesearch import build,Config
from joulesearch.data import prepare,DATASETS,sha256
from joulesearch.experiment import write_json
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True);p.add_argument('--indexes',type=Path,required=True)
p.add_argument('--manifest',type=Path,required=True);p.add_argument('--hash-only',action='store_true')
a=p.parse_args();a.indexes.mkdir(parents=True,exist_ok=True);entries=[]
for name,metric in DATASETS.items():
    if not a.hash_only:prepare(name,a.data)
    x=None
    for kind in ['fp32','int8','int4','progressive']:
        path=a.indexes/f'{name}-{kind}.npz'
        if not path.exists():
            if a.hash_only:raise FileNotFoundError(path)
            if x is None:
                with h5py.File(a.data/f'{name}.hdf5') as f:x=f['train'][:]
            ix=build(x,metric,Config(kind=kind));ix.save(path);del ix;gc.collect()
        entries.append({'file':path.name,'bytes':path.stat().st_size,'sha256':sha256(path)})
    del x;gc.collect()
write_json(a.manifest,{'recorded_unix':time.time(),'indexes':entries,'note':'Index-build performance is inherited from the original study; this follow-up measures search only.'})
print(f'Recorded {len(entries)} index hashes.')
