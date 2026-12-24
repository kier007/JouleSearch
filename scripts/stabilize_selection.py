"""Pre-confirmation selection amendment: prefer recall within a 5% energy band.

This operates only on development measurements and refuses to run once any
confirmation quality or power artifact exists. Five percent is a declared
engineering tolerance, not a statistical confidence interval.
"""
import argparse,json,time
from pathlib import Path
from joulesearch.data import sha256
from joulesearch.experiment import write_json

def stabilize(results):
    assert not list(results.glob('*/quality-*.json'))
    assert not list(results.glob('*/power-*.json'))
    frozen=json.loads((results/'frozen.json').read_text())
    original=results/'development_selection_initial.json'
    if original.exists():raise ValueError('Selection already amended; use its frozen settings')
    write_json(original,frozen)
    for name,configs in frozen['configurations'].items():
        for batch,config in configs.items():
            records=[json.loads(p.read_text()) for p in (results/name).glob(f'development-b{batch}-L*.json')]
            floor=config['selection_quality_floor']
            feasible=[r for r in records if r['quality']['recall_at_10']>=floor]
            if not feasible:continue
            minimum=min(r['power']['joules_per_query'] for r in feasible)
            near=[r for r in feasible if r['power']['joules_per_query']<=1.05*minimum]
            winner=min(near,key=lambda r:(-r['quality']['recall_at_10'],r['settings']['shortlist']))
            config.update(settings=winner['settings'],development_recall=winner['quality']['recall_at_10'],rule='highest recall within 5% of lowest development energy among quality-qualified settings; smallest shortlist breaks equal-recall ties',development_energy=winner['power']['joules_per_query'],minimum_qualified_development_energy=minimum)
    frozen['frozen_unix']=time.time()
    frozen['selection_amendment']={'script_sha256':sha256(__file__),'relative_energy_tolerance':.05,'basis':'Development energy differences among passing shortlist sizes are small; SIFT quality is near the 0.95 threshold. Prefer recall stability before fresh confirmation.','uses_confirmation':False,'tolerance_is_confidence_interval':False}
    write_json(results/'frozen.json',frozen)
    print(json.dumps(frozen['configurations'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    stabilize(p.parse_args().results)
