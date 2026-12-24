import importlib.util
import json
from pathlib import Path
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/stabilize_selection.py'
spec=importlib.util.spec_from_file_location('stabilize_selection',SCRIPT)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

@pytest.mark.parametrize('filename',['quality-b1-shortlist.json','power-b1-r0-shortlist.json'])
def test_selection_amendment_refuses_started_confirmation(tmp_path,filename):
    (tmp_path/'dataset').mkdir();(tmp_path/'dataset'/filename).write_text('{}')
    with pytest.raises(AssertionError):module.stabilize(tmp_path)
    assert not (tmp_path/'frozen.json').exists()

def test_selection_quality_guard_and_energy_band(tmp_path):
    out=tmp_path/'dataset';out.mkdir()
    frozen={'configurations':{'dataset':{'1':{'selection_quality_floor':.95}}}}
    (tmp_path/'frozen.json').write_text(json.dumps(frozen))
    for length,recall,energy in [(32,.94,.1),(64,.951,1.0),(128,.98,1.03),(256,.99,1.2)]:
        r={'settings':{'mode':'shortlist','shortlist':length},'quality':{'recall_at_10':recall},'power':{'joules_per_query':energy}}
        (out/f'development-b1-L{length}.json').write_text(json.dumps(r))
    module.stabilize(tmp_path)
    selected=json.loads((tmp_path/'frozen.json').read_text())
    assert selected['configurations']['dataset']['1']['settings']['shortlist']==128
    assert (tmp_path/'development_selection_initial.json').exists()
    with pytest.raises(ValueError):module.stabilize(tmp_path)
