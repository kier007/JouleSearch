import numpy as np
import pytest
from joulesearch import build,load,Config

@pytest.mark.parametrize('metric',['cosine','l2'])
@pytest.mark.parametrize('dim',[3,100,129])
@pytest.mark.parametrize('batch',[1,9,32])
def test_shortlist_cpu_gpu(metric,dim,batch):
    pytest.importorskip('joulesearch._cuda')
    rng=np.random.default_rng(951)
    ix=build(rng.normal(size=(2053,dim)),metric)
    q=rng.normal(size=(batch,dim))
    cpu=ix.search(q,mode='shortlist',shortlist=128)
    ix.to_gpu()
    for scorer in ['legacy','tiled']:
        gpu=ix.search(q,mode='shortlist',shortlist=128,scorer=scorer)
        np.testing.assert_array_equal(cpu.ids,gpu.ids)
        np.testing.assert_allclose(cpu.distances,gpu.distances,atol=2e-4,rtol=2e-5)
        assert gpu.stats['refined_vectors']==batch*128
        assert gpu.stats['residual_payload_bytes']==batch*128*(ix.d//2+4)

@pytest.mark.parametrize('kind',['int4','int8','progressive'])
@pytest.mark.parametrize('metric',['cosine','l2'])
def test_tiled_full_baselines(kind,metric):
    pytest.importorskip('joulesearch._cuda')
    rng=np.random.default_rng(12)
    ix=build(rng.normal(size=(3001,101)),metric,Config(kind=kind,backend='cuda'))
    q=rng.normal(size=(35,101))
    a=ix.search(q,mode='full',scorer='legacy')
    b=ix.search(q,mode='full',scorer='tiled')
    np.testing.assert_array_equal(a.ids,b.ids)
    np.testing.assert_allclose(a.distances,b.distances,atol=1e-4,rtol=2e-5)

def test_shortlist_all_vectors_and_ties(tmp_path):
    pytest.importorskip('joulesearch._cuda')
    for n in [1,7,257,2051]:
        ix=build(np.zeros((n,3)),'l2',Config(backend='cuda'))
        q=np.zeros((9,3));k=min(10,n)
        for size in [k,n,n+9]:
            r=ix.search(q,k=k,mode='shortlist',shortlist=size)
            np.testing.assert_array_equal(r.ids,np.tile(np.arange(k),(9,1)))
            assert r.stats['refined_vectors']==9*min(n,size)
        ix.save(tmp_path/'index.npz')
        other=load(tmp_path/'index.npz',backend='cuda')
        np.testing.assert_array_equal(ix.search(q,k=k,mode='shortlist',shortlist=n).ids,
                                      other.search(q,k=k,mode='full').ids)

def test_shortlist_invalid_and_profiling():
    pytest.importorskip('joulesearch._cuda')
    rng=np.random.default_rng(42)
    ix=build(rng.normal(size=(101,13)),config=Config(backend='cuda'))
    q=rng.normal(size=(1,13))
    for size in [0,9,-1,10.5,True]:
        with pytest.raises(ValueError):ix.search(q,mode='shortlist',shortlist=size)
    with pytest.raises(ValueError):ix.search(q,scorer='invalid')
    for method in ['full','energy','shortlist']:
        a=ix.search(q,mode=method)
        b=ix.search(q,mode=method,profile=True)
        np.testing.assert_array_equal(a.ids,b.ids)
        assert all(v>=0 for v in b.stats['stages_ms'].values())
    static=build(rng.normal(size=(101,13)),config=Config(kind='int8'))
    with pytest.raises(ValueError):static.search(q,mode='shortlist')

def test_all_candidates_matches_full_on_real_vectors():
    pytest.importorskip('joulesearch._cuda')
    rng=np.random.default_rng(919)
    ix=build(rng.normal(size=(1027,17)),config=Config(backend='cuda'))
    q=rng.normal(size=(32,17))
    full=ix.search(q,mode='full',scorer='tiled')
    shortlist=ix.search(q,mode='shortlist',shortlist=ix.n)
    np.testing.assert_array_equal(shortlist.ids,full.ids)
    np.testing.assert_allclose(shortlist.distances,full.distances,atol=1e-5)
