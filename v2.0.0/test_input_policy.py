"""Portable inputs and bounded resource use, using synthetic data only."""
import os, io, zipfile
import numpy as np
import h5py
import pytest
from test_pysared_v160 import m

@pytest.mark.parametrize('name',['NUL','aux.h5','Com1.dat','lpt9.txt','CON .npz','conout$','a?b','scan*.h5'])
def test_device_names(name):
    with pytest.raises(ValueError): m._leaf(name)

@pytest.mark.parametrize('text',['{"x":1,"x":2}', '{"a":{"n":0,"n":1}}','[Infinity]','[NaN]','[1e999]'])
def test_strict_json(text):
    with pytest.raises(ValueError):m._parse_summary_object(text)

def test_bom_and_regular_summary(tmp_path):
    p=tmp_path/'ok.txt'
    p.write_text('{"value":0.5}',encoding='utf-8-sig')
    assert m._parse_summary_object(m._read_summary_text(p))=={'value':0.5}
    with pytest.raises(ValueError):m._read_summary_text(tmp_path)
    with p.open('wb') as f:f.truncate(32*1024**2+1)
    for reader in (m._read_aggregate_recipe,m._read_reduction_recipe):
        with pytest.raises(ValueError):reader(p)

def test_native_filters_disabled():
    assert os.environ.get('HDF5_PLUGIN_PRELOAD')=='::'

def test_legacy_arrays(tmp_path):
    p=tmp_path/'legacy.npz'
    np.savez_compressed(p,theta=np.array([0.1,0.2]),covariance=np.eye(2))
    m._check_archive(p)
    with zipfile.ZipFile(p) as z:data=z.read('theta.npy')
    with zipfile.ZipFile(p,'w') as z:z.writestr('theta.npy',data[:-1])
    with pytest.raises(ValueError):m._check_archive(p)

def test_combined_storage(tmp_path):
    p=tmp_path/'header.h5'
    with h5py.File(p,'w') as f:
        for i in range(3): f.create_dataset(str(i),(2**33,),dtype='f8',chunks=(64,))
    with pytest.raises(ValueError,match='128 GiB'):m._open_scan(p)
