"""Defensive input and attribution regression checks using small synthetic fixtures."""
import zipfile
import h5py
import pytest
from test_pysared_v160 import m, app, window, make_legacy, bind
from test_aggregation import aggregate, build, repeat


@pytest.mark.parametrize('name', ['../a.h5', r'..\a.h5', 'C:scan.h5', '/a.h5', '.', 'a\nb'])
def test_local_names_only(tmp_path, name):
    with pytest.raises(ValueError):
        m._local_file(tmp_path, name)


def test_sibling_symlink(tmp_path):
    p = tmp_path / 'alias.h5'
    try:
        p.symlink_to(tmp_path / 'data.h5')
    except OSError:
        pytest.skip('Creating a symlink is unavailable')
    with pytest.raises(ValueError):
        m._local_file(tmp_path, p.name)


@pytest.mark.parametrize('storage', ['link', 'external', 'virtual', 'large'])
def test_self_contained_scans(tmp_path, storage):
    path = tmp_path / 'test.h5'
    with h5py.File(path, 'w', libver='latest') as f:
        if storage == 'link':
            f['data'] = h5py.ExternalLink('outside.h5', '/data')
        elif storage == 'external':
            f.create_dataset('data', (2,), dtype='i4', external=[('outside.bin',0,8)])
        elif storage == 'virtual':
            layout = h5py.VirtualLayout(shape=(2,), dtype='i4')
            layout[:] = h5py.VirtualSource('outside.h5', 'data', shape=(2,))
            f.create_virtual_dataset('data', layout)
        else:
            f.create_dataset('data', (2**34+1,), dtype='i4', chunks=(1024,))
    with pytest.raises(ValueError):
        with m._open_scan(path):
            pytest.fail('Unsupported storage accepted')


def test_legacy_archive_limits(tmp_path):
    p = tmp_path/'test.npz'
    with zipfile.ZipFile(p, 'w') as archive:
        for i in range(257):
            archive.writestr(str(i)+'.npy', b'')
    with pytest.raises(ValueError):
        m._check_archive(p)


def test_ambiguous_summary(tmp_path):
    p = tmp_path/'report.txt'
    p.write_text(m._RECIPE_BEGIN*2+'{}'+m._RECIPE_END)
    for reader in (m._read_aggregate_recipe, m._read_reduction_recipe):
        with pytest.raises(ValueError, match='Ambiguous'):
            reader(p)


def test_credits_and_paths(window, tmp_path):
    bind(window, make_legacy(tmp_path/'00011.h5'))
    window.lineEdit_saveAt.setText(str(tmp_path))
    window.f_button_reduceSFM()
    p, = tmp_path.glob('*_summary.txt')
    assert str(tmp_path) not in p.read_text(encoding='utf-8')
    recipe = m._read_reduction_recipe(p)
    assert recipe['attribution'] == m._CREDIT
    assert 'Elhoucine Hadden' in m._CREDIT and 'Alexey Klechikov' in m._CREDIT


def test_combined_summary_privacy(aggregate, tmp_path):
    build(aggregate, [repeat(tmp_path/'00011.h5'), repeat(tmp_path/'00012.h5')])
    aggregate.lineEdit_saveAt.setText(str(tmp_path))
    aggregate.f_button_reduceSFM()
    p, = tmp_path.glob('*_summary.txt')
    assert str(tmp_path) not in p.read_text(encoding='utf-8')
    recipe = m._read_aggregate_recipe(p)
    assert recipe['attribution'] == m._CREDIT
    assert all(s['path']==s['name'] for s in recipe['aggregation']['selected_sources'])
