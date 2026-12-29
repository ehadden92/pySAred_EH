"""Illumination controls and summary compatibility."""
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from test_pysared_v160 import m, app, window, make_legacy, bind, dispose_window
from test_aggregation import aggregate, repeat, build
from test_individual_curvature import scan, individual


SHAPES = ('Segment / Rectangle / Square', 'Disk / Ellipse', 'Square rotated by 45° / Diamond')


def select_finite(w, beam=2., sample=20., normalization='conditional'):
    w.lineEdit_beamTransverseWidth.setText(str(beam))
    w.lineEdit_sampleDy.setText(str(sample))
    w.comboBox_footprintNormalization.setCurrentIndex(w.comboBox_footprintNormalization.findData(normalization))
    w.comboBox_footprintCoverage.setCurrentIndex(w.comboBox_footprintCoverage.findData(m._FOOTPRINT_FINITE))


@pytest.mark.parametrize('field,value', [
    ('beam_transverse_width_mm', None), ('beam_transverse_width_mm', 0),
    ('beam_transverse_width_mm', -1), ('beam_transverse_width_mm', np.nan),
    ('beam_transverse_width_mm', True), ('sample_transverse_size_mm', None),
    ('sample_transverse_size_mm', np.inf), ('sample_transverse_size_mm', False),
    ('footprint_normalization', 'automatic'), ('footprint_coverage', 'unknown')])
def test_invalid_transverse_settings_are_refused(field, value):
    settings = dict(footprint_coverage=m._FOOTPRINT_FINITE, beam_transverse_width_mm=2.,
                    sample_transverse_size_mm=20., footprint_normalization='conditional')
    settings[field] = value
    with pytest.raises(ValueError):
        m._footprint_parameters(settings)


def test_unknown_dimensions_never_become_an_implicit_beam_calibration(window, tmp_path):
    assert window._read_reduction_settings(True)['footprint_coverage'] == m._FOOTPRINT_LEGACY
    assert window.lineEdit_beamTransverseWidth.text() == ''
    assert window.lineEdit_sampleDy.text() == ''
    bind(window, make_legacy(tmp_path/'00001.h5'))
    assert window.lineEdit_beamTransverseWidth.text() == ''
    window.comboBox_footprintCoverage.setCurrentIndex(1)
    with pytest.raises(ValueError):
        window._read_reduction_settings(True)
    window.comboBox_footprintCoverage.setCurrentIndex(0)
    window.lineEdit_beamTransverseWidth.setText('not a number')
    assert window._read_reduction_settings(True)['beam_transverse_width_mm'] is None


def test_finite_controls_remain_reachable_in_the_scrollable_panel(window, aggregate, app):
    for w in (window, aggregate):
        select_finite(w, 2., 20.)
        w.resize(900, 600)
        w.show()
        w.tabWidget_reductions.setCurrentIndex(0)
        app.processEvents()
        area = next(area for area, content in w._reduction_scroll_pages if content is w.tab_reductions)
        for field in (w.comboBox_footprintCoverage, w.lineEdit_beamTransverseWidth, w.lineEdit_sampleDy, w.comboBox_footprintNormalization):
            area.ensureWidgetVisible(field)
            app.processEvents()
            assert not field.visibleRegion().isEmpty()


@pytest.mark.parametrize('shape', SHAPES)
def test_full_width_preserves_entire_reduction_exactly(window, tmp_path, shape):
    p = make_legacy(tmp_path/'00002.h5')
    bind(window, p)
    window.comboBox_sampleShape.setCurrentText(shape)
    window.checkBox_reductions_overilluminationCorr.setChecked(True)
    old_settings = window._read_reduction_settings(True)
    legacy = window._compute_scan_reduction(str(p), old_settings)[0]
    select_finite(window, 80, 80)
    settings = window._read_reduction_settings(True)
    finite = window._compute_scan_reduction(str(p), settings)[0]
    for key in ['y', 'covariance', 'q', 'sigma_q', 'resolution', 'mask', 'footprint']:
        assert np.array_equal(legacy[key], finite[key], equal_nan=True), key
    assert finite['metadata']['footprint_assumptions']['normalization'] == 'conditional'


def test_transverse_full_flux_factor_rescales_signal_and_covariance_without_automatic_db_choice(window, tmp_path):
    p = make_legacy(tmp_path/'00003.h5')
    bind(window, p)
    window.checkBox_reductions_overilluminationCorr.setChecked(True)
    select_finite(window, 40, 20)
    conditional = window._compute_scan_reduction(str(p), window._read_reduction_settings(True))[0]
    window.checkBox_reductions_normalizeByDB.setChecked(True)
    assert window.comboBox_footprintNormalization.currentData() == 'conditional'
    window.checkBox_reductions_normalizeByDB.setChecked(False)
    window.comboBox_footprintNormalization.setCurrentIndex(1)
    full = window._compute_scan_reduction(str(p), window._read_reduction_settings(True))[0]
    assert np.array_equal(full['footprint'], conditional['footprint']/2)
    assert np.allclose(full['y'], 2*conditional['y'])
    assert np.allclose(full['covariance'], 4*conditional['covariance'])
    assert np.array_equal(full['mask'], conditional['mask'])


def test_single_file_summary_replay_finite_settings_and_changed_geometry(window, tmp_path):
    p = make_legacy(tmp_path/'00004.h5')
    bind(window, p)
    window.comboBox_sampleShape.setCurrentText(SHAPES[1])
    window.checkBox_reductions_overilluminationCorr.setChecked(True)
    select_finite(window, 2., 20.)
    results = window._compute_scan_reduction(str(p), window._read_reduction_settings(True))
    dest = window._export_result(str(tmp_path/'finite.dat'), results[0])
    summary = tmp_path/'finite_summary.txt'
    window._write_quantitative_summary(str(summary), results, [dest])
    recipe = m._read_reduction_recipe(summary)
    assert recipe['engine'] == m._SUMMARY_FINITE_ENGINE
    assert recipe['channels'][0]['settings']['sample_transverse_size_mm'] == 20.
    assert recipe['channels'][0]['footprint_assumptions']['normalization'] == 'conditional'
    assert 'Full transverse beam size B_y at sample (mm): 2.0' in summary.read_text()
    assert 'Counting covariance excludes beam/sample calibration uncertainty.' in summary.read_text()
    window.comboBox_footprintCoverage.setCurrentIndex(0)
    actual = window.load_reduction_summary(str(p), str(summary))
    assert actual[0]['metadata']['reproduction']['verified']
    assert window.comboBox_footprintCoverage.currentData() == m._FOOTPRINT_FINITE
    assert window.lineEdit_beamTransverseWidth.text() == '2.0'
    assert np.array_equal(actual[0]['covariance'], results[0]['covariance'])
    window.lineEdit_beamTransverseWidth.setText('4')
    window.f_SFM_reflectivityPreview_load()
    assert window._sfm_valid
    assert not window._sfm_results[0]['metadata']['reproduction']['verified']
    # An old engine cannot silently ignore new physical settings.
    bad = copy.deepcopy(recipe)
    bad['engine'] = m._SUMMARY_ENGINE
    bad['recipe_sha256'] = m._recipe_checksum(bad)
    with pytest.raises(ValueError, match='Finite-beam'):
        m._validate_recipe(bad)


def test_batch_reduction_uses_finite_model_and_replayable_settings(window, tmp_path):
    p = make_legacy(tmp_path/'00005.h5')
    bind(window, p)
    window.checkBox_reductions_overilluminationCorr.setChecked(True)
    window.comboBox_sampleShape.setCurrentText(SHAPES[2])
    select_finite(window, 2., 20.)
    directory = tmp_path/'batch'
    window.lineEdit_saveAt.setText(str(directory))
    window.f_button_reduceAll()
    summaries = list(directory.glob('*_summary.txt'))
    assert len(summaries) == 1, window.statusbar.currentMessage()
    recipe = m._read_reduction_recipe(summaries[0])
    assert recipe['engine'] == m._SUMMARY_FINITE_ENGINE
    assert recipe['channels'][0]['settings']['footprint_coverage'] == m._FOOTPRINT_FINITE


def test_raw_pooling_retains_native_footprints_and_combined_replay(aggregate, tmp_path):
    a = repeat(tmp_path/'00101.h5')
    b = repeat(tmp_path/'00102.h5', offset=.02, scale=2)
    aggregate.checkBox_reductions_subtractBkg.setChecked(False)
    aggregate.checkBox_reductions_divideByMonitorOrTime.setChecked(True)
    aggregate.comboBox_reductions_divideByMonitorOrTime.setCurrentText('monitor')
    aggregate.checkBox_reductions_overilluminationCorr.setChecked(True)
    aggregate.comboBox_sampleShape.setCurrentText(SHAPES[1])
    select_finite(aggregate, 2., 20.)
    d = build(aggregate, [a,b], width=.3)
    aggregate.checkBox_reductions_subtractBkg.setChecked(False)
    aggregate.f_SFM_reflectivityPreview_load()
    assert aggregate._sfm_valid, aggregate.statusbar.currentMessage()
    r = aggregate._sfm_results[0]
    c = d.channels['uu']
    stats = d.statistics('uu', aggregate._signal_detector_roi(), None)
    theta = c['theta']-r['metadata']['settings']['offset']
    settings = r['metadata']['settings']
    capture = np.array([m._capture_from_settings(th,s1,s2,settings) for th,s1,s2 in zip(theta,c['s1'],c['s2'])])
    sl,sr = aggregate._signal_detector_roi()[2:]
    for j,g in enumerate(c['groups']):
        expected = stats['projection'][g,sl:sr].sum()/np.sum(stats['m1'][g]*settings['scale']*capture[g])
        assert np.isclose(r['y'][j], expected)
    summary = tmp_path/'combined_summary.txt'
    output = aggregate._export_result(str(tmp_path/'combined.dat'), r)
    m._write_aggregate_summary(aggregate, str(summary), [r], [output])
    recipe = m._read_aggregate_recipe(summary)
    assert recipe['engine'] == m._AGGREGATE_FINITE_ENGINE
    aggregate.comboBox_footprintCoverage.setCurrentIndex(0)
    replay = aggregate.load_aggregate_summary(str(summary), paths=[str(a),str(b)])
    assert replay[0]['metadata']['reproduction']['verified']
    assert np.array_equal(replay[0]['covariance'], r['covariance'])


def test_individual_native_correction_finite_beam_replay(aggregate, tmp_path):
    a = scan(tmp_path/'00201.h5')
    b = scan(tmp_path/'00202.h5', start=.14, step=.02)
    for p in (a,b):
        with h5py.File(p,'r+') as f:
            for slit in ['s1hg','s2hg']:
                f['S00001/instrument/motors/'+slit+'/value'][...] = .2
    aggregate.checkBox_reductions_overilluminationCorr.setChecked(True)
    aggregate.comboBox_sampleShape.setCurrentText(SHAPES[2])
    select_finite(aggregate, 2., 20.)
    d,r = individual(aggregate,[a,b])
    output = aggregate._export_result(str(tmp_path/'individual.dat'),r)
    summary = tmp_path/'individual_summary.txt'
    m._write_aggregate_summary(aggregate,str(summary),[r],[output])
    assert m._read_aggregate_recipe(summary)['engine'] == m._AGGREGATE_FINITE_INDIVIDUAL_ENGINE
    actual = aggregate.load_aggregate_summary(str(summary),paths=[str(a),str(b)])[0]
    assert actual['metadata']['reproduction']['verified']
    assert np.array_equal(actual['y'],r['y'],equal_nan=True)
    assert np.array_equal(actual['covariance'],r['covariance'])


def test_v160_bundled_individual_recipe_resets_finite_mode_and_replays(aggregate):
    folder = Path(__file__).parent/'examples/individual_curvature'
    summary = folder/'native_curvature_example_EH160_aggregate_summary.txt'
    select_finite(aggregate,2.,20.)
    results = aggregate.load_aggregate_summary(str(summary),paths=[str(folder/'example_A.h5'),str(folder/'example_B.h5')])
    assert all(r['metadata']['reproduction']['verified'] for r in results)
    assert aggregate.comboBox_footprintCoverage.currentData() == m._FOOTPRINT_LEGACY
    assert aggregate._read_reduction_settings(True)['footprint_normalization'] == 'conditional'


def test_frozen_original_v160_single_recipe_replays_exactly(window):
    folder = Path(__file__).parent/'examples/v160_replay'
    select_finite(window, 2., 20.)
    result = window.load_reduction_summary(str(folder/'synthetic_A.h5'), str(folder/'single_v160_summary.txt'))[0]
    assert result['metadata']['reproduction']['verified']
    assert window.comboBox_footprintCoverage.currentData() == m._FOOTPRINT_LEGACY
    with np.load(folder/'single_v160.dat.cov.npz') as old:
        for key, actual in [('full_rate', result['y']), ('full_covariance', result['covariance']), ('q', result['q']), ('sigma_q', result['sigma_q'])]:
            assert np.array_equal(old[key], actual, equal_nan=True), key


def test_frozen_original_v160_pooled_recipe_replays(aggregate):
    folder = Path(__file__).parent/'examples/v160_replay'
    select_finite(aggregate, 2., 20.)
    result = aggregate.load_aggregate_summary(str(folder/'pooled_v160_summary.txt'), paths=[str(folder/'synthetic_A.h5'), str(folder/'synthetic_B.h5')])[0]
    assert result['metadata']['reproduction']['verified']
    assert aggregate.comboBox_footprintCoverage.currentData() == m._FOOTPRINT_LEGACY
    with np.load(folder/'pooled_v160.dat.cov.npz') as old:
        for key, actual in [('full_rate', result['y']), ('full_covariance', result['covariance']), ('q', result['q']), ('sigma_q', result['sigma_q'])]:
            if key in ('q', 'sigma_q'):
                # Different BLAS dot-product accumulation orders on x64
                # change the final bit of these pooled moments.
                assert np.isfinite(actual).all()
                np.testing.assert_array_max_ulp(old[key], actual, maxulp=1)
            else:
                assert np.array_equal(old[key], actual, equal_nan=True), key

