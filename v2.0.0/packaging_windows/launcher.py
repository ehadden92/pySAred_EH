"""Desktop entry point and offline smoke test for the Windows package."""
import os
import sys
import tempfile
from pathlib import Path

if __name__ == '__main__' and sys.argv[1:] == ['--self-test']:
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import numpy as np
import pySAred_EH as program


def check_bundle():
    if getattr(sys,'frozen',False):
        import ssl, importlib.util, hashlib, ctypes
        qt=Path(sys._MEIPASS)/'PySide6/Qt6Gui.dll'
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetModuleHandleW.restype=ctypes.c_void_p
        handle=kernel.GetModuleHandleW('Qt6Gui.dll')
        buf=ctypes.create_unicode_buffer(32768)
        if not handle or not kernel.GetModuleFileNameW(ctypes.c_void_p(handle),buf,len(buf)) or not Path(buf.value).samefile(qt):
            raise RuntimeError('Unexpected QtGui location')
        if hashlib.sha256(qt.read_bytes()).hexdigest()!=(Path(sys._MEIPASS)/'qtgui.sha256').read_text().strip():
            raise RuntimeError('Unexpected QtGui digest')
        if not ssl.OPENSSL_VERSION.startswith('OpenSSL 3.5.10 '):
            raise RuntimeError('Unexpected SSL runtime')
        if any(importlib.util.find_spec(m) is not None for m in ('PIL.ImageMath','PIL._imagingmath')):
            raise RuntimeError('Unexpected ImageMath module')
    # Keep a copy of the exact source at the frozen module's __file__ location.
    # pySAred records the SHA256 of that file when saving reductions.
    root = Path(program.__file__).resolve().parent
    example = root / 'examples' / 'two_slit_vertical'
    raw = example / 'synthetic_two_slit.h5'
    summary = example / 'synthetic_two_slit_summary.txt'
    # Keep the original synthetic example and its provenance unchanged.
    manifest = (root / 'MANIFEST_SHA256.txt').read_text(encoding='utf8')
    hashes = {name: digest for digest, name in (line.split('  ', 1) for line in manifest.splitlines())}
    if hashes['pySAred_EH.py'] != program._file_sha256(program.__file__):
        raise RuntimeError('Source hash differs from the build manifest')
    qt = program.QtWidgets
    def fail(*args, **kwargs):
        raise RuntimeError('Unexpected GUI warning during bundle check')
    for name in ('warning', 'critical', 'question', 'information'):
        setattr(qt.QMessageBox, name, fail)
    window = program.GUI()
    window.show()
    qt.QApplication.processEvents()
    try:
        if program.EH_VERSION != '2.0.0' or '2.0.0' not in window.windowTitle():
            raise RuntimeError('Unexpected version')
        def check_defaults():
            settings = window._read_reduction_settings(True)
            if (window.comboBox_footprintCoverage.currentText() != 'Two-slit vertical profile'
                or window.comboBox_footprintNormalization.currentText() != 'Within transverse sample span'
                or settings['footprint_coverage'] != program._FOOTPRINT_PATHS
                or settings['footprint_normalization'] != 'conditional'):
                raise RuntimeError('Unexpected GUI or reduction defaults')
        check_defaults()
        results = window.load_reduction_summary(str(raw), str(summary))
        if len(results) != 1 or not results[0]['metadata']['reproduction']['verified']:
            raise RuntimeError('Synthetic reduction was not verified')
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'check.dat')
            saved = window._export_result(output, results[0])
            report = Path(tmp) / 'check_summary.txt'
            window._write_quantitative_summary(str(report), results, [saved])
            if program._read_reduction_recipe(report)['attribution'] != program._CREDIT:
                raise RuntimeError('Missing attribution')
            np.testing.assert_allclose(np.loadtxt(output), np.loadtxt(example / 'synthetic_two_slit.dat'),
                                       rtol=1e-9, atol=1e-14)
            with np.load(output + '.cov.npz', allow_pickle=False) as actual, np.load(
                    example / 'synthetic_two_slit.dat.cov.npz', allow_pickle=False) as ref:
                np.testing.assert_allclose(actual['covariance'], ref['covariance'], rtol=1e-9, atol=1e-16)
                np.testing.assert_array_equal(actual['original_indices'], ref['original_indices'])
        window._forget_loaded_summary()
        check_defaults()
    finally:
        window.close()


def main():
    qt = program.QtWidgets
    qt.QApplication.setStyle('Fusion')
    app = qt.QApplication.instance() or qt.QApplication(sys.argv)
    if len(sys.argv)==3 and sys.argv[1]=='--curvature-self-test':
        from packaging_windows.curvature_smoke import run
        return run(sys.argv[2])
    if sys.argv[1:] == ['--self-test']:
        check_bundle()
        return 0
    window = program.GUI()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
