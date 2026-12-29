"""Offline preflight for an isolated, trusted source environment. No scan files required."""
import os
os.environ['HDF5_PLUGIN_PRELOAD']='::'
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, platform, sys, ssl, hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import h5py
from PySide6 import QtCore, QtWidgets

def check():
    source=Path(__file__).with_name('pySAred_EH.py')
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with h5py.File('in-memory.h5','w',driver='core',backing_store=False) as test:
        a=np.arange(128,dtype='i4')
        test.create_dataset('test',data=a,compression='gzip')
        np.testing.assert_array_equal(test['test'][...],a)
    np.testing.assert_allclose(np.linalg.solve([[2.,1.],[1.,2.]],[4.,5.]),[1.,2.])
    return dict(scope='Source environment preflight only',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                os=platform.system(),architecture=platform.machine(),python=platform.python_version(),
                openssl=ssl.OPENSSL_VERSION,qt=QtCore.qVersion(),platform_plugin=app.platformName(),
                hdf5=h5py.version.hdf5_version,external_filter_loading='disabled at process start',
                packages={name:version(name) for name in ('numpy','scipy','matplotlib','h5py','pyqtgraph','PySide6-Essentials','shiboken6')},
                checks=['Qt application','in-memory gzip dataset','linear solve'])
if __name__=='__main__':
    print(json.dumps(check(),indent=2))
