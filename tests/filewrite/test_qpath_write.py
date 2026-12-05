"""The q-path of the collective-mode routines takes write= per call.

A default or labeled q-path writes KPOINTS_BANDS.OUT and BANDLINES.OUT, as
a k-path does. The global switch reached those files, but write= could not:
the collective-mode routines passed their keywords on to the solver at each
q-point, so write=False either raised there or was lost. Now write=False
writes nothing, the default is unchanged, and the numbers are the same. The
test checks it on klist.get_qpath, the q-path these routines share.
"""
import os

import numpy as np
import pytest

from pyqula import geometry
from pyqula import filewrite
from pyqula import klist


@pytest.fixture(autouse=True)
def unset_switch(monkeypatch):
    monkeypatch.setattr(filewrite, "_write", None)


_routines = {
    "qpath": lambda w: klist.get_qpath(geometry.honeycomb_lattice(), nq=5,
            write=w),
    }


def _flat(out):
    if isinstance(out, np.ndarray): out = [out]
    return np.concatenate([np.ravel(np.array(o, dtype=complex)) for o in out])


@pytest.mark.parametrize("name", list(_routines))
def test_write_false_writes_no_path_and_returns_the_same(name, tmp_path,
        monkeypatch):
    (off, on) = (tmp_path/"off", tmp_path/"on")
    off.mkdir() ; on.mkdir()
    monkeypatch.chdir(off)
    silent = _routines[name](False)
    assert os.listdir(off) == [], name
    monkeypatch.chdir(on)
    written = _routines[name](None) # the default of the routine
    assert {"KPOINTS_BANDS.OUT", "BANDLINES.OUT"} <= set(os.listdir(on))
    (a, b) = (_flat(silent), _flat(written))
    assert a.shape == b.shape
    assert np.max(np.abs(a - b)) < 1e-10, name
