import os

import numpy as np
import pytest

from pyqula import geometry
from pyqula import filewrite


@pytest.fixture(autouse=True)
def unset_switch(monkeypatch):
    """every test starts with the switch unset, and cannot leave it set for
    the rest of the suite, whatever it does to it"""
    monkeypatch.setattr(filewrite,"_write",None)


def _files(path):
    return sorted(os.listdir(path))


def _flat(out):
    """every number a routine returned, real and imaginary parts, as one
    real array"""
    if np.isscalar(out): out = [out]
    if isinstance(out,np.ndarray): out = [out]
    z = np.concatenate([np.ravel(np.array(o,dtype=complex)) for o in out])
    return np.concatenate([z.real,z.imag])


def _haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    return h


# name -> call(write). Each is called once with the switch set to False and
# no write=, and once with write=True, and must return the same numbers
_routines = {
    "bands": lambda w: _haldane().get_bands(nk=20,write=w),
    }


@pytest.mark.parametrize("name",list(_routines))
def test_switched_off_writes_nothing_and_returns_the_same(name,tmp_path,
        monkeypatch):
    (off,on) = (tmp_path/"off",tmp_path/"on")
    off.mkdir() ; on.mkdir()
    filewrite.set_write(False)
    monkeypatch.chdir(off)
    silent = _routines[name](None) # no write= in the call
    assert _files(off) == [], name
    monkeypatch.chdir(on)
    written = _routines[name](True) # the call wins over the switch
    assert _files(on) != [], name
    (a,b) = (_flat(silent),_flat(written))
    assert a.shape == b.shape
    assert np.max(np.abs(a-b)) < 1e-10, name


def test_resolution_order():
    assert filewrite.resolve(None,True) is True
    assert filewrite.resolve(None,False) is False
    filewrite.set_write(False)
    assert filewrite.get_write() is False
    assert filewrite.resolve(None,True) is False
    assert filewrite.resolve(True,False) is True
    filewrite.set_write(True)
    assert filewrite.resolve(None,False) is True
    assert filewrite.resolve(False,True) is False
