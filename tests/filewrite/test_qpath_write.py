"""The q-path of the collective-mode routines takes write= per call.

A default or labeled q-path writes KPOINTS_BANDS.OUT and BANDLINES.OUT, as
a k-path does. The global switch reached those files, but write= could not:
every routine below passed its keywords on to the solver at each q-point,
so write=False either raised there or was lost. Now write=False writes
nothing, the default is unchanged, and the numbers are the same.
"""
import os

import numpy as np
import pytest

from pyqula import geometry
from pyqula import filewrite
from pyqula import klist
from pyqula.bsetk.interaction import density_interaction


@pytest.fixture(autouse=True)
def unset_switch(monkeypatch):
    monkeypatch.setattr(filewrite, "_write", None)


def _gapped():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    return h


V = density_interaction(_gapped(), V1=0.6)
ES = np.linspace(0., 3., 10)


def _ferromagnet(V1=0.):
    """a ferromagnetic insulator, the state the magnon routes need: at half
    filling a large U splits the two spin bands of the honeycomb lattice
    by more than their width. It is 2D, since a 1D path writes no file. A
    V1 couples different sites, which sends the RPA magnons to the
    pair-basis route"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=8.0, V1=V1, filling=0.5, nk=6,
            mf="ferro", write=False)


_routines = {
    "qpath": lambda w: klist.get_qpath(geometry.honeycomb_lattice(), nq=5,
            write=w),
    "exciton_bands": lambda w: _gapped().get_exciton_bands(nq=4, nk=4, V=V,
            write=w),
    "exciton_kdos_bands": lambda w: _gapped().get_exciton_kdos_bands(nq=4,
            nk=4, V=V, method="dense", energies=ES, write=w),
    "exciton_structure_factor": lambda w:
            _gapped().get_exciton_structure_factor(nq=4, nk=4, V=V,
            method="dense", energies=ES, write=w),
    "plasmon_bands": lambda w: _gapped().get_plasmon_bands(V1=0.5, nq=4,
            nk=4, energies=np.linspace(0., 3., 20), write=w),
    "magnon_bands": lambda w: _ferromagnet().get_magnon_bands(nq=3, nk=6,
            energies=np.linspace(0., 2., 20), write=w),
    "magnon_bands_tdhf": lambda w: _ferromagnet().get_magnon_bands(
            method="tdhf", nq=3, nk=6, write=w),
    "magnon_bands_pair": lambda w: _ferromagnet(V1=0.5).get_magnon_bands(
            nq=3, nk=6, energies=np.linspace(0., 2., 20), write=w),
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
