import numpy as np
import pytest

from pyqula import geometry
from pyqula import green
from pyqula import kdos
from pyqula.multihopping import MultiHopping


def test_kdos_long_range_square_lattice_matches_reference(tmp_path, monkeypatch):
    """Regression check for get_kdos on a square lattice with long-range
    hoppings and Rashba SOC, at a coarse resolution (15 energies and
    nit=15 instead of 100, and a 8x8 instead of 100x100 k-path scan for
    the bare band structure): the surface/bulk KDOS sums and the summed
    band energies must match the values recorded from a known-good run."""
    monkeypatch.chdir(tmp_path)
    g = geometry.square_lattice()
    h = g.get_hamiltonian(tij=[0.5, 0., 0., 0., 0.6, 0.3])
    h.add_rashba(0.5)
    energies = np.linspace(-6.0, 6.0, 15)
    (k, e, ds, db) = h.get_kdos(energies=energies, delta=1e-2, nit=15)

    ebsum = 0.0
    for ky in np.linspace(0., 1.0, 8):
        kpath = [[kx, ky, 0.] for kx in np.linspace(0., 1.0, 8)]
        (kb, eb) = h.get_bands(kpath=kpath)
        ebsum += np.sum(eb)

    assert np.isclose(np.sum(ds), 110.00793179113124, atol=1e-4)
    assert np.isclose(np.sum(db), 109.57374632696465, atol=1e-4)
    assert np.isclose(ebsum, 56.00000000000002, atol=1e-4)


def test_kdos_interface_haldane_domain_wall_matches_reference(tmp_path, monkeypatch):
    """Regression check for kdos.interface between two honeycomb
    Hamiltonians with opposite Haldane flux, at a coarse resolution (15
    energies, nk=10 instead of 100/50): the total interface KDOS must
    match the value recorded from a known-good run."""
    monkeypatch.chdir(tmp_path)  # writes KDOS_INTERFACE.OUT to cwd
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h1 = h.copy()
    h2 = h.copy()
    h1.add_haldane(0.1)
    h2.add_haldane(-0.1)
    out = kdos.interface(h1, h2, energies=np.linspace(-1.0, 1.0, 15), nk=10, delta=3e-2)
    assert np.isclose(np.sum(out), 1409.4394293855391, atol=1e-4)


def _haldane(far=0., cell=(2, 0, 0)):
    """Haldane model, with a hopping far to a distant cell"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h = h.get_multicell()
    d = dict(h.get_multihopping().get_dict())
    if far != 0.:
        for s in (1, -1): d[tuple(s*i for i in cell)] = far*np.eye(2) + 0j
    h.set_multihopping(MultiHopping(d))
    return h


@pytest.mark.parametrize("cell", [(2, 0, 0), (0, 2, 0), (3, 0, 0)])
def test_a_weak_far_hopping_keeps_the_chirality_of_the_edge(cell):
    """The chiral mode of the edge is at k=0.45 for E<0 and at k=0.55 for
    E>0, and a hopping of 1e-3 to a distant cell only shifts it a little"""
    es = np.array([-0.15, 0.15])
    kw = dict(energies=es, delta=2e-2, kpath=[[0.45, 0., 0.]], write=False)
    ref = _haldane().get_surface_kdos(**kw)[2]
    out = _haldane(1e-3, cell).get_surface_kdos(**kw)[2]
    assert ref[0] > 100*ref[1]
    assert np.max(np.abs(out - ref)) < 0.05*np.max(ref)


def test_the_interface_of_a_crystal_with_itself_is_the_bulk():
    """also with a hopping of two cells along the interface, where the two
    halves have opposite edges"""
    h = _haldane(0.05)
    out = green.interface_multienergy(h, h, k=[0.45, 0., 0.],
                                      energies=[-0.15, 0.5], delta=1e-2)
    for (bulk, s1, b2, s2, g) in out:
        assert np.max(np.abs(g[0:2, 0:2] - bulk)) < 1e-6*np.max(np.abs(bulk))
        assert np.max(np.abs(g[2:4, 2:4] - bulk)) < 1e-6*np.max(np.abs(bulk))
