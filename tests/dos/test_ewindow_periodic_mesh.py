"""The k-meshes of dos1d_ewindow, dos2d_ewindow and surface2bulk are periodic.

They sampled linspace(0,1,nk) with both endpoints, so k=0 and k=1, the same
point, were both counted: an O(1/nk) bias in the zone average, which halves
when nk doubles. On a periodic mesh the average of a smooth periodic function
converges exponentially, so with a broadening wider than the level spacing
the change from nk to 2nk falls much faster than that.
"""
import numpy as np

from pyqula import geometry, dos


def _rate(f, nks):
    """How much faster than 1/nk the result converges: the change from
    nk to 2nk divided by the change from 2nk to 4nk is 2 for a 1/nk bias"""
    y = [np.array(f(nk)) for nk in nks]
    return np.max(np.abs(y[0] - y[1]))/np.max(np.abs(y[1] - y[2]))


def test_dos1d_ewindow_converges_faster_than_one_over_nk():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    es = np.linspace(-3., 3., 61)
    f = lambda nk: dos.dos1d_ewindow(h, energies=es, delta=0.3,
            use_green=False, nk=nk, write=False)[1]
    assert _rate(f, [20, 40, 80]) > 8.


def test_dos2d_ewindow_converges_faster_than_one_over_nk():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    es = np.linspace(-3., 3., 61)
    f = lambda nk: dos.dos2d_ewindow(h, energies=es, delta=0.3,
            use_green=False, nk=nk, write=False)[1]
    assert _rate(f, [10, 20, 40]) > 8.


def test_surface2bulk_converges_faster_than_one_over_nk():
    """In the gap of a gapped honeycomb the integrand is smooth in k"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    f = lambda nk: dos.surface2bulk(h, n=5, nk=nk, delta=1e-3, e=0.0)[1]
    assert _rate(f, [10, 20, 40]) > 8.
