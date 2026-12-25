"""The density of states of a clean chain is the same from the junction,
from the embedding and from the Hamiltonian.

The DOS is -Im Tr G/pi. The junction DOS (device_dos, behind get_dos and
the coupled DOS of a Heterostructure) and embedding.dos_impurity returned
-Im Tr G, pi times the DOS of h.get_dos at the same broadening."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures, embedding

E, DELTA = 0.4, 0.05


def test_junction_and_impurity_dos_of_a_clean_chain_are_the_chain_dos():
    """at E=0.4 the junction gave 0.5101 against 0.1624 from h.get_dos"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    (es, ref) = h.get_dos(energies=[E], delta=DELTA, nk=2000, write=False)
    ht = heterostructures.build(h, h)
    (es, dj) = ht.get_dos(energies=[E], delta=DELTA, write=False)
    (d0, dv) = embedding.dos_impurity(h, energies=[E], delta=DELTA,
                                      write=False)
    assert abs(dj[0] - ref[0]) < 1e-4*ref[0]
    assert abs(d0[0] - ref[0]) < 1e-4*ref[0]


def test_the_dos_of_each_central_cell_and_the_last_one_by_minus_one():
    """Two central cells of energies 3 and -3 between leads of energies 0.5
    and -0.5: the DOS of a long finite chain inverted directly. ic=-1 is the
    last central cell, and a cell that does not exist is refused"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    def site(v):
        out = h.copy()
        out.add_onsite(v)
        return out
    ht = heterostructures.build(site(.5), site(-.5),
                                central=[site(3.), site(-3.)])
    n = 400 # cells of each lead
    v = np.concatenate([.5*np.ones(n), [3., -3.], -.5*np.ones(n)])
    m = np.diag(E + 1j*DELTA - v) - np.eye(2*n+2, k=1) - np.eye(2*n+2, k=-1)
    ref = -np.diag(np.linalg.inv(m)).imag[n:n+2]/np.pi
    kw = dict(energy=E, delta=DELTA)
    for (ic, r) in [(0, ref[0]), (1, ref[1]), (-1, ref[1]), (-2, ref[0]),
                    ([-1], ref[1])]:
        assert abs(ht.get_dos(ic=ic, **kw) - r) < 1e-6*r
    with pytest.raises(IndexError):
        ht.get_dos(ic=2, **kw)
