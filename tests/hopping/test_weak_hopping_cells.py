"""A weak hopping keeps its cells.

The parametric builders behind g.get_hamiltonian(tij=...) dropped every
cell whose matrix had sum|m| <= 1e-5, an absolute threshold. A weak hopping
kept its bonds inside the cell and lost all its bonds to the other cells,
so the Bloch Hamiltonian was not the one of the hopping. A cell is now
dropped only when its matrix is exactly zero.
"""

import numpy as np

from pyqula import geometry
from pyqula.specialhopping import NNG


def first_neighbor(t):
    """A hopping t between sites at distance 1"""
    def f(r1,r2):
        d = np.linalg.norm(np.array(r1)-np.array(r2))
        return t*float(abs(d-1.)<1e-6)
    return f


def test_a_weak_hopping_reaches_the_next_cell():
    """On the chain of one site every first-neighbor bond goes to the next
    cell, so H(k=0) = 2t. With t=1e-6 the two cells were dropped and
    H(k=0) was zero, for a function and for a generator"""
    g = geometry.chain()
    t = 1e-6
    for tij in (first_neighbor(t),NNG(g,[t])):
        h = g.get_hamiltonian(has_spin=False,tij=tij)
        hk = np.array(h.get_hk_gen()([0.,0.,0.]))
        assert abs(hk[0,0]-2.*t)<1e-15


def test_a_weak_second_neighbor_survives_the_sparse_build():
    """A second-neighbor hopping t2 on the honeycomb lattice shifts both
    levels by 6*t2 at Gamma and by -3*t2 at K. The sparse build of a
    hopping function dropped every value with |t| <= 1e-3, so t2=5e-4 was
    lost there and kept in the dense build"""
    t2 = 5e-4
    def f(r1,r2):
        d = np.linalg.norm(np.array(r1)-np.array(r2))
        if abs(d-1.)<1e-6: return 1.
        if abs(d-np.sqrt(3.))<1e-6: return t2
        return 0.
    g = geometry.honeycomb_lattice()
    shifts = {(0.,0.,0.):6.*t2,(1./3.,1./3.,0.):-3.*t2}
    clean = g.get_hamiltonian(has_spin=False).get_hk_gen()
    for sparse in (False,True):
        hk = g.get_hamiltonian(tij=f,has_spin=False,is_sparse=sparse).get_hk_gen()
        for k,shift in shifts.items():
            m = hk(k)
            if hasattr(m,"toarray"): m = m.toarray()
            e = np.linalg.eigvalsh(np.array(m))
            e0 = np.linalg.eigvalsh(np.array(clean(k)))
            assert np.max(np.abs(e-e0-shift))<1e-12
