"""The supercell of a Hamiltonian along any integer matrix M,
h.get_supercell(M) with A_supercell = M A.

A supercell is the same crystal written with a larger cell, so at a Bloch
momentum kS of the supercell its spectrum must be the union of the spectra
of the unit cell at the N = |det M| momenta M^-1 (kS + q) that fold onto it.
This holds for any term of the unit cell (spin-orbit coupling, an exchange
field, complex hoppings, pairing), which is what a supercell built from the
geometry alone would miss.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from pyqula import geometry


def dense(m):
    return np.array(m.todense()) if hasattr(m,"todense") else np.array(m)


def folded(M,kS,dim):
    """The momenta of the unit cell that fold onto kS"""
    Minv = np.linalg.inv(np.array(M,dtype=float))
    out = []
    rng = range(-6,7)
    for j0 in rng:
        for j1 in (rng if dim>1 else [0]):
            for j2 in (rng if dim>2 else [0]):
                p = np.mod(Minv@(kS+np.array([j0,j1,j2],dtype=float)),1.)
                if not any(np.allclose(p,u,atol=1e-9) for u in out):
                    out.append(p)
    return out


def check(h,M,kS=(0.13,0.37,0.29)):
    hs = h.get_supercell(M)
    kS = np.array(kS)
    kS[h.dimensionality:] = 0.
    es = eigh(dense(hs.get_hk_gen()(kS)),eigvals_only=True)
    ps = folded(M,kS,h.dimensionality)
    N = int(round(abs(np.linalg.det(np.array(M,dtype=float)))))
    assert len(ps)==N
    assert hs.intra.shape[0]==N*h.intra.shape[0]
    e0 = np.sort(np.concatenate([eigh(dense(h.get_hk_gen()(p)),
        eigvals_only=True) for p in ps]))
    assert np.max(np.abs(es-e0))<1e-10
    return hs


SQRT3 = [[2,1,0],[-1,1,0],[0,0,1]]
SEVEN = [[3,1,0],[-1,2,0],[0,0,1]]
SHEAR = [[2,0,0],[1,3,0],[0,0,1]]


@pytest.mark.parametrize("M",[SHEAR])
def test_spinful_honeycomb_with_rashba_and_exchange(M):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1,0.2,0.3])
    h.add_sublattice_imbalance(0.2)
    check(h,M)


@pytest.mark.parametrize("M",[SQRT3])
def test_haldane_complex_second_neighbors(M):
    """Complex second-neighbor hoppings: the orientation of every bond
    matters, so a wrong direction of a hopping changes the spectrum; the
    sublattice imbalance breaks the inversion that would map k to -k and
    hide a reversed direction"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.3)
    check(h,M)


def test_nambu_pairing():
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_rashba(0.2)
    h.add_swave(0.3)
    check(h,SEVEN)


def spectrum(h,k):
    return eigh(dense(h.get_hk_gen()(np.array(k,dtype=float))),
            eigvals_only=True)


def test_repetition_keeps_long_range_hoppings():
    """A repetition supercell is the same crystal, so it keeps every hopping
    of the unit cell however far it reaches. A hopping function fills the
    cells up to |n|=5, and along the direction that is not repeated a
    repetition used to drop the cells beyond 3 without a word; the bands of
    the supercell were then not the folded bands of the unit cell"""
    g = geometry.square_lattice()
    def f(r1,r2):
        d = np.linalg.norm(np.array(r1)-np.array(r2))
        return np.exp(-d) if d>0.1 else 0.
    h = g.get_hamiltonian(tij=f,has_spin=False)
    ns = [2,1,1]
    hs = h.get_supercell(ns[0:2])
    kS = np.array([0.13,0.29,0.])
    es = spectrum(hs,kS)
    e0 = np.sort(np.concatenate([spectrum(h,p)
        for p in folded(np.diag(ns),kS,2)]))
    assert np.max(np.abs(es-e0))<1e-10
