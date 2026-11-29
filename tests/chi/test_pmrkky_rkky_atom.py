"""chitk/pmrkky.rkky_atom against second-order perturbation theory.

rkky_atom read `h` before any `h` existed and summed over range(no/2), a
float in Python 3, so it could not run. It is the finite-difference
density response to a local potential, and to first order in delta that
is the static charge susceptibility

    chi_ij = 2 sum_{n occ, m empty} psi_n(i) psi_m(i) psi_m(j) psi_n(j)
             / (E_m - E_n)

of a real Hamiltonian. rkky_atom_v1 computes the same response by
another bookkeeping (both perturbed spectra pooled under one Fermi
energy), so the two must also agree.
"""
import numpy as np

from pyqula import geometry
from pyqula.chitk import pmrkky


def _cluster():
    g = geometry.chain().get_supercell(6)
    g.dimensionality = 0 # an open six-site chain
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(np.array([0.3,-0.2,0.1,0.25,-0.15,0.05])) # no symmetry
    return h


def test_rkky_atom_is_the_static_charge_susceptibility():
    h = _cluster()
    e,v = np.linalg.eigh(np.asarray(h.intra))
    v = np.asarray(v).real
    nocc = 3 # half filling, the default filling=0.5
    chi = np.zeros((6,6))
    for n in range(nocc):
        for m in range(nocc,6):
            w = v[:,n]*v[:,m]
            chi += 2*np.outer(w,w)/(e[m]-e[n])
    delta = 1e-3
    for i in range(6):
        row = pmrkky.rkky_atom(h,i=i,delta=delta)
        assert np.max(np.abs(row/(2*delta) - chi[i])) < 1e-6 # O(delta^2)
        row1 = pmrkky.rkky_atom_v1(h,i=i,delta=delta)
        assert np.max(np.abs(row/delta - row1)) < 1e-8
