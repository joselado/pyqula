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


def test_total_energy_rkky_of_a_magnetized_cluster():
    """The coupling of two local fields along z is minus one half of the
    mixed second derivative of the energy, which second-order perturbation
    theory gives from the states of the cluster. The host has a moment on
    every site, from a Zeeman field, and a Rashba coupling, and the energy
    has a term linear in each field that is not part of the coupling"""
    h = _cluster()
    h.add_zeeman([0.,0.,0.8])
    h.add_rashba(0.4)
    assert np.min(np.abs(h.get_vev("sz")))>0.05 # a moment on every site
    e,u = np.linalg.eigh(np.asarray(h.intra))
    occ = e<0.
    de = e[occ][:,None] - e[~occ][None,:] # occupied minus empty
    def sz(i): # <n|sigma_z on the site i|m>, n occupied and m empty
        w = np.conjugate(u[2*i:2*i+2,occ]).T*np.array([1.,-1.])
        return w@u[2*i:2*i+2,~occ]
    r = h.geometry.r
    for j in (1,2,5):
        ref = -np.sum(sz(0)*np.conjugate(sz(j))/de).real
        out = h.get_rkky(mode="pm",ri=r[0],rj=r[j],dj=1e-2)
        assert abs(ref)>1e-2 and abs(out-ref)<1e-4 # O(dj^2)
