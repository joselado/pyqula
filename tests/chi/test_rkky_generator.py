"""Tests for chitk.magneticresponse.rkky_generator.

The coupling is J_ij(R) = -chi_ij(R), with chi the static spin response of
one spin species at temperature T, taken as a Matsubara sum. It is checked
against the double sum over pairs of states written out directly, with the
exact weight f'(e) of a degenerate pair, and it must converge in the mesh
at a fixed temperature: the old routine tied its smearing to the mesh,
delta=1/nk, so it never converged."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk.magneticresponse import rkky_generator


def _model():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_zeeman([0., 0., 0.2])
    return h


def _rkky_reference(h, R, ii, jj, nk, T):
    """The double sum over the pairs of states (a,b) of the mesh,
    -(1/N_k^2) sum e^{i(k_a-k_b).R} psi_a(i) psi_a*(j) psi_b(j) psi_b*(i)
    (f_a-f_b)/(e_a-e_b), with f'(e_a) for a degenerate pair"""
    h = h.copy()
    h.remove_spin()
    es, ws, ks = h.get_eigenvectors(kpoints=True, nk=nk)
    es, ws, ks = np.array(es), np.array(ws), np.array(ks)
    phis = np.array([h.geometry.bloch_phase(np.array(R), k) for k in ks])
    a = phis*ws[:, ii]*np.conjugate(ws[:, jj])
    b = np.conjugate(phis)*ws[:, jj]*np.conjugate(ws[:, ii])
    f = 1./(1. + np.exp(es/T))
    de = es[:, None] - es[None, :]
    deg = np.abs(de) < 1e-9
    F = np.where(deg, -f[:, None]*(1. - f[:, None])/T,
                 (f[:, None] - f[None, :])/np.where(deg, 1., de))
    nkt = len(es)/len(h.geometry.r)
    return -(a@F@b).real/nkt**2


@pytest.mark.parametrize("T", [0.05])
def test_rkky_generator_matches_the_double_sum(T):
    """Several R and site pairs of a spinful honeycomb lattice with a
    Zeeman field, which splits the two spin species"""
    h = _model()
    nk = 8
    get = rkky_generator(h, T=T, nk=nk)
    for R in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -2, 0]):
        for (ii, jj) in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ref = _rkky_reference(h, R, ii, jj, nk, T)
            assert abs(get(R, ii, jj) - ref) < 1e-8*abs(ref) + 1e-12, R


def test_rkky_sign_rule_of_a_bipartite_lattice():
    """At half filling the coupling is ferromagnetic (positive) within a
    sublattice and antiferromagnetic (negative) between the two"""
    h = geometry.chain().get_hamiltonian()
    get = rkky_generator(h, nk=200)
    js = np.array([get([d, 0, 0], 0, 0) for d in range(1, 8)])
    assert np.all(js[0::2] < 0.) and np.all(js[1::2] > 0.)
