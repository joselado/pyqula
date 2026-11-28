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


@pytest.mark.parametrize("T", [0.05, 0.01])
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


def test_rkky_generator_works_in_one_dimension():
    """The 1d Bloch-phase convention (only the first component of R and
    k enter), with a mesh that has degenerate pairs at the Fermi level"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(1.)
    get = rkky_generator(h, T=0.02, nk=24)
    for R in ([0, 0, 0], [1, 0, 0], [3, 0, 0]):
        ref = _rkky_reference(h, R, 0, 0, 24, 0.02)
        assert abs(get(R, 0, 0) - ref) < 1e-8*abs(ref) + 1e-12


def test_rkky_converges_in_the_mesh_at_fixed_temperature():
    """At T=0.05 a doped chain converges well before nk=200, to the 1e-7
    of the frequency sum, where the old smearing of 1/nk moved with the
    mesh"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(1.)
    a = rkky_generator(h, T=0.05, nk=200)
    b = rkky_generator(h, T=0.05, nk=601)
    for d in (1, 2, 3, 10):
        assert abs(a([d, 0, 0], 0, 0) - b([d, 0, 0], 0, 0)) < 1e-7


def test_rkky_sign_rule_of_a_bipartite_lattice():
    """At half filling the coupling is ferromagnetic (positive) within a
    sublattice and antiferromagnetic (negative) between the two"""
    h = geometry.chain().get_hamiltonian()
    get = rkky_generator(h, nk=200)
    js = np.array([get([d, 0, 0], 0, 0) for d in range(1, 8)])
    assert np.all(js[0::2] < 0.) and np.all(js[1::2] > 0.)


def test_rkky_generator_does_not_depend_on_the_order_of_the_R():
    """Whatever is memoized on R must be keyed on R"""
    h = _model()
    get = rkky_generator(h, nk=8)
    R1, R2 = [1, 0, 0], [0, 1, 0]
    a1 = get(R1, 1, 0)
    b = get(R2, 1, 0)
    a2 = get(R1, 1, 0)
    assert a1 == a2
    assert not np.isclose(a1, b)


def test_delta_is_refused_with_the_temperature_named():
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(TypeError, match="pass T"):
        rkky_generator(h, delta=0.1)
    with pytest.raises(ValueError, match="T>0"):
        rkky_generator(h, T=0.)
