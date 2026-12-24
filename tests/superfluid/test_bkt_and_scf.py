"""BKT temperature, and the superfluid weight of a self-consistent
attractive-Hubbard superconductor."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw
from pyqula.kpointstk.kmesh import kmesh


def _square_swave(mu=-0.7, delta=0.4):
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(mu)
    h.add_swave(delta)
    return h


def test_bkt_temperature_satisfies_its_defining_self_consistency():
    """T_BKT = (pi/8) D_s(T_BKT) is the definition, so the returned
    temperature must satisfy it -- evaluated with the same mesh."""
    h = _square_swave()
    nk = 12
    tb = sw.bkt_temperature(h, nk=nk)
    assert tb > 0.
    d = sw.superfluid_weight(h, nk=nk, T=tb)
    rhs = np.pi/8.*np.sqrt(np.linalg.det(d))
    assert abs(tb-rhs) < 1e-5*tb, (tb, rhs)


def test_bkt_temperature_requires_two_dimensions():
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.3)
    with pytest.raises(NotImplementedError):
        sw.bkt_temperature(h, nk=10)


def _honeycomb_swave():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(-0.4)
    h.add_swave(0.3)
    return h


def test_the_temperature_function_is_the_weight_computed_from_scratch():
    """superfluid_weight_function diagonalizes every k-point once and then
    only re-evaluates the Fermi factors; at any T it must give the tensor
    superfluid_weight computes from scratch at that T"""
    h = _honeycomb_swave()
    ks = kmesh(2, nk=6)
    D = sw.superfluid_weight_function(h, ks=ks)
    for T in [0., 0.02, 0.07, 0.3]:
        ref = sw.superfluid_weight(h, ks=ks, T=T)
        assert np.max(np.abs(D(T)-ref)) < 1e-12*max(1., np.max(np.abs(ref)))


def test_a_state_unstable_against_a_twist_has_no_bkt_temperature():
    """In a Zeeman field b larger than the s-wave gap 0.4 the superfluid
    weight is negative at every low temperature, so the criterion has no
    solution and the call refuses. The square root of the determinant is
    positive for a negative definite tensor, and gave T_BKT=0.103 at b=0.6.
    Below the gap, at b=0.38, there is one solution, T=0.0103, where the
    weight is positive. On the triangular lattice in a field 0.35, larger than
    the gap 0.2, the closed form has no solution either, while the points of
    nk=21 miss the negative weight and those halfway between them have it"""
    def field(b):
        h = _square_swave(mu=-1.)
        h.add_zeeman([0., 0., b])
        return h
    D = sw.superfluid_weight(field(0.6), nk=40, T=0.103)
    assert np.linalg.eigvalsh(D)[1] < -0.2 # the closed form gives -0.262
    with pytest.raises(ValueError):
        sw.bkt_temperature(field(0.6), nk=40)
    h = field(0.38)
    tb = sw.bkt_temperature(h, nk=160)
    D = sw.superfluid_weight(h, nk=160, T=tb)
    assert abs(tb-0.0103) < 1e-4
    assert np.max(np.abs(np.pi/8.*D-tb*np.identity(2))) < 1e-3*tb
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_onsite(1.)
    h.add_zeeman([0., 0., 0.35])
    h.add_swave(0.2)
    with pytest.raises(ValueError):
        sw.bkt_temperature(h, nk=21)


def test_the_weight_of_a_mean_field_is_at_its_temperature_and_mesh():
    """The gap of a loop at T=0.3 goes with the occupations of T=0.3, so the
    weight of the converged state is the second derivative of the grand
    potential on the mesh and at the temperature of the loop. The
    occupations of T=0 give 0.73 instead of 0.44. The T=1e-7 of a loop is a
    numerical step: a nodal pairing with zero levels on the mesh keeps its
    weight of T=0. Both hold in any unit of energy"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(0.4)
    h.setup_nambu_spinor()
    h = h.get_mean_field_hamiltonian(U=-3., filling=0.4, nk=10, T=0.3,
                                     mf="swave")
    D = h.get_superfluid_weight()
    fd = sw.superfluid_weight_finite_difference(h, nk=10, T=0.3)
    assert np.max(np.abs(D-fd)) < 1e-5
    D4 = (h*1e-4).get_superfluid_weight()/1e-4
    assert np.max(np.abs(D4-D)) < 1e-6
    h = geometry.square_lattice().get_hamiltonian()
    h.add_pairing(mode="dx2y2", delta=0.2)
    D0 = h.get_superfluid_weight(nk=20, T=0.)
    h.temperature = 1e-7 # what a loop with the default T leaves
    assert np.max(np.abs(h.get_superfluid_weight(nk=20)-D0)) < 1e-10
    D4 = (h*1e4).get_superfluid_weight(nk=20)/1e4
    assert np.max(np.abs(D4-D0)) < 1e-6
