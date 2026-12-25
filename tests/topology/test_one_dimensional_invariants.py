"""The winding number of chiral one-dimensional Hamiltonians and the Z2
invariant of one-dimensional time-reversal-symmetric superconductors
(topology.winding_number, topology.z2_invariant_1d).

In one dimension the package had only the Zak phase, which is a Z2 and so
cannot tell one zero mode per end from two, and which is trivial for any
time-reversal-symmetric superconductor, whose two Kramers copies add up.
Both new invariants are checked against the Zak phase where it does apply:
its parity has to be the parity of the winding, and the Z2 of a helical
wire whose spin is conserved has to be the Zak parity of one spin block,
which is a Kitaev chain."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import topology


def _zak_parity(h):
    return (-1)**int(round(topology.berry_phase(h, nk=100, write=False)/np.pi))


def _ssh(t1, t2):
    """Two-site chain with intracell hopping t1 and intercell hopping t2"""
    g = geometry.bichain()
    x0 = g.r[0][0]

    def fun(r1, r2):
        dr = r1 - r2
        if abs(np.linalg.norm(dr) - 1.) > 1e-4:
            return 0.
        xm = (r1[0] + r2[0])/2.  # bond midpoint, intracell at x0+1/2
        return t1 if abs((xm - x0 - 0.5) % 2.) < 1e-4 else t2
    return g.get_hamiltonian(fun=fun, has_spin=False)


def _kitaev(mu):
    """One spin band isolated by a large Zeeman field, with p-wave
    pairing: the Kitaev chain, topological for |mu| < 2"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(20. + mu)
    h.add_zeeman([0., 0., 20.])
    h.add_pairing(mode="pwave", delta=0.3, d=[1., 0., 0.])
    return h


def _helical(mu, delta=0.3j, rashba=0., ds=0.):
    """Spin up and spin down paired with opposite chirality, time-reversal
    symmetric: two Kitaev chains that are Kramers partners"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(mu)
    if rashba:
        h.add_rashba(rashba)
    h.add_pairing(mode="pwave", delta=delta, d=[1., 0., 0.])
    if ds:
        h.add_swave(ds)
    return h


@pytest.mark.parametrize("t1,t2,w", [(0.5, 1., 1)])
def test_ssh_winding(t1, t2, w, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = _ssh(t1, t2)
    W = h.get_winding_number()  # the sublattice operator by default
    assert abs(W) == w
    assert (-1)**W == _zak_parity(h)


def test_winding_of_two_equal_channels():
    """q(k) has two zeros at radius r and angles +-2 rad, so one spin winds
    twice for r<1 and does not wind for r>1, and the spinful chain has twice
    that, also at a gap of 0.02 on the default mesh"""
    g = geometry.bichain()
    x0 = g.r[0][0]
    for (r, w) in [(0.995, 2), (1.005, 0)]:
        t = {1: r**2, -1: -2.*r*np.cos(2.), -3: 1.} # by distance from A to B
        def fun(r1, r2):
            (s1, s2) = [round(x[0] - x0)%2 for x in (r1, r2)]
            if s1 == s2: return 0.
            return t.get(round((r2[0] - r1[0])*(1 - 2*s1)), 0.)
        W = [g.get_hamiltonian(tij=fun, has_spin=s).get_winding_number()
             for s in (False, True)]
        assert abs(W[0]) == w and W[1] == 2*W[0]


def test_winding_of_a_long_chain_in_small_units():
    """The winding does not depend on the length of the unit cell nor on
    the unit of energy, and it is odd in the chiral operator. The
    determinant of the 130 cells is about 1e-328"""
    for (t1, t2) in [(0.5, 1.), (1., 0.5)]:
        w = _ssh(t1, t2).get_winding_number(nk=20)
        assert abs(w) == int(t1 < t2)
        h = _ssh(3e-3*t1, 3e-3*t2).get_supercell(130)
        S = h.get_operator("sublattice").get_matrix()
        for sign in (1, -1):
            assert h.get_winding_number(nk=20, chiral=sign*S) == sign*w


def test_winding_checks_in_small_units():
    """The chain keeps its three cases at a hopping of 1e-9: an integer with
    a gap, refused when the gap closes and when a mass breaks the chiral
    symmetry"""
    t = 1e-9
    assert abs(_ssh(0.5*t, t).get_winding_number(nk=20)) == 1
    with pytest.raises(ValueError, match="gap closes"):
        _ssh(t, t).get_winding_number(nk=20)
    h = _ssh(0.5*t, t)
    h.add_sublattice_imbalance(0.5*t)
    with pytest.raises(ValueError, match="anticommute"):
        h.get_winding_number(nk=20)


@pytest.mark.parametrize("mu", [0.])
def test_kitaev_chain_winding(mu, tmp_path, monkeypatch):
    """sigma_y tau_y is the chiral symmetry of the real BdG matrix"""
    monkeypatch.chdir(tmp_path)
    h = _kitaev(mu)
    W = h.get_winding_number()
    assert abs(W) == int(abs(mu) < 2.)
    assert (-1)**W == _zak_parity(h)


def test_winding_needs_a_chiral_symmetry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = _ssh(0.5, 1.)
    h.add_onsite(0.1)  # breaks the sublattice symmetry
    with pytest.raises(ValueError, match="anticommute"):
        h.get_winding_number()
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="chiral"):
        h.get_winding_number()  # no sublattice and not a Nambu Hamiltonian


@pytest.mark.parametrize("mu", [0.5])
def test_helical_wire_z2_is_the_kitaev_parity_of_one_spin(mu, tmp_path,
                                                         monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = _helical(mu)
    assert h.has_time_reversal_symmetry()
    nu = h.get_topological_invariant()
    assert nu == topology.z2_invariant_1d(h)
    assert nu == _zak_parity(_kitaev(mu))
    assert nu == topology.z2_invariant_1d(_helical(mu, delta=0.3))  # phase
    assert _zak_parity(h) == 1  # the two Kramers copies add up
