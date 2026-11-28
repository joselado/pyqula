"""Three pieces of topologytk/greenwinding.py built on the winding of
G^-1(z, q): the builder hamiltonian_ginv of z - H(q) - Sigma(z, q), the
topological Hamiltonian -G^-1(E, q) of Wang and Zhang (arXiv:1203.1028)
through topological_hamiltonian_chern, and the Green's function of a part
of the system, projected_ginv. Each is held to an independent route: the
winding over a window against the integer of the topological Hamiltonian,
and the window of a part against the plaquette integers of the bands of H
and of the rest of the system."""
import numpy as np
import pytest

from pyqula import geometry, multilayers
from pyqula.topologytk import greenwinding as gw
from pyqula.topologytk.plaquette import chern_from_states

I2 = np.identity(2)


def _haldane(t2=0.2):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_onsite(0.05)
    return h


def _plow(hk):
    def p(q):
        e, u = np.linalg.eigh(hk(q))
        return np.outer(u[:, 0], np.conj(u[:, 0]))
    return p


def test_hamiltonian_ginv_is_z_minus_h_with_its_derivative():
    """The batched builder against the plain lambda: the same matrices and
    the same winding, with the exact derivative and with a self-energy"""
    h = _haldane()
    hk = h.get_hk_gen()
    ginv, dg = gw.hamiltonian_ginv(h)
    q = np.array([0.13, 0.27, 0.])
    zs = np.array([0.3 + 0.7j, -1.1 + 0.2j, 2.])
    assert np.max(np.abs(ginv(zs, q) - np.array([z*I2 - hk(q) for z in zs]))) < 1e-14
    assert np.allclose(dg(zs, q), I2[None])
    w0 = gw.window_chern(lambda z, q: z*I2 - hk(q), [-3.5, 0.], nq=8, nz=10)
    w1 = gw.window_chern(ginv, [-3.5, 0.], nq=8, nz=10, batched=True,
                         dginv_dz=dg)
    assert abs(w0 - w1) < 1e-8
    sigma = lambda z, q: 0.36/(z - 0.1)*I2 # one bath level per site
    gs, dgs = gw.hamiltonian_ginv(h, selfenergy=sigma)
    assert dgs is None
    ref = np.array([z*I2 - hk(q) - sigma(z, q) for z in zs])
    assert np.max(np.abs(gs(zs, q) - ref)) < 1e-14


def test_hamiltonian_ginv_of_a_sparse_hamiltonian():
    hs = _haldane().get_supercell(2)
    assert hs.is_sparse
    hd = hs.copy()
    hd.turn_dense()
    q = np.array([0.13, 0.27, 0.])
    zs = np.array([0.3 + 0.7j])
    a = gw.hamiltonian_ginv(hs)[0](zs, q)
    b = gw.hamiltonian_ginv(hd)[0](zs, q)
    assert np.max(np.abs(a - b)) < 1e-14


def _bath_models():
    """The three self-energies of tests/topology/test_green_winding.py, each
    with energies in the gaps of G, below and above the zero of G at e_b,
    and the integer measured there (topological Hamiltonian, which the
    winding gave within 4e-3 at nq=nz=12)"""
    h = _haldane()
    hk = h.get_hk_gen()
    out = []
    # 1) one bath level per site, a zero with the identity as residue
    g1 = lambda z, q: z*I2 - hk(q) - 0.36/(z - 0.1)*I2
    out.append((g1, -3.6, [(-0.675, 1), (0.098, 0), (0.825, 1)]))
    # 2) the bath couples to the lower band only
    p = _plow(hk)
    g2 = lambda z, q: z*I2 - hk(q) - p(q)/(z - 0.1)
    out.append((g2, -3.75, [(-0.691, 1), (0.249, 0), (0.841, 1)]))
    # 3) the bath couples to a band that does not commute with H
    hkp = _haldane(-0.2).get_hk_gen()
    def g3(z, q):
        u = np.linalg.eigh(hkp(q))[1][:, 0]
        return z*I2 - hk(q) - 0.25*np.outer(u, np.conj(u))/(z - 0.05)
    out.append((g3, -3.53, [(-0.511, 1), (0.654, 1)]))
    return out


def test_topological_hamiltonian_equals_the_winding_with_a_self_energy():
    """At an energy E in a gap, the states of G^-1(E, q) with a positive
    eigenvalue carry the Chern number of the window from below every pole
    and zero of G up to E, also when the zero of G at e_b is below E.
    Measured: the winding at nq=nz=12 is within 4e-3 of the integer, which
    the topological Hamiltonian gives to 1e-12 on the same mesh. In model 2
    the occupied space is empty between e_b and the upper pole, where the
    zero cancels the lower band, and the result is 0."""
    for (ginv, lo, points) in _bath_models():
        for (E, c) in points:
            th = gw.topological_hamiltonian_chern(ginv, E, nq=12)
            assert abs(th - c) < 1e-8
            w = gw.window_chern(ginv, [lo, E], nq=12, nz=12)
            assert abs(w - c) < 5e-3


@pytest.mark.filterwarnings("ignore:divide by zero", "ignore:invalid value")
def test_topological_hamiltonian_errors():
    h = _haldane()
    hk = h.get_hk_gen()
    with pytest.raises(ValueError, match="Hermitian"):
        gw.topological_hamiltonian_chern(
            lambda z, q: z*I2 - hk(q) + 0.3j*I2, 0., nq=4)
    with pytest.raises(ValueError, match="crosses the energy"):
        gw.topological_hamiltonian_chern(lambda z, q: z*I2 - hk(q), -1.5,
                                         nq=6) # inside the lower band
    with pytest.raises(ValueError, match="pole"):
        gw.topological_hamiltonian_chern(
            lambda z, q: z*I2 - hk(q) - 0.36/(z - 0.1)*I2, 0.1, nq=4)
    # every state occupied, and none: a trivial bundle either way
    assert abs(gw.topological_hamiltonian_chern(
        lambda z, q: z*I2 - hk(q), 4.0, nq=4)) < 1e-12
    assert gw.topological_hamiltonian_chern(
        lambda z, q: z*I2 - hk(q), -4.0, nq=4) == 0.


def _bilayer(t2, tperp, shift):
    """AA bilayer of the Haldane model, layer 2 shifted by shift"""
    g = multilayers.bilayer_geometry(geometry.honeycomb_lattice(),
                                     mvl=[0., 0.], dz=3.0)
    h = g.get_hamiltonian(has_spin=False,
                          tij=multilayers.multilayer_hopping(dz=3.0, ti=tperp))
    h.add_haldane(t2)
    h.add_onsite(lambda r: shift if r[2] > 0 else 0.05)
    return h


def test_projected_ginv_is_the_inverse_of_the_block():
    h = _bilayer(0.2, 0.5, -0.4)
    a = [i for (i, r) in enumerate(h.geometry.r) if r[2] < 0]
    ginv, dg = gw.projected_ginv(h, a)
    hk = h.get_hk_gen()
    q = np.array([0.13, 0.27, 0.])
    zs = np.array([0.3 + 0.7j, -1.1 + 0.2j])
    m = np.asarray(hk(q))
    ref = np.array([np.linalg.inv(np.linalg.inv(z*np.identity(4) - m)[np.ix_(a, a)])
                    for z in zs])
    assert np.max(np.abs(ginv(zs, q) - ref)) < 1e-12 # 1e-15 measured
    dz = 1e-6
    fd = (ginv(zs + dz, q) - ginv(zs - dz, q))/(2.*dz)
    assert np.max(np.abs(dg(zs, q) - fd)) < 1e-6


@pytest.mark.parametrize("t2,tperp,shift,points", [
    (0.2, 0.5, -0.4, [(-0.175, 1)]),
    (0.2, 0.4, 6.5, [(0.025, 1), (3.263, 0), (6.512, 0)])])
def test_window_of_a_layer_is_the_bands_minus_the_rest(t2, tperp, shift,
                                                       points):
    """G of one layer of a bilayer: the window from below every band to E
    gives the Chern number of the bands of H below E minus that of the
    bands of the other layer H_BB below E, both from the plaquette sum. In
    the first bilayer that is 2 - 1. Measured: winding within 1.3e-3 of the
    rule at nq=nz=12, the topological Hamiltonian exact, and the count of
    poles minus zeros the integers 1, 1, 2 and 2, within 8e-5 (at E=3.263,
    0.24 from the nearest band, the z integral at nz=12 is the limit)."""
    h = _bilayer(t2, tperp, shift)
    hk = h.get_hk_gen()
    a = [i for (i, r) in enumerate(h.geometry.r) if r[2] < 0]
    b = [i for i in range(4) if i not in a]
    H = lambda q: np.asarray(hk(q))
    ks = h.geometry.get_kmesh(nk=24)
    eh = np.array([np.linalg.eigvalsh(H(k)) for k in ks])
    eb = np.array([np.linalg.eigvalsh(H(k)[np.ix_(b, b)]) for k in ks])
    ch = [chern_from_states(lambda q, i=i: np.linalg.eigh(H(q))[1].T[i:i+1],
                            nq=16) for i in range(4)]
    cb = [chern_from_states(lambda q, i=i:
                            np.linalg.eigh(H(q)[np.ix_(b, b)])[1].T[i:i+1],
                            nq=16) for i in range(2)]
    ginv, dg = gw.projected_ginv(h, a)
    lo = min(eh.min(), eb.min()) - 0.5
    for (E, c) in points:
        below = lambda e: e.max(axis=0) < E
        rule = np.sum(np.array(ch)[below(eh)]) - np.sum(np.array(cb)[below(eb)])
        assert round(rule) == c # the rule, from the plaquette integers
        r = gw.window_chern(ginv, [lo, E], nq=12, nz=12, batched=True,
                            dginv_dz=dg, full_output=True)
        assert abs(r.chern - c) < 5e-3
        assert abs(gw.topological_hamiltonian_chern(ginv, E, nq=12,
                                                    batched=True) - c) < 1e-8
        n = np.sum(below(eh)) - np.sum(below(eb)) # poles minus zeros
        assert np.max(np.abs(r.count - n)) < 1e-3


def test_projected_ginv_errors():
    h = _bilayer(0.2, 0.4, 0.)
    for bad in ([], [0, 0], [0, 4], [0, 1, 2, 3], [0.5]):
        with pytest.raises(ValueError, match="orbitals"):
            gw.projected_ginv(h, bad)
