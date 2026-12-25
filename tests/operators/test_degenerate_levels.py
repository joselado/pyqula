import numpy as np
import pytest

from pyqula import geometry
from pyqula.operatortk import degenerate

# Inside a degenerate level the diagonalization returns an arbitrary basis.
# The values of the operators must not depend on it: every result here is
# computed twice, from two random rotations U(d) of each level.


def _rotated(es, ws, seed):
    """ws with every degenerate level rotated by a random unitary"""
    rng = np.random.default_rng(seed)
    ws = np.array(ws, dtype=np.complex128)
    for l in degenerate.split(es, degenerate.level_tolerance(es)):
        d = len(l)
        if d > 1:
            x = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d))
            q, _ = np.linalg.qr(x)
            ws[:, l] = ws[:, l]@q
    return ws


def _values(h, names, k):
    """Values of the operators on every state, from two rotated bases"""
    ops = [h.get_operator(n) for n in names]
    hk = h.get_hk_gen()(k)
    hk = np.array(hk.todense()) if hasattr(hk, "todense") else np.array(hk)
    es, ws = np.linalg.eigh(hk)
    out = []
    for seed in (0, 1):
        w = degenerate.resolve(ops, es, _rotated(es, ws, seed), k=k)
        out.append(np.array([[np.real(o.braket(w[:, j], k=k))
                              for j in range(len(es))] for o in ops]))
    return es, out[0], out[1]


def test_linear_operator_on_a_spin_doublet():
    """sx on the spin-degenerate bands is +-1, in any basis"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    es, a, b = _values(h, ["sx"], [0.1, 0.2, 0.])
    assert np.allclose(a, b)
    assert np.allclose(np.abs(a), 1.)
    (k, e, c) = h.get_bands(operator="sx", nk=10, write=False)
    assert np.allclose(np.abs(c), 1.)


def test_sum_over_a_level_is_unchanged():
    """The sum of a linear operator over a level is the trace of P O"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    op = h.get_operator("sx")
    k = [0.2, 0.1, 0.]
    es, ws = np.linalg.eigh(np.array(h.get_hk_gen()(k)))
    w = degenerate.resolve([op], es, ws, k=k)
    for l in degenerate.split(es, degenerate.level_tolerance(es)):
        before = sum(np.real(op.braket(ws[:, j])) for j in l)
        after = sum(np.real(op.braket(w[:, j])) for j in l)
        assert np.isclose(before, after)


def test_berry_on_kramers_doublets():
    """On Kane-Mele the Berry curvature of a Kramers doublet is +-Omega,
    the spin-resolved one, in any basis, and the sparse Hamiltonian, whose
    Berry operator is built from inverse Green's functions without a
    matrix, gives the same values as the dense one"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    k = [0.3, 0.3, 0.]
    es, a, b = _values(h, ["berry"], k)
    assert np.allclose(a, b, atol=1e-6)
    for l in degenerate.split(es, degenerate.level_tolerance(es)):
        assert np.isclose(np.sum(a[0][l]), 0., atol=1e-6)
        assert np.abs(a[0][l[0]]) > 1.
    hs = h.copy()
    hs.turn_sparse()
    ess, sa, sb = _values(hs, ["berry"], k)
    assert np.allclose(sa, sb, atol=1e-6)
    # both build B from G at k alone with the same step on H(k), so they
    # agree to rounding (2e-14 relative here)
    assert np.allclose(sa, a, rtol=1e-8, atol=1e-10)


def test_ipr_of_the_zigzag_edge_states():
    """The four edge states at k=pi live on single sites, IPR 1"""
    g = geometry.honeycomb_zigzag_ribbon(10)
    h = g.get_hamiltonian(has_spin=True)
    es, a, b = _values(h, ["ipr"], [0.5, 0., 0.])
    assert np.allclose(a, b)
    assert np.allclose(a[0][np.abs(es) < 1e-6], 1.)


@pytest.mark.parametrize("biorthogonal", [True])
def test_non_hermitian_spin_doublets(biorthogonal):
    """Gain and loss on the two sublattices keep every level a spin
    doublet; the biorthogonal weights give sx=+-1"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True,
                                                      non_hermitian=True)
    h.add_onsite(lambda r: 0.3j*np.sign(r[0] + 1e-6))
    (k, e, c) = h.get_bands(operator="sx", nk=6, biorthogonal=biorthogonal,
                            write=False)
    assert np.allclose(np.abs(np.real(c)), 1.)


def test_multiples_and_sums_of_the_ipr_on_the_zigzag_edge_states():
    """A number times the IPR has the number times its value, and a sum the
    sum of the values. At k=0.45 the two edge states are degenerate; a
    sublattice mass of 1e-4 lifts the degeneracy, so there no choice of the
    basis enters, and it gives the same values"""
    g = geometry.honeycomb_zigzag_ribbon(14)
    k = [0.45, 0., 0.]
    out = []
    for m in (0., 1e-4):
        h = g.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(m)
        o = h.get_operator("ipr")
        ops = [o, 2.*o, o/2., -o, o + 3.]
        vals = []
        for op in ops:
            (ks, es, cs) = h.get_bands(kpath=[k], operator=op, write=False)
            vals.append(np.mean(cs[np.abs(es) < 1e-3]))
        out.append(vals)
    p = out[1][0]
    assert 0.5 < p < 0.99 # localized on one edge, on more than one site
    assert np.allclose(out[1], [p, 2*p, p/2, -p, p + 3.], atol=1e-6)
    assert np.allclose(out[0], out[1], atol=1e-6)


def test_weights_do_not_depend_on_the_unit_of_energy():
    """The levels of the honeycomb lattice with a mass m and an exchange
    field B are +-e+-|B|, with sublattice weight +-m/e whatever the unit u
    of energy is, also in joules. The site DOS follows as 1/u. The flat
    level at zero of the Lieb lattice, whose energies are only rounding
    errors, stays one spin doublet when it is computed alone"""
    k = [0.13, 0.22, 0.]
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.5)
    h.add_exchange([0.1, 0.2, 0.3])
    f = np.abs(np.array(h.get_hk_gen()(k))[0, 2])
    w = 0.5/np.sqrt(0.25 + f**2)
    lieb = geometry.lieb_lattice().get_hamiltonian()
    dos = []
    for u in (1., 1.6e-19):
        hu = u*h
        (_, e, c) = hu.get_bands(operator="sublattice", kpath=[k],
                write=False)
        assert np.allclose(c[np.argsort(e)], [-w, -w, w, w])
        (_, e, c) = (u*lieb).get_bands(operator="sx", kpath=[k],
                num_bands=2, write=False)
        assert np.allclose(np.sort(c), [-1., 1.])
        dos.append(u*hu.get_ldos(e=-1.2*u, delta=0.1*u, nk=6,
            integration="triangle", nrep=1, write=False)[2])
    assert np.ptp(dos[0]) > 0.1*np.max(dos[0]) # the two sites differ
    assert np.allclose(dos[0], dos[1], rtol=1e-6)
