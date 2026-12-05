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


def test_first_operator_fixes_the_basis():
    """With ["sz","sx"] the states are the sz ones, where sx is zero"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    es, a, b = _values(h, ["sz", "sx"], [0.1, 0.2, 0.])
    assert np.allclose(a, b)
    assert np.allclose(np.abs(a[0]), 1.) and np.allclose(a[1], 0.)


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
    the spin-resolved one, in any basis"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    es, a, b = _values(h, ["berry"], [0.3, 0.3, 0.])
    assert np.allclose(a, b, atol=1e-6)
    for l in degenerate.split(es, degenerate.level_tolerance(es)):
        assert np.isclose(np.sum(a[0][l]), 0., atol=1e-6)
        assert np.abs(a[0][l[0]]) > 1.


def test_ipr_of_the_zigzag_edge_states():
    """The four edge states at k=pi live on single sites, IPR 1"""
    g = geometry.honeycomb_zigzag_ribbon(10)
    h = g.get_hamiltonian(has_spin=True)
    es, a, b = _values(h, ["ipr"], [0.5, 0., 0.])
    assert np.allclose(a, b)
    assert np.allclose(a[0][np.abs(es) < 1e-6], 1.)


def test_ipr_of_overlapping_states():
    """A 6-fold level of a flake: the values do not depend on the basis,
    and lie between the average of any basis and the projector bound"""
    g = geometry.honeycomb_lattice().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    es, a, b = _values(h, ["ipr"], None)
    assert np.allclose(a, b, atol=1e-6)
    level = np.abs(es + 1.) < 1e-6
    assert np.sum(level) == 6
    ws = np.linalg.eigh(np.array(h.intra.todense()) if hasattr(
        h.intra, "todense") else np.array(h.intra))[1][:, level]
    p = np.sum(np.abs(ws)**2, axis=1)
    bound = np.sum(p**2)/6.
    average = np.mean(np.sum(np.abs(ws)**4, axis=0))
    assert average < np.mean(a[0][level]) <= bound + 1e-9


def test_localize_depends_only_on_the_level():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 3)) + 1j*rng.normal(size=(20, 3))
    v, _ = np.linalg.qr(x)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)))
    w1, w2 = degenerate.localize(v), degenerate.localize(v@q)
    ipr = lambda w: np.sort(np.sum(np.abs(w)**4, axis=0))
    assert np.allclose(ipr(w1), ipr(w2), atol=1e-8)
    assert np.allclose(w1.conj().T@w1, np.identity(3))  # still orthonormal
    assert np.allclose((w1@w1.conj().T), v@v.conj().T)  # the same level


def test_berry_kdos_green_against_eigenstates():
    """B(k,w) in the Green's function agrees with B(k,e_n) on the
    eigenstates at the peak of a band"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    k = [0.3, 0.3, 0.]
    e0 = np.linalg.eigvalsh(np.array(h.get_hk_gen()(k)))[0]
    out = [h.get_kdos_bands(operator="berry", mode=m, energies=[e0],
                            delta=0.01, kpath=[k], write=False)[-1][0]
           for m in ["ED", "green"]]
    assert np.isclose(out[0], out[1], rtol=1e-2)


@pytest.mark.parametrize("biorthogonal", [False, True])
def test_non_hermitian_spin_doublets(biorthogonal):
    """Gain and loss on the two sublattices keep every level a spin
    doublet; both kinds of weights give sx=+-1"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True,
                                                      non_hermitian=True)
    h.add_onsite(lambda r: 0.3j*np.sign(r[0] + 1e-6))
    (k, e, c) = h.get_bands(operator="sx", nk=6, biorthogonal=biorthogonal,
                            write=False)
    assert np.allclose(np.abs(np.real(c)), 1.)


def test_ipr_weighted_ldos_of_a_degenerate_level():
    """The LDOS with the IPR at the zigzag edge level, from two bases"""
    from pyqula.ldostk.ldoswaves import ldos_waves_from_eigsystem
    h = geometry.honeycomb_zigzag_ribbon(10).get_hamiltonian()
    k = [0.5, 0., 0.]
    es, ws = np.linalg.eigh(np.array(h.get_hk_gen()(k)))
    op = h.get_operator("ipr")
    out = [ldos_waves_from_eigsystem(es, _rotated(es, ws, s).T, [0.0], 0.05,
                                     operator=op, k=k) for s in (0, 1)]
    assert np.allclose(out[0], out[1])
