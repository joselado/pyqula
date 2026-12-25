"""The BSE kernel is built from the interaction the mean field was
converged with, which the SCF stores as h.V in a halved convention. Getting
that factor wrong scales the whole kernel, so it is checked here against
the SCF's own mean-field routine rather than against the algebra."""
import numpy as np
import pytest

from pyqula import geometry, meanfield
from pyqula.bsetk.interaction import bare_interaction, density_interaction
from pyqula.scftk.densitydensity import get_mf_normal


def _hubbard_dimer(U):
    g = geometry.chain().supercell(2)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    return h.get_mean_field_hamiltonian(U=U, filling=0.5, mf="random",
                                        tol=1e-8)


def test_bare_interaction_reproduces_the_scf_mean_field():
    """The real check on the factor of two: the interaction returned here,
    put into the textbook Hartree-Fock expressions, must give exactly the
    mean field the SCF's own get_mf_normal builds from h.V."""
    h = _hubbard_dimer(1.7)
    Wm = bare_interaction(h)[(0, 0, 0)]
    n = Wm.shape[0]
    np.random.seed(0)
    a = np.random.random((n, n)) + 1j * np.random.random((n, n))
    dm = {(0, 0, 0): a + a.conj().T}  # a generic Hermitian density matrix
    mf = get_mf_normal(h.V, dm)[(0, 0, 0)]
    D = dm[(0, 0, 0)]
    ref = -Wm * D.T                       # Fock:    -W_ij dm_ji
    ref = ref + np.diag(Wm @ np.diag(D))  # Hartree: +sum_j W_ij n_j
    assert np.max(np.abs(mf - ref)) < 1e-10


def test_goldstone_modes_with_the_interaction_of_hubbardscf():
    """The state of meanfield.hubbardscf is a stationary point of
    U n_up n_dn, and its Neel moment breaks the spin rotation, so its
    excitons with the interaction it stores have two zero modes at Q=0, and
    the lowest Tamm-Dancoff energy is positive. The loop stores U on the
    (up,dn) entry alone, which is the same operator as U/2 on both"""
    h = meanfield.hubbardscf(geometry.bichain().get_hamiltonian(), U=4.,
            filling=0.5, mf="antiferro", nk=6, tol=1e-10,
            verbose=0).hamiltonian
    es = h.get_exciton_energies(nk=6, n=3)
    assert np.max(np.abs(es[0:2])) < 1e-3 and es[2].real > 1.
    assert h.get_exciton_energies(nk=6, n=1, tda=True)[0].real > 0.1
    assert h.get_goldstone_residual(nk=6) < 1e-6


def test_the_excitons_do_not_depend_on_the_writing_of_the_pairs():
    """n_i n_j = n_j n_i, so H_int = (1/2) sum W_ij(d) n_i n_j is the same
    operator with every bond listed from its two ends and with twice the
    coupling from one end, and it has the same excitons"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.)
    W = density_interaction(h, V1=1.)
    one = {(0, 0, 0): 2.*np.triu(W[(0, 0, 0)])}  # each bond from one end
    one[(1, 0, 0)] = 2.*W[(1, 0, 0)]
    kw = dict(nk=10, n=3)
    ref = h.get_exciton_energies(V=W, **kw)
    assert ref[0].real < 1.9  # bound, below the gap 2
    assert np.allclose(h.get_exciton_energies(V=one, **kw), ref, atol=1e-8)


def _coulomb(r1, r2):
    return 0.6 / np.sqrt((r1 - r2).dot(r1 - r2) + 0.25)


def _pairs_by_distance(g, W, shift):
    """Distance of every nonzero pair of a {direction: matrix} interaction,
    with its value, reading every shift-th row and column (2 for a spinful
    one, where the four spin blocks of a pair carry the same value)"""
    out = []
    for d, m in W.items():
        R = d[0] * g.a1 + d[1] * g.a2 + d[2] * g.a3
        n = m.shape[0] // shift
        for i in range(n):
            for j in range(n):
                v = m[shift * i, shift * j]
                if abs(v) > 1e-12:
                    out.append((np.linalg.norm(g.r[j] + R - g.r[i]), v))
    return out


def _shell_sizes(g, rmax, ncells=12):
    """Number of pairs of sites at each distance up to rmax, counted over a
    region of cells far larger than rmax"""
    sizes = dict()
    for i1 in range(-ncells, ncells + 1):
        for i2 in range(-ncells, ncells + 1):
            R = i1 * g.a1 + i2 * g.a2
            for i in range(len(g.r)):
                for j in range(len(g.r)):
                    dist = np.linalg.norm(g.r[j] + R - g.r[i])
                    if 1e-6 < dist < rmax + 1e-6:
                        key = round(dist, 5)
                        sizes[key] = sizes.get(key, 0) + 1
    return sizes


@pytest.mark.parametrize("has_spin", [True])
@pytest.mark.parametrize("rcut", [5.0])
def test_the_vr_tail_keeps_whole_distance_shells(has_spin, rcut):
    """A long-range Vr is kept for every pair up to rcut and for no pair
    beyond it, with every distance shell complete. The multicell builder
    alone kept an uneven fringe past its range (4 of the 6 pairs at
    distance 5 on the honeycomb lattice), which broke the three-fold
    rotation of the lattice."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=has_spin)
    W = density_interaction(h, Vr=_coulomb, rcut=rcut)
    pairs = _pairs_by_distance(g, W, 2 if has_spin else 1)
    kept = dict()
    for dist, v in pairs:
        assert dist < rcut + 1e-6
        # the value depends on the distance alone
        assert abs(v - _coulomb(np.zeros(3), np.array([dist, 0., 0.]))) < 1e-10
        kept[round(dist, 5)] = kept.get(round(dist, 5), 0) + 1
    assert kept == _shell_sizes(g, rcut)


def test_spinful_interaction_couples_every_spin_of_two_sites():
    """A density-density interaction does not depend on the spin, so the
    spinful W of the pair (i,j) is the spinless one on all four
    spin-orbital pairs, and the Hubbard U sits only on the up-down pair of
    the same site. On a cell of several sites with three shells and a Vr
    tail reaching several cells, every direction of the spinful W is the
    spinless W in every 2x2 block, exactly, plus U on the up-down entries
    of cell zero"""
    g = geometry.honeycomb_lattice().get_supercell(2)
    kw = dict(V1=0.7, V2=0.3, V3=0.1,
              Vr=lambda r1, r2: 0. if np.allclose(r1, r2) else
              0.5/np.linalg.norm(r1-r2), rcut=2.5)
    U = 1.3
    ws = density_interaction(g.get_hamiltonian(has_spin=True), U=U, **kw)
    w0 = density_interaction(g.get_hamiltonian(has_spin=False), **kw)
    assert set(ws) == set(w0) and len(w0) > 1
    n = len(g.r)
    for d in w0:
        ref = np.zeros((2*n, 2*n), dtype=np.complex128)
        for s1 in range(2):
            for s2 in range(2):
                ref[s1::2, s2::2] = w0[d]
        if d == (0, 0, 0):
            ref[np.arange(0, 2*n, 2), np.arange(1, 2*n, 2)] += U
            ref[np.arange(1, 2*n, 2), np.arange(0, 2*n, 2)] += U
        assert np.array_equal(ws[d], ref), d
