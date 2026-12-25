"""Elementary invariants of the correlation-matrix entanglement entropy:
a region with no entanglement has S=0, a region and its complement have
the same entropy for a pure global state, and the different ways of
specifying the region must select the same sites."""

import numpy as np
import pytest

from pyqula import geometry


def _finite_chain(n=12, has_spin=False):
    """Open chain of n sites as a 0-dimensional Hamiltonian"""
    g = geometry.chain()
    g = g.supercell(n)
    g.dimensionality = 0  # cut the periodic boundary: a finite molecule
    return g.get_hamiltonian(has_spin=has_spin)


def test_entropy_is_symmetric_under_swapping_the_two_halves():
    """For a pure global state rho_A and rho_B have the same nonzero
    spectrum, so S(A) = S(B) whatever the (here quite asymmetric) cut."""
    h = _finite_chain(n=12)
    for n_a in [1, 3, 5, 6, 9]:
        region_a = list(range(n_a))
        region_b = list(range(n_a, 12))
        s_a = h.get_entanglement_entropy(region=region_a)
        s_b = h.get_entanglement_entropy(region=region_b)
        assert abs(s_a - s_b) < 1e-10
        assert s_a > 0.0  # a gapless chain really is entangled


def test_degenerate_fermi_level_raises_instead_of_guessing():
    """A ring of 12 sites at half filling has states exactly at E=0: the
    ground state is degenerate, so there is no single Slater determinant
    to compute the entanglement of, and the occupied set must not be
    picked silently."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError):
        h.get_entanglement_entropy(nsuper=12)
    # the same ring with 14 sites is non-degenerate and works
    assert h.get_entanglement_entropy(nsuper=14) > 0.0


@pytest.mark.parametrize("shift,region", [(-1e-10, 0.3),
                                          (1e-10, 1./3. + 1e-10)])
def test_a_site_on_the_edge_of_the_region_against_the_bands(shift, region):
    """The first three cells of a ring of nine, for the one-band triangular
    lattice, against C(z-z') = (1/N) sum_k2 exp(-2 pi i k2 (z-z')) theta(-E).
    The ring is made of cells of three sites, and the middle one is displaced
    by a tiny amount, below or above the edge of the region that it sits on:
    the coordinate 0 of the ring, or 1/3"""
    g = geometry.triangular_lattice()
    s = 1 if np.linalg.norm(g.a1 + g.a2) < 1.1 else -1 # the third bond
    g = g.get_supercell([1, 3])
    g.r = np.array(g.r) + shift*np.outer([-1, 2, -1], g.a2)
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.37)
    N, k1, k2 = 9, 0.13, np.arange(9)/9
    E = 0.37 + 2.*sum(np.cos(2.*np.pi*k) for k in (k1, k2, k1 + s*k2))
    z = np.arange(3)
    phase = np.exp(-2j*np.pi*(z[:, None] - z[None, :])[:, :, None]*k2)
    zeta = np.linalg.eigvalsh(np.sum(phase[:, :, E < 0.], axis=2)/N)
    exact = -np.sum(zeta*np.log(zeta) + (1.-zeta)*np.log(1.-zeta))
    S = h.get_entanglement_entropy(nsuper=3, kpar=k1, region=region)
    assert abs(S - exact) < 1e-8


def test_the_half_of_a_flake_with_a_column_of_sites_in_the_middle():
    """The first half of a 5x5 square flake is two columns and the two lowest
    sites of the middle one, against the occupied states of its hopping
    matrix. The columns are bent by a tiny amount, of the size of a rounding,
    so that the central sites of the middle one have the smallest x"""
    g = geometry.square_lattice().get_supercell([5, 5])
    g.dimensionality = 0
    x, y, z = np.round(np.array(g.r)).T
    A = (x < 0.) | ((x == 0.) & (y < 0.))
    m = 0.37*np.eye(25) + (np.abs(np.abs(x[:, None] - x[None, :])
                                  + np.abs(y[:, None] - y[None, :]) - 1.) < 0.1)
    g.r = np.array([x + 1e-10*np.abs(y), y, z]).T
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.37)
    e, v = np.linalg.eigh(m)
    v = v[A][:, e < 0.]
    zeta = np.linalg.eigvalsh(v@v.T)
    zeta = zeta[(zeta > 1e-12) & (zeta < 1. - 1e-12)]
    exact = -np.sum(zeta*np.log(zeta) + (1.-zeta)*np.log(1.-zeta))
    assert abs(h.get_entanglement_entropy() - exact) < 1e-8


def test_a_region_is_a_set_of_sites():
    """A repeated site gives the correlation matrix repeated rows, which is
    the one of no region, and a store of integers 0 and 1 is the list of
    sites 0 and 1 repeated and not a mask. A mask of another system and an
    index between two sites are not a region either"""
    h = _finite_chain(n=8)
    h.add_onsite(lambda r: 0.1*r[0] + 0.05)
    mask = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    S = h.get_entanglement_entropy(region=mask == 1)
    assert abs(S - h.get_entanglement_entropy(region=[4, 2, 1, 3])) < 1e-12
    for region in (mask, [0, 1, 1], [True, True], [1., 2.4]):
        with pytest.raises(ValueError):
            h.get_entanglement_entropy(region=region)


@pytest.mark.parametrize("nsuper", [10, 11])
def test_the_region_is_made_of_whole_cells(nsuper):
    """Decoupled dimers, one in each cell of the ring, are not entangled
    with each other, so a region of whole cells has S=0, also when the ring
    has an odd number of them. The two sites of the dimer are at the two
    ends of the cell"""
    g = geometry.chain().get_supercell(2)
    g.r = np.array([[0.05, 0., 0.], [0.95, 0., 0.]])*g.a1[0]
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False, tij=lambda r1, r2: 0.)
    h.intra = np.array([[0., 1.], [1., 0.]])
    for region in (None, 0.3):
        S = h.get_entanglement_entropy(nsuper=nsuper, region=region)
        assert abs(S) < 1e-10
