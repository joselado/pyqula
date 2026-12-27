"""Conventional/quantum-geometric decomposition of the superfluid weight.

Two things must hold: the split must add up to the general Kubo
result on the same k-points (it is computed from the normal state alone), and it
must *refuse* to report a split when the assumptions that give it meaning
do not hold, rather than silently returning numbers."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw


def _uniform_swave_models():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(-0.7)
    h.add_swave(0.5)
    yield "square", h
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(0.5)
    h.add_swave(0.4)
    yield "honeycomb", h
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(-0.5)
    h.add_swave(0.3)
    yield "chain", h


@pytest.mark.parametrize("T", [0.12])
def test_conventional_plus_geometric_equals_the_kubo_weight(T):
    """The two parts come from the normal state and the general formula from
    the BdG matrix, and they agree to machine precision on the very same
    points, the shifted meshes of the split."""
    for (name, h) in _uniform_swave_models():
        out = sw.superfluid_weight_decomposition(h, nk=10, T=T)
        ks = sw._shifted_mesh(h.geometry, h.dimensionality, 10)
        tot = sw.superfluid_weight(h, ks=ks, T=T)
        scale = max(np.max(np.abs(tot)), 1e-12)
        assert np.max(np.abs(out["total"]-tot))/scale < 1e-10, (name, out, tot)
        assert np.allclose(out["total"], out["conventional"]+out["geometric"])


def test_conventional_part_matches_the_liang_closed_form():
    """The implemented conventional part and Liang et al. Eq. (21) differ by
    a BZ integration by parts, so they must agree once the mesh is dense
    enough -- an independent check of the split, since the closed form uses
    neither the diamagnetic term nor any interband denominator. On the
    square lattice it is written here from eps = 2(cos kx + cos ky) - 0.7."""
    (mu, delta) = (-0.7, 0.5)
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(mu)
    h.add_swave(delta)
    k = 2.*np.pi*np.arange(60)/60
    (kx, ky) = np.meshgrid(k, k)
    E = np.sqrt((2.*np.cos(kx)+2.*np.cos(ky)+mu)**2+delta**2)
    for T in [0., 0.12]:
        a = sw.superfluid_weight_decomposition(h, nk=60, T=T)["conventional"]
        w = 1./E if T == 0. else (np.tanh(E/(2.*T))/E
                - 1./(2.*T*np.cosh(E/(2.*T))**2))
        b = np.mean(delta**2/E**2*w*(2.*np.sin(kx))**2) # both spins
        assert np.max(np.abs(a-b*np.identity(2)))/b < 5e-3, (T, a, b)


def test_conventional_part_of_two_bands_matches_the_closed_form():
    """The closed form needs the band velocities alone, here those of
    e = -mu +- sqrt(m^2+|f|^2), f = 1+exp(i k1)+exp(i k2), the honeycomb
    lattice with a sublattice imbalance m. It is isotropic, so half of the
    trace is enough."""
    (mu, m, delta, T) = (0.8, 0.3, 0.4, 0.05)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(-mu)
    h.add_sublattice_imbalance(m)
    h.add_swave(delta)
    k = 2.*np.pi*np.arange(120)/120
    (x, y) = np.meshgrid(k, k)
    e = np.sqrt(m**2+3.+2.*(np.cos(x)+np.cos(y)+np.cos(x-y)))
    (dx, dy) = (-np.sin(x)-np.sin(x-y), -np.sin(y)+np.sin(x-y))
    v2 = 3.*(dx**2+dy**2+dx*dy)/e**2 # a1^2 = 3, a1.a2 = 3/2
    D = 0.
    for s in [1., -1.]:
        E = np.sqrt((s*e-mu)**2+delta**2)
        w = np.tanh(E/(2.*T))/E-1./(2.*T*np.cosh(E/(2.*T))**2)
        D = D + np.mean(delta**2/E**2*w*v2)/2./(1.5*np.sqrt(3.)) # both spins
    out = sw.superfluid_weight_decomposition(h, nk=24, T=T)
    assert np.max(np.abs(out["conventional"]-D*np.identity(2))) < 1e-2*D, (
            out, D)


def test_split_is_isotropic_in_a_cell_that_is_not_reduced():
    """With the lattice vectors a1 and 3 a1 + a2 the symmetries of the
    honeycomb lattice are integer matrices with entries larger than one,
    and both parts must keep C3."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(0.5)
    h.add_swave(0.4)
    h = h.get_supercell([[1, 0], [3, 1]])
    out = sw.superfluid_weight_decomposition(h, nk=6, T=0.05)
    for key in ["conventional", "geometric"]:
        D = out[key]
        assert np.max(np.abs(D-D[0, 0]*np.identity(2))) < 1e-10, (key, D)


def test_split_does_not_depend_on_the_cell():
    """The bands of a supercell cross where they are folded on each other,
    and no current connects two momenta of the primitive cell, so the split
    is the one of the primitive cell on the unfolded mesh. The 3x3 cell
    folds both Dirac points on Gamma, together with other bands."""
    h = [h for (name, h) in _uniform_swave_models() if name == "honeycomb"][0]
    for (n, nk) in [(2, 3), (3, 2)]: # both unfold on nk=6, with K on it
        a = sw.superfluid_weight_decomposition(h, nk=n*nk, T=0.)
        b = sw.superfluid_weight_decomposition(h.get_supercell(n), nk=nk, T=0.)
        for key in ["conventional", "geometric"]:
            assert np.max(np.abs(a[key]-b[key])) < 1e-9, (n, key, a, b)


def test_split_with_a_potential_on_one_site():
    """A weak potential in a supercell opens small gaps where the folded
    bands cross, on lines of the mesh with Gamma, and must not change the
    split by more than its own size. A very large one is a vacancy, and
    gives the split of the lattice without that site."""
    def split(g, V, nk):
        h = g.get_hamiltonian()
        h.add_onsite([0.3+V]+[0.3]*(len(g.r)-1))
        h.add_swave(0.4)
        return sw.superfluid_weight_decomposition(h, nk=nk, T=0.05)[
                "conventional"]
    g = geometry.square_lattice().get_supercell(2)
    assert np.max(np.abs(split(g, 1e-3, 6)-split(g, 0., 6))) < 1e-3
    g = geometry.honeycomb_lattice().get_supercell(3)
    ref = split(g, 1e6, 2)
    g = g.remove(0)
    assert np.max(np.abs(split(g, 0., 2)-ref)) < 1e-4, ref


def test_decomposition_refuses_non_uniform_pairing():
    """A p-wave (non-local, non-uniform) gap has no conventional/geometric
    split in this sense; the general weight is still available."""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(-0.7)
    h.add_pairing(mode="pwave", delta=0.3, d=[0., 0., 1.])
    h.add_swave(0.0)
    with pytest.raises(ValueError, match="uniform on-site pairing"):
        sw.superfluid_weight_decomposition(h, nk=6, T=0.)
    assert sw.superfluid_weight(h, nk=6, T=0.)[0, 0] > 0.
