# Tests of the triangle and qtci integrations of the optical conductivity
# (conductivitytk/kubosimplex.py). Each one checks the new k-integration
# against an independent path -- the plain grid sum of kubo.py, the Chern
# number of topology.py, the universal conductivity of graphene -- or
# against an exact relation, never against a recorded number.
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula.conductivitytk import kubo


def _haldane(t2=0.2, has_spin=False):
    """Spinless Haldane model at a Fermi level inside its gap, the same
    model as in test_optical_conductivity.py"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_haldane(t2)
    h.shift_fermi(0.3)
    return h


def _gapped_honeycomb(has_spin=False):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.3)
    return h


def test_triangle_agrees_with_the_grid_sum():
    """The triangle integration and the grid sum are two discretizations of
    the same Brillouin-zone integral. At a broadening the grid can resolve,
    a coarse triangle mesh must reproduce a fine grid for the full complex
    tensor, the Hall component included, at frequencies inside the gap,
    across the absorption edge and in the band. The triangle result
    converges at second order in the mesh spacing, and omega=2 sits on a
    van Hove singularity, which sets the tolerance."""
    h = _haldane()
    ws = [0.3, 1.2, 2.0, 3.0]
    _, s_tri = conductivity.optical_conductivity(h, energies=ws, nk=192,
            T=0.01, delta=0.03, integration="triangle")
    _, s_grid = conductivity.optical_conductivity(h, energies=ws, nk=480,
            T=0.01, delta=0.03, integration="grid")
    scale = np.max(np.abs(s_grid[:,0,0]))
    assert np.max(np.abs(s_tri[:,:2,:2]-s_grid[:,:2,:2])) < 5e-3*scale
    assert abs(s_grid[0,0,1]) > 0.1*scale # the Hall part is really tested


def test_triangle_graphene_universal_conductivity_at_small_broadening():
    """Graphene absorbs pi e^2/(4h) = 1/8 per spin in the Dirac regime. The
    transition energy is a cone there, not smooth at K, and the broadening
    is far below the mesh spacing, so this checks that the linear
    interpolation still converges to the right value. The tight-binding
    dispersion raises the absorption above 1/8 by about 1% at 0.3 t, which
    sets the tolerance."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    _, sigma = conductivity.optical_conductivity(h, energies=[0.2,0.3],
            nk=240, T=0.01, delta=1e-3, integration="triangle")
    universal = 1./8.
    assert np.allclose(sigma[:,0,0].real, universal, rtol=2e-2)
    assert np.allclose(sigma[:,1,1].real, universal, rtol=2e-2)


def test_qtci_reproduces_the_triangle_result_on_the_same_mesh():
    """With integration='qtci' the transition energies and weights are
    reconstructed from a quantics tensor cross interpolation instead of
    being computed on every point; the triangle integral on top is the
    same. On the same 2^R mesh the two must agree to the interpolation
    tolerance, including the Hall component."""
    h = _haldane()
    ws = [0.3, 1.2, 2.0]
    kw = dict(energies=ws, nk=128, T=0.01, delta=1e-2)
    _, s_tri = conductivity.optical_conductivity(h, integration="triangle",
            **kw)
    _, s_q = conductivity.optical_conductivity(h, integration="qtci",
            tolerance=1e-7, **kw)
    scale = np.max(np.abs(s_tri[:,0,0]))
    assert np.max(np.abs(s_q-s_tri)) < 1e-4*scale


@pytest.mark.parametrize("interband", [True, False])
def test_qtci_keeps_a_small_fermi_pocket(interband):
    """Two small pockets at the Dirac points of doped graphene, of radius
    0.02 in reduced units and with T far below the energy spacing of a
    32x32 mesh. The occupations live only at the edge of the pockets, and
    the whole Drude weight, mu/(2 pi delta) for the two cones, comes from
    there, so an interpolation that looks for the Fermi surface can miss
    it."""
    mu, delta = 0.03, 0.01
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.shift_fermi(-mu)
    kw = dict(energies=[0., 0.05], nk=512, T=1e-3, delta=delta,
            interband=interband)
    _, s_tri = conductivity.optical_conductivity(h, integration="triangle",
            **kw)
    _, s_q = conductivity.optical_conductivity(h, integration="qtci", **kw)
    scale = np.max(np.abs(s_tri))
    assert np.max(np.abs(s_q-s_tri)) < 1e-3*scale
    # the mesh of spacing 1/512 resolves T to about 20 percent
    assert abs(s_q[0,0,0].real/(mu/(2*np.pi*delta))-1.) < 0.3


def _kernel_pair(h, nk, ws, T, delta):
    """The simplex sum of the same pair fields with the default kernel,
    which builds the sources once and sums them per frequency, and with
    the direct sum over simplices at every frequency"""
    from pyqula.conductivitytk import kubosimplex
    ks = kubo._kmesh(h, nk)
    es, vs, cellvol, scale = kubo._bands_and_velocities(h, ks)
    pairs, dE, W, comps, trans = kubosimplex.pair_fields(es, vs, T,
            1e-6*scale, True, True)
    pairs, dE, W = kubosimplex._prune(pairs, dE, W)
    args = (h.dimensionality, nk, pairs, dE, W, comps, trans, ws, delta,
            cellvol)
    return (kubosimplex._sigma_from_fields(*args),
            kubosimplex._sigma_from_fields(*args, kernel="simplices"))


def test_source_kernel_equals_the_sum_over_simplices():
    """The default kernel rewrites the sum over simplices as a sum over its
    sources (the vertex energies, and the close edges and simplices
    expanded around their middle), built once for all frequencies. It is
    the same integral of the same interpolant, so the two agree to
    rounding, not to a discretization error. The direct sum decides the
    Taylor branch per frequency and is exact to about 1e-13 of the largest
    entry; the source kernel cannot, and its divided differences over
    spreads just above delta lose up to 2e-11 of it here, which sets the
    tolerance. Checked on a gapped and on a spinful Chern insulator, where
    every band is a degenerate pair, at a broadening below and above the
    mesh spacing, and in 1D, where the simplices are segments."""
    ws = np.linspace(0., 7., 41)
    for h in [_gapped_honeycomb(), _haldane(has_spin=True)]:
        for delta in [1e-3, 3e-2]:
            s_new, s_old = _kernel_pair(h, 40, ws, 0.01, delta)
            scale = np.max(np.abs(s_old))
            assert np.max(np.abs(s_new-s_old)) < 1e-10*scale
    assert np.max(np.abs(s_old[:,0,1].real)) > 0.1*scale # Hall part compared
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.4*np.cos(np.pi*r[0]))
    for delta in [1e-3, 3e-2]:
        s_new, s_old = _kernel_pair(h, 300, ws, 0.01, delta)
        assert np.max(np.abs(s_new-s_old)) < 1e-10*np.max(np.abs(s_old))
