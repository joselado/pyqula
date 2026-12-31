"""h.get_anomalous_hall_conductivity, the Fermi-sea integral of the Kubo
Berry curvature, with the triangle and the uniform integration.

The invariants: in a gap the result is the Chern number and the two
integrations are the same number (a fully occupied triangle gives the
uniform weights); in a metal the triangle on a coarse mesh agrees with a
converged dense uniform mesh and converges as 1/nk^2; the result is odd
under time reversal; and it is the antisymmetric part of the Kubo
conductivity of conductivity.py at zero frequency, in that module's units.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity


def _haldane(t2=0.1, imbalance=0.2):
    """Spinless Haldane model with a staggered onsite, C=1 at half filling,
    gap from -0.25 to 0.25, a metal at fermi=0.5"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(t2)
    h.add_sublattice_imbalance(imbalance)
    return h


def test_insulator_gives_the_chern_number():
    """In the gap both integrations give the Chern number, and they are
    the same number, since every triangle is fully occupied or empty"""
    h = _haldane()
    tri = h.get_anomalous_hall_conductivity(nk=48)
    grid = h.get_anomalous_hall_conductivity(nk=48, integration="grid")
    chern = h.get_chern(nk=40, write=False)
    assert abs(chern-1.) < 1e-9
    assert abs(tri-chern) < 1e-4, (tri, chern)
    assert abs(tri-grid) < 1e-12, (tri, grid)


def test_metal_is_the_zero_frequency_kubo_hall_conductivity():
    """The grid sum is the antisymmetric part of the Kubo-Greenwood sigma_xy
    of conductivity.py at omega=0, in units of e^2/h instead of e^2/hbar
    and with the opposite sign (sigma_xy 2 pi = -C there)"""
    h = _haldane()
    T = 0.05
    ahc = h.get_anomalous_hall_conductivity(nk=40, fermi=0.5, T=T,
                                            integration="grid")
    h2 = h.copy()
    h2.shift_fermi(-0.5)
    (_, s) = conductivity.optical_conductivity(h2, energies=np.array([0.]),
                                               nk=40, T=T, delta=1e-7)
    sxy = (s[0, 0, 1]-s[0, 1, 0]).real/2.
    assert abs(ahc+2.*np.pi*sxy) < 1e-6, (ahc, -2.*np.pi*sxy)


def test_refuses_a_nambu_hamiltonian():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.setup_nambu_spinor()
    with pytest.raises(NotImplementedError, match="Nambu"):
        h.get_anomalous_hall_conductivity(nk=8)


def test_supercell_of_a_metal_gives_the_primitive_cell():
    """The folded bands of a 3x3 cell cross at the Fermi level, and they
    are followed through the crossings, so on the same k-points the cell
    gives the Hall conductivity of the primitive one"""
    h = _haldane()
    one = h.get_anomalous_hall_conductivity(nk=12, fermi=-0.8)
    nine = h.get_supercell(3).get_anomalous_hall_conductivity(nk=4,
                                                              fermi=-0.8)
    assert abs(one) > 0.1
    assert abs(one-nine) < 1e-8, (one, nine)


def test_small_mass_at_a_dirac_point_on_the_mesh():
    """A Haldane mass m gives the Dirac points of the mesh the curvature
    1/m^2 in a region of size m/v. In a metal the Hall conductivity is linear
    in m, also when the Fermi level cuts the triangles around these points"""
    out = [_haldane(m, 0.).get_anomalous_hall_conductivity(nk=12, fermi=0.3)/m
           for m in (1e-6, 1e-4, 1e-2)]
    ref = _haldane(1e-2, 0.).get_anomalous_hall_conductivity(nk=101,
                                                             fermi=0.3)/1e-2
    assert abs(out[1]/out[0]-1.) < 1e-2, out
    assert np.max(np.abs(np.array(out)/ref-1.)) < 0.5, (out, ref)


def test_a_tilted_layer_has_the_hall_conductivity_of_the_flat_one():
    """The current flows in the plane of the layer, so a rotation of the
    crystal in space changes nothing, for an insulator and for a metal of two
    layers whose bands have a velocity across them"""
    from pyqula import multilayers
    g = multilayers.bilayer_geometry(geometry.honeycomb_lattice())
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_onsite(lambda r: 0.3*np.sign(r[2]))
    tilted = h.copy()
    (c, s) = (np.cos(1.), np.sin(1.))
    R = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    gt = tilted.geometry
    gt.r = gt.r@R.T
    (gt.a1, gt.a2, gt.a3) = [R@a for a in (gt.a1, gt.a2, gt.a3)]
    gt.r2xyz()
    kw = dict(nk=12, fermi=[0., 0.8])
    out = h.get_anomalous_hall_conductivity(**kw)
    assert np.min(np.abs(out)) > 0.1
    assert np.allclose(tilted.get_anomalous_hall_conductivity(**kw), out,
                       atol=1e-8)


def test_the_default_mesh_of_a_metal_reaches_its_hall_conductivity():
    """One site per cell, so the Berry curvature of get_chern and the one of
    the Hall conductivity are the same, and the triangles are converged"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0., 0., 0.3])
    h.add_onsite(3.9)
    ref = h.get_anomalous_hall_conductivity(nk=60)
    assert abs(h.get_chern(write=False)/ref-1.) < 0.03, ref
