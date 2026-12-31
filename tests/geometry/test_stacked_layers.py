"""A geometry made of stacked layers carries the data of all its sites.

The builders of a stack start from a copy of one layer. Its fractional
coordinates and its sublattice are those of one layer only, and the Berry
curvature in the atomic gauge and the sublattice imbalance read them site
by site. With one site per layer the wrong length is not even an error,
since numpy broadcasts it, and the Berry curvature is in the wrong gauge."""
import numpy as np
import pytest

from pyqula import (algebra, geometry, multilayers, specialgeometry,
                    specialhamiltonian, topology)


shift = np.array([0.3, 0.2, 1.0]) # of the second layer

stacks = {
    "bilayer_geometry": lambda g: multilayers.bilayer_geometry(
        g, mvl=shift, dz=shift[2]),
    "sum": lambda g: g + (g + shift),
    "apilate": lambda g: geometry.apilate(g, drs=[0.*shift, shift]),
    "multilayer": lambda g: specialgeometry.multilayer(
        g, l=[0, 1], dr=[0.3, 0.2, 0.], dz=[0., 0., 1.]),
}


@pytest.mark.parametrize("name", list(stacks))
def test_berry_density_of_a_stack_is_in_the_gauge_of_its_sites(name):
    """The energy-resolved Berry curvature of a triangular bilayer is the
    same when the fractional coordinates are computed from the positions
    just before"""
    def hopping(r1, r2):
        d = np.linalg.norm(r1 - r2)
        return np.exp(-1.5*(d - 1.)) if 1e-3 < d < 2.2 else 0.
    def density(refresh):
        g = stacks[name](geometry.triangular_lattice())
        h = g.get_hamiltonian(has_spin=False, tij=hopping)
        zm = np.mean(g.z)
        h.add_onsite(lambda r: 0.3*np.sign(r[2] - zm))
        if refresh: h.geometry.get_fractional()
        return topology.dOmega_dE(h, k=[0.13, 0.27, 0.], e=0.3, delta=0.2)
    d0 = density(True)
    assert abs(d0) > 1e-2 # not trivially equal
    assert abs(density(False) - d0) < 1e-8


@pytest.mark.parametrize("build", [multilayers.build_honeycomb_bilayer,
                                   multilayers.build_honeycomb_trilayer])
def test_sublattice_imbalance_of_a_stacked_supercell(build):
    """The energies of an AA stack with a sublattice imbalance at k are
    also energies of the stack of 2x2 cells, at 2k"""
    def energies(g, k):
        h = build(g.get_hamiltonian(has_spin=False), t=0.1, mvl=[0., 0.])
        h.add_sublattice_imbalance(0.3)
        return np.linalg.eigvalsh(h.get_hk_gen()(k))
    g = geometry.honeycomb_lattice()
    e1 = energies(g, [0.13, 0.27, 0.])
    e2 = energies(g.get_supercell(2), [0.26, 0.54, 0.])
    assert np.max(np.min(np.abs(e1[:, None] - e2[None, :]), axis=1)) < 1e-8


@pytest.mark.parametrize("build", [
    lambda d, ti: specialhamiltonian.multilayer_graphene(l=[0, 1], dz=d,
                                                         ti=ti),
    lambda d, ti: specialhamiltonian.multilayer_graphene(l=[0, 1], dl=d,
                                                         ti=ti, real=True),
    lambda d, ti: specialhamiltonian.tdbg(1, dl=d, ti=ti)])
@pytest.mark.parametrize("d", [1., 3.4, 6.])
def test_the_vertical_hopping_is_the_one_at_the_distance_of_the_layers(
        build, d):
    """Two atoms on top of each other in neighboring layers have the hopping
    ti at the distance given for the layers, whatever this distance is"""
    h = build(d, 0.15)
    z = h.geometry.r[:, 2]
    assert np.allclose(np.diff(np.unique(np.round(z, 6))), d)
    m = np.abs(algebra.todense(h.intra))
    between = np.abs(z[:, None] - z[None, :]) > 1e-3
    assert abs(np.max(m[between]) - 0.15) < 1e-8


@pytest.mark.parametrize("l", ["AC", "ABCA"])
def test_stacked_graphene_is_bipartite_and_keeps_its_valley(l):
    """Atoms on top of each other are in opposite sublattices in any
    stacking, so tau_z anticommutes with the hoppings and an imbalance m
    gives E = +-sqrt(E0^2+m^2) at every k. All the layers are translations
    of one another, so the states close to K have the valley of a single
    layer"""
    def energies(m, k):
        h = specialhamiltonian.multilayer_graphene(l=l, ti=0.2)
        h.add_sublattice_imbalance(m)
        return np.linalg.eigvalsh(h.get_hk_gen()(k))
    k = [1/3 + 0.01, 1/3, 0.]
    e0 = energies(0., k)
    e = np.sort(np.sign(e0)*np.sqrt(e0**2 + 0.1**2))
    assert np.allclose(energies(0.1, k), e, atol=1e-8)
    def valley(l):
        h = specialhamiltonian.multilayer_graphene(l=l, ti=0.2)
        v = np.linalg.eigh(h.get_hk_gen()(k))[1]
        op = h.get_operator("valley")
        return np.array([np.vdot(w, op(w, k=k)).real for w in v.T])
    assert np.max(np.abs(valley(l) - valley("A")[0])) < 1e-2


def test_a_stack_of_kagome_layers_keeps_the_frustrated_order():
    """The field of the 120-degree order follows the three sublattices, and
    two kagome layers on top of each other without a coupling have the bands
    of one layer twice"""
    def energies(l):
        g = specialgeometry.multilayer(geometry.kagome_lattice(), l=l,
                                       dz=[0., 0., 3.])
        h = g.get_hamiltonian()
        h.add_antiferromagnetism(0.4)
        return np.linalg.eigvalsh(h.get_hk_gen()([0.13, 0.21, 0.]))
    assert np.allclose(energies("AA"), np.repeat(energies("A"), 2), atol=1e-10)
