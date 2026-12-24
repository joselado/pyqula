"""A k-mesh with a different number of points in each direction. Three
exact oracles check it with no reference number: the same crystal written
with its lattice vectors exchanged, at the exchanged nk; the explicit sum
over the points of the mesh; and a mesh one point thick, which is a crystal
of one dimension less."""
import numpy as np
import pytest

from pyqula import geometry, islands, klist
from pyqula.bsetk.interaction import density_interaction
from pyqula.greentk.selfenergy import bloch_selfenergy
from pyqula.multihopping import MultiHopping

ES = np.array([-0.7, 0.2, 0.9])


def _terms(h):
    """Haldane, Rashba, a tilted exchange and a staggered onsite energy"""
    h.add_haldane(0.11)
    h.add_rashba(0.23)
    h.add_exchange([0.31, -0.17, 0.4])
    h.add_sublattice_imbalance(0.3)
    return h


def _exchanged(g):
    """The same crystal with a1 and a2 exchanged"""
    g = g.copy()
    g.a1, g.a2 = g.a2.copy(), g.a1.copy()
    g.get_fractional()
    return g


def _pair():
    g = geometry.honeycomb_lattice()
    return _terms(g.get_hamiltonian()), _terms(_exchanged(g).get_hamiltonian())


OBSERVABLES = {
    "dos": lambda h, nk, q, i: h.get_dos(energies=ES, delta=0.2, nk=nk,
        integration=i, write=False)[1],
    "ldos": lambda h, nk, q, i: h.get_ldos(e=0.2, delta=0.2, nk=nk,
        integration=i, nrep=1, write=False)[2],
    "optical": lambda h, nk, q, i: h.get_optical_conductivity(energies=ES,
        delta=0.3, T=0.1, nk=nk, integration=i)[1],
    "shg": lambda h, nk, q, i: h.get_shg_conductivity(energies=ES, delta=0.4,
        T=0.1, nk=nk, integration=i, components="xxx")[1],
    "chi": lambda h, nk, q, i: h.get_chi(energies=ES, q=q, delta=0.3, T=0.1,
        nk=nk, integration=i)[1],
}


@pytest.mark.parametrize("name", list(OBSERVABLES))
def test_the_triangle_mesh_with_two_different_numbers(name):
    """The triangles are the same ones for the exchanged lattice vectors, and
    the result is the one of a dense square grid. chi at a q that is on the
    exchanged meshes, so the shared bands at k+q are checked too"""
    f = OBSERVABLES[name]
    h, hx = _pair()
    a = np.array(f(h, [18, 24], [1/6., 1/8., 0.], "triangle"))
    b = np.array(f(hx, [24, 18], [1/8., 1/6., 0.], "triangle"))
    scale = np.max(np.abs(a))
    assert np.max(np.abs(a - b)) < 1e-9*scale
    d = np.array(f(h, 72, [1/6., 1/8., 0.], "grid"))
    assert np.max(np.abs(a - d)) < 0.06*scale


def _crystal3d(perm):
    """A 3D crystal of two sites with three different directions, its lattice
    vectors taken in the order perm"""
    g = geometry.cubic_lattice()
    vecs = [np.array(v) for v in [[1., 0., 0.], [0.2, 1.1, 0.],
                                  [0.1, 0.3, 1.25]]]
    g.a1, g.a2, g.a3 = [vecs[p] for p in perm]
    g.get_fractional()
    def tij(r1, r2):
        d = r2 - r1
        r = np.linalg.norm(d)
        if not 0.5 < r < 1.7: return 0.
        return np.exp(1. - r)*np.exp(0.4j*d[0] - 0.3j*d[2])
    return g.get_hamiltonian(tij=tij, has_spin=False)


def test_the_tetrahedra_of_three_different_numbers():
    h, hx = _crystal3d((0, 1, 2)), _crystal3d((1, 2, 0))
    kw = dict(delta=0.4, integration="triangle", energies=ES)
    a = h.get_dos(nk=[12, 16, 14], write=False, **kw)[1]
    b = hx.get_dos(nk=[16, 14, 12], write=False, **kw)[1]
    assert np.max(np.abs(a - b)) < 1e-10*np.max(a)
    d = h.get_dos(nk=24, write=False, **dict(kw, integration="grid"))[1]
    assert np.max(np.abs(a - d)) < 0.03*np.max(d)
    a = h.get_chi(q=[0.25, 1/6., 0.1], nk=[4, 6, 5], T=0.1, **kw)[1]
    b = hx.get_chi(q=[1/6., 0.1, 0.25], nk=[6, 5, 4], T=0.1, **kw)[1]
    assert np.max(np.abs(a - b)) < 1e-9*np.max(np.abs(a))


def test_a_mesh_one_point_thick_is_the_crystal_with_one_dimension_less():
    """With nk=[n,1] only k2=0 is taken, where the hoppings along a2 add up
    in the cell. The triangles are flat, and their sum is the one over the
    segments of the 1D crystal"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_rashba(0.23)
    h.add_exchange([0.31, -0.17, 0.4])
    h1 = geometry.chain().get_hamiltonian()
    m = {}
    for (d, t) in h.get_multihopping().get_dict().items():
        m[(d[0], 0, 0)] = m.get((d[0], 0, 0), 0.) + np.array(t)
    h1.set_multihopping(MultiHopping(m))
    k = 0.137
    assert np.allclose(h.get_hk_gen()([k, 0., 0.]), h1.get_hk_gen()([k, 0., 0.]))
    kw = dict(energies=ES, delta=0.1, integration="triangle")
    a = h.get_dos(nk=[16, 1], write=False, **kw)[1]
    b = h1.get_dos(nk=16, write=False, **kw)[1]
    assert np.max(np.abs(a - b)) < 1e-10*np.max(b)
    a = h.get_chi(q=[0.13, 0., 0.], nk=[16, 1], T=0.1, **kw)[1]
    b = h1.get_chi(q=[0.13, 0., 0.], nk=16, T=0.1, **kw)[1]
    assert np.max(np.abs(a - b)) < 1e-9*np.max(np.abs(b))


def test_the_greens_function_is_the_sum_over_the_mesh():
    h, hx = _pair()
    hk = h.get_hk_gen()
    z = (0.2 + 0.1j)*np.identity(4)
    g = np.mean([np.linalg.inv(z - hk([i/6., j/10., 0.]))
                 for i in range(6) for j in range(10)], axis=0)
    kw = dict(nk=[6, 10], energy=0.2, delta=0.1, mode="full")
    assert np.max(np.abs(bloch_selfenergy(h, **kw)[0] - g)) < 1e-10
    assert np.max(np.abs(h.get_gf(**kw) - g)) < 1e-10
    # the same mesh, with the chains along a2 summed in closed form
    c = h.get_gf(energy=0.2, delta=0.1, nk=[30, 1], mode="renormalization")
    d = h.get_gf(energy=0.2, delta=0.1, nk=[30, 400], mode="full")
    assert np.max(np.abs(np.array(c) - np.array(d))) < 1e-6


def test_the_mean_field_and_its_readouts_on_a_rectangular_triangle_mesh():
    """The loop and the readout of the charge use the same triangles, and
    the exchanged lattice vectors give the same state"""
    def scf(g, nk):
        h = g.get_hamiltonian()
        h.add_rashba(0.2)
        h.add_exchange([0.1, 0., 0.2])
        return h.get_mean_field_hamiltonian(U=2., filling=0.3, mf="ferro",
                T=0.05, tol=1e-8, nk=nk, integration="triangle")
    g = geometry.honeycomb_lattice()
    a, b = scf(g, [6, 10]), scf(_exchanged(g), [10, 6])
    assert abs(a.get_filling() - 0.3) < 1e-5
    ka, kb = [0.12, 0.31, 0.], [0.31, 0.12, 0.]
    assert np.allclose(np.linalg.eigvalsh(a.get_hk_gen()(ka)),
                       np.linalg.eigvalsh(b.get_hk_gen()(kb)), atol=1e-5)


def test_the_wannier_band_of_a_rectangular_mesh():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.9)
    w = h.get_wannier_hamiltonian(bands=[0, 0], nk=[8, 12])
    hk, wk = h.get_hk_gen(), w.get_hk_gen()
    for k in klist.kmesh(2, nk=[8, 12]):
        assert abs(np.linalg.eigvalsh(hk(k))[0]
                   - np.linalg.eigvalsh(wk(k))[0]) < 1e-6


def test_the_excitonic_second_harmonic_on_a_rectangular_mesh():
    """The position operator of the pairs is built on the bond vectors of
    the supercell of the mesh, 6 x 9 cells here. The result is the one of
    the exchanged lattice vectors, and of any gauge of the eigenvectors"""
    def shg(g, nk, **kw):
        h = g.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(1.)
        h.add_haldane(0.05)
        W = density_interaction(h, Vr=lambda r1, r2:
                0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25))
        return h.get_excitonic_shg_conductivity(V=W, energies=[0.3, 0.9],
                nk=nk, delta=0.1, components="xxx", **kw)[1]
    g = geometry.honeycomb_lattice()
    a = shg(g, [6, 9])
    assert np.max(np.abs(a)) > 1e-3
    for b in (shg(_exchanged(g), [9, 6]), shg(g, [6, 9], gauge="phase")):
        assert np.allclose(a, b, atol=1e-9*np.max(np.abs(a)))


def test_the_magnon_thermal_hall_conductivity_on_a_rectangular_mesh():
    """The relative cell of the electron and the hole lives on the 4 x 6
    torus of the k-mesh"""
    def kappa(g, nk):
        h = g.get_hamiltonian()
        h.add_kane_mele(0.15)
        h.add_zeeman([0., 0., 3.])
        h = h.get_mean_field_hamiltonian(U=8., filling=0.5, mf="ferro", nk=nk,
                tol=1e-9)
        return h.get_magnon_thermal_hall(T=3., nq=4)
    g = geometry.honeycomb_lattice()
    a, b = kappa(g, [4, 6]), kappa(_exchanged(g), [6, 4])
    assert abs(a) > 1e-6
    assert abs(a - b) < 1e-6*abs(a)


@pytest.mark.parametrize("loss", [0., 0.1])
def test_the_levels_of_an_island_have_the_width_that_nk_sets(loss):
    """A finite system has no k-mesh, and nk only sets the default width
    5/nk of its levels. The reference is the sum over the poles of the
    resolvent, complex ones when half of the island is lossy"""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=3)
    h = _terms(g.get_hamiltonian(non_hermitian=loss > 0.))
    if loss: h.add_onsite(lambda r: -1j*loss*(r[0] > 0.))
    e = np.linalg.eigvals(h.intra)
    ref = [-np.sum(1./(w + 0.25j - e)).imag/np.pi for w in ES]
    kw = dict(biorthogonal=True) if loss else {}
    out = h.get_dos(energies=ES, nk=[20], write=False, **kw)[1]
    assert np.max(np.abs(out - ref)) < 1e-9*np.max(ref)
