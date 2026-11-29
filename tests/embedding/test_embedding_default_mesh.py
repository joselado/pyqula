"""The default bulk Green's function of a 2d embedding is converged at a
small broadening. It used to sum over a fixed mesh of nk=100 points along
the first lattice vector, which on a square metal was 11% off at
delta=1e-2 and 59% at 1e-3 (bug_audit_9.md #78). The default gf_mode of a
2d crystal is the adaptive integral now, and a mode that sums over a mesh
takes by default nk = 8/delta points, at least 100. An nk given by the
caller is used as it is. The contour of the density matrix, at complex
energies, takes a mesh tied to the distance to the real axis, from 20 to
50 points, in the default mode."""
import functools

import numpy as np
import pytest

from pyqula import geometry
from pyqula import embedding
from pyqula.greentk.selfenergy import bloch_selfenergy

ENERGY = 1.0 # inside the band of the square lattice, away from E=0


def _metal():
    return geometry.square_lattice().get_hamiltonian(has_spin=False)


@functools.lru_cache(maxsize=None)
def _cached_reference(delta):
    return bloch_selfenergy(_metal(), energy=ENERGY, delta=delta,
                            mode="adaptive", error=1e-6)[0]


def _reference(h, delta):
    """The local Green's function of the square metal, integrated to 1e-6,
    a thousand times below the tolerance of the checks"""
    return _cached_reference(delta)


def _error(g, ref):
    return np.max(np.abs(g-ref))/np.max(np.abs(ref))


def test_the_default_modes():
    assert embedding.Embedding(_metal()).gf_mode == "adaptive"
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    assert embedding.Embedding(h1).gf_mode == "renormalization"
    h3 = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    assert embedding.Embedding(h3).gf_mode == "triangle"


@pytest.mark.parametrize("delta", [1e-2, 1e-3])
def test_the_default_green_function_of_a_2d_metal_is_converged(delta):
    """The pristine embedding is the local Green's function of the crystal,
    so with the default settings it agrees with the converged integral to
    1e-3, where the old fixed mesh does not"""
    h = _metal()
    ref = _reference(h, delta)
    g = embedding.Embedding(h).get_gf(energy=ENERGY, delta=delta)
    assert _error(g, ref) < 1e-3
    old = bloch_selfenergy(h, energy=ENERGY, delta=delta,
                           mode="renormalization", nk=100)[0]
    assert _error(old, ref) > 1e-2 # the old default, so the check can fail


def test_the_default_mesh_is_tied_to_delta():
    """With gf_mode="renormalization" the default nk resolves delta"""
    h = _metal()
    eb = embedding.Embedding(h)
    eb.gf_mode = "renormalization"
    assert embedding.resolve_nk(eb, None, energy=ENERGY, delta=1e-2) == 800
    assert embedding.resolve_nk(eb, None, energy=ENERGY, delta=0.2) == 100
    g = eb.get_gf(energy=ENERGY, delta=1e-2)
    assert _error(g, _reference(h, 1e-2)) < 1e-3


def test_the_mesh_follows_the_distance_to_the_real_axis():
    """On the contour of the density matrix the energy is complex and delta
    may be negative: the mesh resolves the distance to the real axis"""
    eb = embedding.Embedding(_metal())
    eb.gf_mode = "renormalization"
    assert embedding.resolve_nk(eb, None, energy=0.3, delta=-1e-2) == 800
    assert embedding.resolve_nk(eb, None, energy=0.3-0.04j,
                                delta=-1e-2) == 160
    assert embedding.resolve_nk(eb, None, energy=0.3-0.5j,
                                delta=-1e-2) == 100
    with pytest.raises(ValueError, match="nk="):
        embedding.resolve_nk(eb, None, energy=0.3, delta=0.)


def test_an_explicit_nk_is_used_as_it_is():
    h = _metal()
    eb = embedding.Embedding(h)
    eb.gf_mode = "renormalization"
    assert embedding.resolve_nk(eb, 37, energy=ENERGY, delta=1e-3) == 37
    g = eb.get_gf(energy=ENERGY, delta=1e-2, nk=50)
    ref = bloch_selfenergy(h, energy=ENERGY, delta=1e-2,
                           mode="renormalization", nk=50)[0]
    assert np.max(np.abs(g-ref)) < 1e-12
    default = eb.get_gf(energy=ENERGY, delta=1e-2)
    assert np.max(np.abs(g-default)) > 1e-2 # nk=50 is far from converged


def test_the_mesh_is_not_read_where_nothing_sums_over_one():
    """The adaptive integral, the decimation of 1d and the tetrahedra of 3d
    do not take the mesh tied to delta, so delta=0 does not raise there"""
    eb = embedding.Embedding(_metal())
    assert embedding.resolve_nk(eb, None, energy=0.3, delta=0.) == 100
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    eb1 = embedding.Embedding(h1)
    assert embedding.resolve_nk(eb1, None, energy=0.3, delta=1e-3) == 100
    h3 = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    eb3 = embedding.Embedding(h3)
    assert embedding.resolve_nk(eb3, None, energy=0.3, delta=1e-3) == 100


def test_the_central_cell_of_a_supercell_is_the_local_green_function():
    """With nsuper>1 the default route integrates the supercell adaptively
    too, so its central block is converged as the nsuper=1 one is"""
    h = _metal()
    delta = 1e-2
    g = embedding.Embedding(h).get_gf(energy=ENERGY, delta=delta, nsuper=3)
    assert abs(g[4, 4] - _reference(h, delta)[0, 0]) < 1e-3*abs(g[4, 4])


def _honeycomb_with_a_defect():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hv = h.copy()
    hv.add_onsite(lambda r: 0.7 if np.sum(np.abs(r-h.geometry.r[0])) < 1e-6
                  else 0.)
    return embedding.Embedding(h, m=hv.intra)


def test_the_contour_mesh_is_bounded():
    """The contour of the density matrix reaches the real axis at its end,
    eta=|delta|; the mesh there is capped, and far from the axis it takes
    the floor"""
    assert embedding.contour_mesh(0., 1e-6) == embedding.nk_contour_cap
    assert embedding.contour_mesh(0., -1e-6) == embedding.nk_contour_cap
    assert embedding.contour_mesh(-5.+5j, 1e-2) == embedding.nk_contour_floor
    assert embedding.contour_mesh(-0.1-0.25j, -1e-2) == 31 # 8/0.26


def test_the_density_matrix_of_the_contour_mesh_is_the_adaptive_one():
    """The contour of the density matrix of a 2d embedding takes a mesh tied
    to the distance of each point to the real axis, where the real-axis
    Green's function stays adaptive; the two agree to the tolerance of the
    contour, 1e-4"""
    from pyqula.embeddingtk.embedded import get_dm
    eb = _honeycomb_with_a_defect()
    assert embedding.contour_source(eb) is not eb
    dm = np.array(eb.get_density_matrix(delta=0.05))
    ref = np.array(get_dm(eb, delta=0.05)) # the adaptive one of eb
    assert np.max(np.abs(dm-ref)) < 1e-4
    assert abs(dm[0, 0]-dm[1, 1]) > 1e-2 # the defect is seen
    # the mean-field loops pass an nk, which the default mode does not read
    again = np.array(eb.get_density_matrix(delta=0.05, nk=3))
    assert np.max(np.abs(again-dm)) == 0.


def test_the_contour_honours_the_mesh_of_an_explicit_mode():
    """With gf_mode="renormalization" the density matrix is integrated on
    the nk of the caller, as before"""
    from pyqula.embeddingtk.embedded import get_dm
    eb = _honeycomb_with_a_defect()
    eb.gf_mode = "renormalization"
    assert embedding.contour_source(eb) is eb
    dm = np.array(eb.get_density_matrix(nk=20))
    assert np.max(np.abs(dm-np.array(get_dm(eb, nk=20)))) == 0.
