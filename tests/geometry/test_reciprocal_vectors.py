"""The reciprocal vectors of the built-in lattices, and the routines that
build a wave vector commensurate with the lattice.

Several factories never refreshed g.b1, g.b2, g.b3 after setting their
lattice vectors, so the Lieb lattice kept b1=[1,0,0] and b2=[0,1,0] for
a cell of side 2. The QPI q-mesh and the commensurate potential read
these vectors, so the mesh was not commensurate with the supercell and the
potential of the Lieb lattice was constant on the sites (NaN after its
amplitude was normalized). The package convention is a_i.b_j = delta_ij
(geometry.get_reciprocal), with the 2*pi in the Bloch phase.
"""
import inspect

import numpy as np
import pytest

from pyqula import geometry
from pyqula import potentials
from pyqula.geometrytk import lattices
from pyqula.qpitk.fourier import commensurate_qmesh


# get_geometry is a lookup, dimer and sierpinski are finite clusters
not_lattices = {"get_geometry", "dimer", "sierpinski"}


def factories():
    """every factory of lattices.py with its default arguments, and the
    ribbons that need a width"""
    out = {}
    for name, f in inspect.getmembers(lattices, inspect.isfunction):
        if f.__module__ != lattices.__name__ or name.startswith("_"):
            continue
        required = [p for p in inspect.signature(f).parameters.values()
                    if p.default is p.empty]
        if not required and name not in not_lattices:
            out[name] = f
    for name in ("square_ribbon", "bisquare_ribbon", "square_zigzag_ribbon",
                 "square_tetramer_ribbon", "triangular_ribbon", "lieb_ribbon"):
        out[name+"(2)"] = (lambda f: (lambda: f(2)))(getattr(lattices, name))
    return out


@pytest.mark.parametrize("name", sorted(factories()))
def test_reciprocal_vectors_are_dual_to_the_lattice_vectors(name):
    """a_i.b_j = delta_ij for the periodic directions of every lattice"""
    g = factories()[name]()
    d = g.dimensionality
    a = np.array([g.a1, g.a2, g.a3], dtype=float)[:d]
    b = np.array([g.b1, g.b2, g.b3], dtype=float)[:d]
    assert np.max(np.abs(a @ b.T - np.eye(d))) < 1e-12


def stale(g):
    """the same geometry with the default reciprocal vectors of Geometry,
    which are wrong for a cell of side 2"""
    g = g.copy()
    g.b1, g.b2, g.b3 = np.eye(3)
    return g


def test_qpi_mesh_is_commensurate_with_the_supercell():
    """Every q of the mesh for an n x n supercell has q.(n a_i)/2pi integer,
    and the mesh holds n^2 points that differ modulo the reciprocal
    lattice, whatever the stored b1, b2 are"""
    n = 4
    g = stale(geometry.lieb_lattice())
    q = commensurate_qmesh(g, n)
    a = np.array([g.a1, g.a2], dtype=float)
    m = n*(q @ a.T)/(2.*np.pi) # integers m_i
    assert np.max(np.abs(m - np.round(m))) < 1e-10
    classes = {tuple(int(x) % n for x in np.round(mi)) for mi in m}
    assert len(classes) == n*n


def test_commensurate_potential_is_periodic():
    """On the Lieb lattice of side 2 the C4 potential of wave vector b1,
    centered at r0=(1/2,1/2), is (cos(pi x)+cos(pi y))/2 = -1, 0, 1 on
    the three sites, so [-1/2, 0, 1/2] after the amplitude 1 and the
    average 0, and it is periodic under a1 and a2, whatever the stored
    b1, b2 are"""
    g = stale(geometry.lieb_lattice())
    f = potentials.commensurate_potential(g, r0=np.array([0.5, 0.5, 0.]))
    v = np.array([f(r) for r in g.r])
    assert np.max(np.abs(v - np.array([-0.5, 0., 0.5]))) < 1e-12
    for a in (g.a1, g.a2):
        va = np.array([f(r + a) for r in g.r])
        assert np.max(np.abs(va - v)) < 1e-12


def test_commensurate_potential_refuses_a_wrong_one():
    """Two cases that once gave a number with no meaning. With the default
    r0 the C4 harmonic of the Lieb lattice vanishes on all three sites, and
    the rescaling to amplitude 1 turned rounding into a potential. On the
    rectangular kagome cell, |a1| != |a2|, the wave vector b1 rotated by 90
    degrees is not a reciprocal vector, so a C4 potential is not periodic"""
    import pytest
    with pytest.raises(ValueError):
        potentials.commensurate_potential(geometry.lieb_lattice())
    with pytest.raises(ValueError):
        potentials.commensurate_potential(geometry.rectangular_kagome_lattice(),
                                          n=4)
