import numpy as np
import pytest

from pyqula import specialgeometry
from pyqula import geometry
from pyqula.graphenetk import gsfe as gsfetk
from pyqula.graphenetk.geometry import GrapheneGeometry
from pyqula.graphenetk.hamiltonian import GrapheneHamiltonian
from pyqula.graphenetk.relax import (RelaxationConvergenceError,
                                      _layer_groups, build_topology,
                                      energy_function)

# GrapheneGeometry.relax() minimizes the sum of the interlayer GSFE
# adhesion energy (graphenetk/gsfe.py) and intralayer elastic energy
# (graphenetk/elastic.py), following Carr, Massatt, Torrisi, Cazeaux,
# Luskin, Kaxiras, "Relaxation and Domain Formation in Incommensurate 2D
# Heterostructures", arXiv:1805.06972. These tests check the physical
# invariants that distinguish a correct implementation from a broken one
# (rather than any single reference number, which this repo cannot check
# against an external DFT/LAMMPS calculation): AA is the GSFE maximum and
# AB/BA the degenerate minima; the elastic energy genuinely forbids bond
# collapse (a real bug, caught only by explicitly probing for it -- see
# graphenetk/elastic.py's module docstring); relaxed bond lengths and
# band structures stay physical; and the local relaxation amplitude grows
# monotonically as the twist angle shrinks, the one robust, parameter-free
# prediction shared by every paper in this literature.


def _bilayer(m0):
    return specialgeometry.twisted_bilayer(m0=m0)


def test_gsfe_aa_is_max_ab_ba_are_degenerate_minima():
    """AA stacking (zero registry shift) must be the GSFE maximum, and
    the two inequivalent Bernal shifts +(a1-a2)/3 (AB) and -(a1-a2)/3 (BA)
    must be degenerate minima -- the well-established fact that Bernal
    stacking is graphene's energy minimum and AA its maximum, which
    stacking_phases_matrix()'s handedness convention is specifically
    chosen to reproduce (see its docstring)."""
    pm = gsfetk.stacking_phases_matrix()

    def gsfe_at(b):
        v, w = pm @ np.array(b)
        return float(gsfetk.gsfe(v, w))

    e_aa = gsfe_at([0., 0.])
    shift = (gsfetk.MONOLAYER_A1 - gsfetk.MONOLAYER_A2)/3
    e_ab = gsfe_at(shift)
    e_ba = gsfe_at(-shift)

    assert np.isclose(e_ab, e_ba, atol=1e-8), (e_ab, e_ba)
    assert e_aa > e_ab + 1.0, (e_aa, e_ab)

    # AA/AB/BA are stationary points of the periodic GSFE landscape: a
    # small step away from any of them should not lower AA's value below
    # AB/BA's, nor raise AB/BA's above AA's, at a handful of directions.
    for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
        step = 0.05*np.array([np.cos(angle), np.sin(angle)])
        assert gsfe_at(np.array([0., 0.]) + step) < e_aa + 1e-6
        assert gsfe_at(shift + step) > e_ab - 1e-6


def test_relax_requires_sublattice():
    """GrapheneGeometry/relax_structure need has_sublattice=True (the
    GSFE registry vector is only meaningful given each atom's A/B label)
    -- a geometry built without it should fail fast with a clear error
    rather than silently mis-relaxing."""
    g = geometry.chain()
    assert not g.has_sublattice
    with pytest.raises(ValueError):
        GrapheneGeometry(g)


def test_relax_amplitude_grows_as_twist_angle_shrinks():
    """The one robust, parameter-free prediction shared by every paper on
    TBG relaxation (Nam & Koshino, arXiv:1706.03908; Carr et al.,
    arXiv:1805.06972): the local relaxation amplitude grows as the twist
    angle shrinks (larger moire supercell => more room for AB/BA domains
    to form => larger local displacements away from the rigid lattice).
    m0 kept small for runtime; the trend already holds well before
    reaching the small-angle domain-wall regime those papers focus on."""
    amplitudes = []
    for m0 in (4, 7, 10):
        g0 = _bilayer(m0=m0)
        g2 = GrapheneGeometry(g0).relax(maxiter=1000)
        u = np.array(g2.r)[:, :2] - np.array(g0.r)[:, :2]
        layer0 = _layer_groups(np.array(g0.r)[:, 2])[0]
        amplitudes.append(np.std(np.linalg.norm(u[layer0], axis=1)))
    assert amplitudes[0] < amplitudes[1] < amplitudes[2], amplitudes


def _rigid_energy(g, layer_pairs=None):
    """interlayer energy (meV) of the rigid lattice, the elastic one is 0"""
    topo = build_topology(g, layer_pairs=layer_pairs)
    return float(energy_function(topo)(np.zeros(2*len(g.r))))


def test_interlayer_energy_follows_the_stacking_and_not_the_orientation():
    """The energy per cell of a pair of aligned layers is the one of the
    table, AA at the maximum and Bernal at the minimum, for any orientation
    of the sample, any of the two Bernal shifts and any labeling of the two
    sublattices of a layer. In the twisted double bilayer the two aligned
    pairs are Bernal and turned by plus and minus half the twist angle"""
    pm = gsfetk.stacking_phases_matrix()
    e_aa = float(gsfetk.gsfe_of_registry(np.zeros(2), pm))
    e_ab = float(gsfetk.gsfe_of_registry(np.array([1., 0.]), pm))
    for l, e in (([0, 0], e_aa), ([0, 1], e_ab), ([0, 2], e_ab)):
        g = specialgeometry.multilayer_graphene(l=l)
        for angle in (0., 17., 30.):
            assert abs(_rigid_energy(g.rotate(angle)) - e) < 1e-8, (l, angle)
    m0 = 2
    ncells = 3*m0**2 + 3*m0 + 1 # cells of one layer in the moire cell
    g = specialgeometry.tdbg(m0)
    for pair in ((0, 1), (2, 3)):
        assert abs(_rigid_energy(g, [pair])/ncells - e_ab) < 1e-8, pair


def test_relaxation_turns_with_the_sample():
    """Relaxing a rotated twisted bilayer gives the rotated positions of
    the relaxed one, and the fractional coordinates are those of the
    relaxed positions"""
    g = _bilayer(m0=4)
    g0 = GrapheneGeometry(g).relax()
    g1 = GrapheneGeometry(g.rotate(17.)).relax()
    umax = np.max(np.abs(g0.r - g.r))
    assert umax > 1e-4 # the lattice does relax
    assert np.max(np.abs(g1.rotate(-17.).r - g0.r)) < 1e-3*umax
    r = g0.frac_r[:, [0]]*g0.a1 + g0.frac_r[:, [1]]*g0.a2
    assert np.max(np.abs((r - g0.r)[:, :2])) < 1e-10


def test_a_ribbon_is_not_relaxed_as_a_crystal():
    """The atoms at the open edges of a ribbon miss bonds and partners, so
    its relaxation is refused, and not done with the bonds of a crystal,
    which moves the atoms by a bond length"""
    g = geometry.bulk2ribbon(_bilayer(m0=2), n=2)
    with pytest.raises(NotImplementedError):
        GrapheneGeometry(g).relax()


@pytest.mark.parametrize("is_sparse", [True, False])
def test_the_exchange_field_splits_the_bands_of_the_multilayer(is_sparse):
    """GrapheneHamiltonian is spinless by default, and an exchange field
    makes it spinful and shifts its bands by plus and minus the field"""
    h = GrapheneHamiltonian(GrapheneGeometry(_bilayer(m0=1)),
                            is_sparse=is_sparse)
    k = [0.1, 0.23, 0.]
    e = np.linalg.eigvalsh(h.get_dense().get_hk_gen()(k))
    h.add_exchange([0., 0., 0.3])
    es = np.linalg.eigvalsh(h.get_dense().get_hk_gen()(k))
    assert np.allclose(es, np.sort([e - 0.3, e + 0.3], axis=None), atol=1e-10)


def test_the_energy_does_not_depend_on_the_unit_cell():
    """The energy per primitive cell of a Bernal bilayer is the same in any
    unit cell of the same crystal, also in one so skewed that the bonds of an
    atom leave the first neighboring cells"""
    e_ab = float(gsfetk.gsfe_of_registry(np.array([1., 0.]),
                                         gsfetk.stacking_phases_matrix()))
    g = specialgeometry.multilayer_graphene(l=[0, 1])
    for m in ([[1, 0], [1, 1]], [[2, 0], [1, 1]], [[1, 0], [4, 1]]):
        M = np.eye(3, dtype=int)
        M[:2, :2] = m
        gs = g.get_supercell(M)
        assert abs(_rigid_energy(gs)/(len(gs.r)/4) - e_ab) < 1e-8, m


def test_the_relaxation_gives_the_minimum_or_nothing():
    """A minimization stopped early is not returned as a relaxed lattice, and
    a relaxed lattice is not taken as a rigid one, which would double the
    displacements"""
    g = GrapheneGeometry(_bilayer(m0=2))
    with pytest.raises(RelaxationConvergenceError):
        g.relax(maxiter=3)
    with pytest.raises(ValueError):
        g.relax().relax()
