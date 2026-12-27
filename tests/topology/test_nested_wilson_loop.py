"""The nested Wilson loop: the polarization of a sector of Wannier bands and
the quadrupole moment (topologytk/nestedwilson.py).

The Benalcazar-Bernevig-Hughes model is specialhamiltonian.square_2OTI,
four orbitals with pi flux, intracell hopping 1-delta and intercell 1+delta,
which is a quadrupole insulator for delta > 0. The mirrors quantize every
sector polarization to 0 or 1/2 there, so those values only say that the
answer is right up to a sign and an offset; the sign and the offset are
fixed by an atomic limit, whose sector polarizations are the orbital
positions, and by a model without mirrors, whose non-quantized values are
compared with an independent implementation. The nested loop over all the
occupied states is the ordinary Wilson loop, which the existing
wannier_centers computes by another route."""
import numpy as np
import pytest

from pyqula import algebra
from pyqula import specialhamiltonian
from pyqula import topology
from pyqula.multihopping import MultiHopping


def _distance(a, b):
    """Distance between two polarizations defined modulo 1"""
    return abs((a - b + 0.5) % 1. - 0.5)


def _mirror_broken():
    """The quadrupole insulator with onsite energies and intracell hoppings
    that break both mirrors, so that no polarization is quantized"""
    h = specialhamiltonian.square_2OTI(delta=0.3)
    p = np.zeros((4, 4), dtype=complex)
    p[0, 1] = 0.1 + 0.05j
    p[2, 3] = -0.08j
    p[0, 3] = 0.07
    p[1, 2] = 0.04 - 0.03j
    h.intra = h.intra + p + p.conj().T + np.diag([0.2, -0.1, 0.05, -0.15])
    return h


@pytest.mark.parametrize("delta", [0.3])
@pytest.mark.parametrize("nk", [20])
def test_quadrupole_phase(delta, nk):
    h = specialhamiltonian.square_2OTI(delta=delta)
    for loop in (0, 1):
        for sector in ("+", "-"):
            p = h.get_wannier_sector_polarization(loop=loop, sector=sector,
                    nk=nk)
            assert abs(p - 0.5) < 1e-8
    assert abs(h.get_quadrupole_moment(nk=nk) - 0.5) < 1e-8


def test_matches_an_independent_implementation():
    """Without mirrors the sector polarizations are not quantized. The
    reference values are from nestedWilsonLib (github.com/kuansenlin/
    nested_and_spin_resolved_Wilson_loop, GPL-3, on PythTB 1.7.2) for the
    same model, orbitals at the origin and a 41x41 grid, with the nested
    phase averaged over the 40 base points along the loop; it agreed with
    this implementation to 9e-6 at every base point, the difference being
    that its links are not made unitary"""
    h = _mirror_broken()
    reference = {(0, "+"): 0.4977461058959559, (0, "-"): 0.4723004688699173,
                 (1, "+"): 0.5058689660326733, (1, "-"): 0.481525502229466}
    for ((loop, sector), p0) in reference.items():
        p = topology.wannier_sector_polarization(h, loop=loop, sector=sector,
                nk=40)
        assert _distance(p, p0) < 1e-4


def test_the_transition_has_no_quadrupole_moment():
    """At delta=0 the bulk gap closes, between the points of one of the two
    meshes, and the quadrupole moment came out as 0"""
    h = specialhamiltonian.square_2OTI(delta=0.)
    for nk in (20, 21):
        with pytest.raises(ValueError): h.get_quadrupole_moment(nk=nk)


def test_closing_of_the_wannier_gap_raises():
    """At delta=-1 the plaquettes decouple: the bulk gap stays open, but
    every Wannier center sits at 0, so the two sectors cannot be told apart"""
    h = specialhamiltonian.square_2OTI(delta=-1.)
    assert topology.wannier_gap(h, nk=16) < 1e-12
    with pytest.raises(ValueError, match="Wannier"):
        topology.wannier_sector_polarization(h, nk=16)
    with pytest.raises(ValueError, match="Wannier"):
        topology.quadrupole_moment(h, nk=16)


def _dimerized(gx, lx, gy, ly):
    """Hoppings of the pi-flux model with its own intracell (g) and
    intercell (l) hopping along each direction"""
    h = specialhamiltonian.square_2OTI(delta=0.)
    r = h.geometry.r
    dx = np.abs(r[:, None, 0] - r[None, :, 0]) # 1 on a bond along x
    out = {}
    for (n, m) in h.get_multihopping().get_dict().items():
        m = np.array(algebra.todense(m), dtype=complex)
        if n == (0, 0, 0):
            out[n] = m*np.where(dx > 0.5, gx, gy)
        else:
            out[n] = m*(lx if n[0] != 0 else ly)
    return out


def test_quadrupole_of_two_decoupled_spins():
    """Spin up is a quadrupole insulator and spin down a trivial one,
    dimerized between the cells along y only. The moment of the two is 1/2
    and they have one zero mode per corner, which the multipole chiral
    number counts, while the product of the summed sector polarizations is
    0: with two bands per sector the formula is refused"""
    up = _dimerized(0.3, 1., 0.3, 1.)
    down = _dimerized(1., 0.3, 0.3, 1.)
    qs, L = [], 6
    for m in (up, down):
        h = specialhamiltonian.square_2OTI(delta=0.)
        h.set_multihopping(MultiHopping(m))
        qs.append(h.get_quadrupole_moment(nk=20))
    assert np.allclose(qs, [0.5, 0.], atol=1e-8)
    h.turn_spinful()
    h.set_multihopping(MultiHopping({n: np.kron(up[n], np.diag([1., 0.]))
            + np.kron(down[n], np.diag([0., 1.])) for n in up}))
    hs = h.get_supercell((L, L))
    r = hs.geometry.r - hs.geometry.r[0]
    S = np.diag(np.repeat((-1.)**np.round(r[:, 0] + r[:, 1]), 2))
    N = hs.get_multipole_chiral_number(cells=(L, L), chiral=S)
    assert abs(N - 1.) < 1e-6 # q_xy = N/2 modulo 1
    with pytest.raises(ValueError, match="two occupied bands"):
        h.get_quadrupole_moment(nk=20)


def test_atomic_gauge_gives_the_position_of_the_strong_bond():
    """With the orbitals at their positions the electrons of each sector sit
    in the middle of the strong bonds: 3/4 of the cell for the bond between
    two cells (delta>0) and 1/4 for the one inside the cell, for both
    sectors and both directions of the loop"""
    for (delta, x) in ((0.3, 0.75), (-0.3, 0.25)):
        h = specialhamiltonian.square_2OTI(delta=delta)
        for loop in (0, 1):
            for sector in ("+", "-"):
                p = h.get_wannier_sector_polarization(loop=loop,
                        sector=sector, gauge="atomic", nk=20)
                assert _distance(p, x) < 1e-8
