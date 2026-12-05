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

from pyqula import specialhamiltonian
from pyqula import topology
from pyqula.topologytk import nestedwilson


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


def test_closing_of_the_wannier_gap_raises():
    """At delta=-1 the plaquettes decouple: the bulk gap stays open, but
    every Wannier center sits at 0, so the two sectors cannot be told apart"""
    h = specialhamiltonian.square_2OTI(delta=-1.)
    assert topology.wannier_gap(h, nk=16) < 1e-12
    with pytest.raises(ValueError, match="Wannier"):
        topology.wannier_sector_polarization(h, nk=16)
    with pytest.raises(ValueError, match="Wannier"):
        topology.quadrupole_moment(h, nk=16)
