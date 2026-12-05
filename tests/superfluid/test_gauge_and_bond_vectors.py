"""The twist must use the *full* bond vector, not just the lattice vector.

pyqula builds Bloch matrices in the lattice (cell) gauge, whose phase
carries only R -- so a twist written as exp(2 pi i q.R), and equally the
shared dH/dk wrapper current.hk_derivative, drops every intracell bond.
On any lattice with more than one orbital per cell that is not the physical
Peierls substitution, and these tests show it in two ways that need no
external reference:

  * on the honeycomb lattice, where one of the three nearest-neighbour
    bonds is intracell, the lattice-gauge twist produces D_xx != D_yy,
    which C3 symmetry forbids;
  * the lattice-gauge weight changes when the very same crystal is
    described with a supercell, since redrawing the unit cell turns
    intercell bonds into intracell ones.

The default ("atomic") twist, built from d_ij = R + r_j - r_i, passes both.
The lattice gauge is kept as an option because it is the convention of the
Peotta/Toermae superfluid-weight literature (h.get_quantum_metric() takes
the same gauge keyword); the difference between them is exactly the
orbital-embedding dependence of the fixed-|Delta| superfluid weight
discussed in Huhtinen, Herzog-Arbeitman, Chew, Bernevig & Toermae,
PRB 106, 014518 (2022)."""
import numpy as np

from pyqula import current
from pyqula import geometry
from pyqula.sctk import superfluidweight as sw


def _honeycomb(delta=0.4, mu=0.3):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(mu)
    h.add_swave(delta)
    return h


def test_weight_is_invariant_under_redescribing_the_crystal_by_a_supercell():
    """D_s is an intensive property of the crystal, so describing the same
    honeycomb lattice with a 2x2 supercell (same physical model, different
    unit cell, half the k-mesh for the same sampling) must give the same
    tensor.  This is the sharpest available statement that the bond vectors
    are right, since a supercell turns intercell bonds into intracell
    ones."""
    h1 = _honeycomb()
    g2 = geometry.honeycomb_lattice().get_supercell(2)
    h2 = g2.get_hamiltonian()
    h2.add_onsite(0.3)
    h2.add_swave(0.4)
    d1 = sw.superfluid_weight(h1, nk=12, T=0.)
    d2 = sw.superfluid_weight(h2, nk=6, T=0.)
    assert np.max(np.abs(d1-d2))/np.max(np.abs(d1)) < 1e-8, (d1, d2)
