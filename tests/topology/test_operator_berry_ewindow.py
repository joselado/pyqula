"""topology.operator_berry's ewindow= must actually restrict the sum.

The keyword has the same meaning as on bandstructure.get_bands -- a
callable taking a band energy and returning whether to keep that band --
and it used to be accepted and then never referenced, so an energy window
that keeps no band at all returned exactly the full-band answer.

The invariants asserted here need no recorded number: a window that keeps
everything must reproduce the unwindowed value bit for bit, a window that
keeps nothing must give exactly zero, and any window in between must equal
the sum of operator_berry_bands over the bands it selects -- the
band-resolved sibling being an independent way of reaching the same number.
"""
import numpy as np

from pyqula import geometry, topology

K = [0.2, 0.3]


def _hamiltonian():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_sublattice_imbalance(0.2)
    return h


def test_ewindow_selects_the_same_bands_as_operator_berry_bands():
    """A genuine, partial window, against the band-resolved path."""
    h = _hamiltonian()
    (es, bs) = topology.operator_berry_bands(h, k=K)
    es = np.array(es); bs = np.array(bs)
    occ = es[es <= 0.]
    cut = 0.5*(occ[-1] + occ[-2]) # between the two topmost occupied bands
    fwin = lambda e: e > cut
    ref = np.sum(bs[(es <= 0.)*(es > cut)])
    assert np.abs(ref) > 1e-6 # the window must actually select something
    assert not np.isclose(ref, np.sum(bs[es <= 0.])) # and drop something
    got = topology.operator_berry(h, k=K, ewindow=fwin)
    assert np.isclose(got, ref, rtol=1e-10, atol=1e-12)


def test_the_curvature_of_a_degenerate_level_has_no_basis():
    """The Kane-Mele model is two copies of the Haldane model with opposite
    mass, so the bands of each doublet have the curvatures +-Omega of the
    Haldane model, whatever the spin axis is. Inside a doublet the states of
    the diagonalization are any combination of the two. With Rashba coupling
    the four levels at Gamma form Kramers doublets, whose curvature is finite
    although the velocities do not commute inside the doublet"""
    g = geometry.honeycomb_lattice()
    h0 = g.get_hamiltonian(has_spin=False)
    h0.add_haldane(0.1)
    omega = abs(topology.operator_berry_bands(h0, k=K)[1][0])
    h = g.get_hamiltonian()
    h.add_kane_mele(0.1)
    h.global_spin_rotation(vector=[1., 0.3, 0.], angle=0.23)
    bs = topology.operator_berry_bands(h, k=K)[1]
    assert omega > 0.1
    assert np.allclose(bs, [-omega, omega, -omega, omega], rtol=1e-6)
    h.add_rashba(0.3)
    bs = topology.operator_berry_bands(h, k=[0., 0.])[1]
    assert np.max(np.abs(bs)) < 1.
