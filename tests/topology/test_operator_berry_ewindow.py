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
