import numpy as np

from pyqula import geometry

# get_bands' `ewindow` filter lived inside the branch of getek taken when
# an operator was given, so h.get_bands(ewindow=...) with no operator --
# and the batched fast path, which is the common case -- returned every
# band with no warning.

WINDOW = 0.5


def _window(e):
    return abs(e) < WINDOW


def _bands(h, **kwargs):
    return h.get_bands(nk=20, write=False, **kwargs)


def test_the_two_branches_keep_the_same_bands():
    """The operator branch already honoured the window; both must now keep
    exactly the same set of energies."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_zeeman([0., 0., 0.2])
    plain = _bands(h, ewindow=_window)
    withop = _bands(h, operator="sz", ewindow=_window)
    assert plain.shape[1] == withop.shape[1]
    assert np.max(np.abs(np.sort(plain[1]) - np.sort(withop[1]))) < 1e-8
