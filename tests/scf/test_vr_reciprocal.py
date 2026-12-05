"""A distance-dependent interaction Vr or Jr must give one number per pair
of sites, Vr(r_i, r_j+R) = Vr(r_j, r_i-R), since n_i n_j and S_i.S_j are
symmetric.

A function that gives two numbers used to go through with no error, and
what read it did not agree: the Hartree-Fock mean field averaged the two
ends of a pair, and the Bethe-Salpeter kernel and the RPA vertex V(q) took
one end each, which is not a Hermitian V(q). The usual way to write such a
function is a modulation that is not periodic in the unit cell, which is
symmetric in its two arguments and so looks right. Every builder raises
now, the dense one, the sparse one and the one of a finite system, with
the keyword the function was given with in the message.

The coupling must also be real and finite. A complex one is not the
coupling of n_i n_j or S_i.S_j, and the comparison of the two ends takes
no conjugate, so it would let an imaginary one through. An infinite value
at zero distance was the scale of the relative tolerance and switched the
check off."""
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pyqula import geometry, specialhopping


def chain4():
    return geometry.chain().get_supercell(4)


X0 = np.mean(chain4().r[:, 0]) # the middle of the cell


def _first_neighbors(r1, r2):
    return abs(np.linalg.norm(np.array(r1) - np.array(r2)) - 1.) < 1e-3


def ramp(r1, r2):
    """Symmetric in its two arguments and not periodic in the cell of four
    sites: the pair across the cell is 1.2 from site 3 and 0.8 from site 0"""
    if not _first_neighbors(r1, r2): return 0.
    return 1. + 0.1*((r1[0] + r2[0])/2. - X0)


def one_ended(r1, r2):
    """Periodic in the cell of four sites and not symmetric in its two
    arguments: it is modulated with the position of the first site alone"""
    if not _first_neighbors(r1, r2): return 0.
    return 1. + 0.3*np.cos(np.pi*(r1[0] - X0 - 0.5)/2.)


def periodic(r1, r2):
    """A modulation of the pair with the period of the cell of four sites,
    symmetric in its two arguments"""
    if not _first_neighbors(r1, r2): return 0.
    return 1. + 0.3*np.cos(np.pi*(r1[0] + r2[0] - 2*X0)/4.)


def test_reciprocity_check_compares_the_two_ends_of_every_pair():
    """The check compares v[d][i,j] with v[-d][j,i]. A direction whose
    opposite is absent is a pair seen from one end only, so it is a
    mismatch, and so is a cell matrix that is not symmetric. The tolerance
    is relative to the largest entry. Dense and sparse matrices give the
    same answer."""
    check = specialhopping.require_reciprocal_interaction
    m = np.array([[0., 1.], [0.5, 0.]])
    off = np.array([[0., 1.], [0., 0.]])
    for form in (np.array, csr_matrix):
        def make(v): return {d: form(x) for d, x in v.items()}
        check(make({})) # no interaction at all
        check(make({(0, 0, 0): m + m.T, (1, 0, 0): m, (-1, 0, 0): m.T}))
        for v in ({(1, 0, 0): m}, # the opposite direction is absent
                  {(0, 0, 0): m}, # not symmetric inside the cell
                  {(1, 0, 0): m, (-1, 0, 0): m}): # not transposed
            with pytest.raises(ValueError, match="not reciprocal"):
                check(make(v))
        # 1e-4 on an entry of 1e6 is roundoff, 1e-10 on one of 1e-6 is not
        check(make({(1, 0, 0): 1e6*m, (-1, 0, 0): 1e6*m.T + 1e-4*off}))
        with pytest.raises(ValueError, match="not reciprocal"):
            check(make({(1, 0, 0): 1e-6*m, (-1, 0, 0): 1e-6*m.T + 1e-10*off}))
    # the message names the pair, its two values and the keyword
    with pytest.raises(ValueError) as err:
        check({(1, 0, 0): m, (-1, 0, 0): m}, name="Jr")
    text = str(err.value)
    assert "Jr = 1 from site 0 to site 1 of the cell (1,0,0)" in text, text
    assert "Jr = 0.5 for the same pair" in text, text
    assert "mismatch of 0.5" in text, text


def test_interaction_that_is_not_reciprocal_raises():
    """Both ways of writing two numbers for one pair raise in the public
    mean field, h.get_mean_field_hamiltonian, before any loop starts, and
    the hopping builder underneath does not add its own warning, whose
    advice is the one of a hopping."""
    h = chain4().get_hamiltonian(has_spin=False)
    name = "Vr"
    def call(f):
        return h.get_mean_field_hamiltonian(Vr=f, rcut=1.5, filling=0.5,
                nk=4, mf="random")
    for f, mismatch in ((ramp, "0.4"), (one_ended, "0.3")):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="the hopping function")
            with pytest.raises(ValueError, match="not reciprocal") as err:
                call(f)
        text = str(err.value)
        assert text.startswith(name + " is not reciprocal"), text
        assert "mismatch of " + mismatch in text, text
    # the pair across the cell, from its two ends
    with pytest.raises(ValueError) as err:
        call(ramp)
    assert (name + " = 1.2") in str(err.value), str(err.value)
    assert (name + " = 0.8") in str(err.value), str(err.value)


def imaginary(r1, r2):
    """The same imaginary number from the two ends of a pair: symmetric,
    so the comparison of the two ends alone would take it"""
    return 0.3j if _first_neighbors(r1, r2) else 0.
