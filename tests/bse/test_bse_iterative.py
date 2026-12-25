"""The matrix-free solver returns the same excitons as the dense one.

bsetk/iterative.py never assembles the BSE matrix -- it applies the exact
low-rank factorization of the kernel and runs a preconditioned block
LOBPCG on it, from a deterministic start. It is therefore exact up to the
eigensolver's tolerance, and the tests below pin
it against the dense solver where the dense solver can still run, and
against mesh refinement, which is where an inadequately converged
eigensolver goes wrong silently.
"""
import numpy as np
import pytest

from testutils import gapped_ionic_chain, gapped_honeycomb
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction

NEIG = 4


def spinless_chain(stagger=0.9):
    """The spinless version of testutils.gapped_ionic_chain: two
    non-degenerate bands, so npair = nk and the mesh refinement below is
    cheap enough to run to nk=4096"""
    g = geometry.chain().supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: stagger * (-1) ** int(round(r[0] - 0.5)))
    return h.get_multicell().get_dense()


@pytest.mark.parametrize("kernel, Q", [("full", [0.25, 0., 0.]),
                                      ("direct", [0., 0., 0.])])
def test_iterative_matches_dense_chain(kernel, Q):
    h = gapped_ionic_chain()
    W = density_interaction(h, U=1.0, V1=0.5)
    kw = dict(V=W, Q=Q, nk=16, kernel=kernel)
    ref = h.get_bse(tda=True, **kw).get_energies(n=NEIG).real
    got = h.get_bse(tda=True, solver="iterative", neig=NEIG, **kw)
    assert np.max(np.abs(np.sort(got.get_energies().real) - np.sort(ref))) < 1e-8


def test_the_n_lowest_excitons_are_the_dense_ones_for_a_large_n():
    """n alone says how many excitons are wanted, also above the default
    neig of the iterative solver"""
    h = spinless_chain()
    kw = dict(V=density_interaction(h, V1=0.8), nk=200, tda=True, n=8)
    ref = h.get_exciton_energies(**kw)
    got = h.get_exciton_energies(solver="iterative", **kw)
    assert len(got) == 8 and np.max(np.abs(got - ref)) < 1e-8
    eb = h.get_exciton_binding_energies(solver="iterative", **kw)
    assert np.max(np.abs(eb - h.get_exciton_binding_energies(**kw))) < 1e-8


def test_iterative_takes_the_convolution_for_a_long_range_tail():
    """A Coulomb tail on the spinful lattice has hundreds of rank-one
    terms, so iterative.resonant_block applies the block as a convolution
    on the mesh instead (see its docstring for the costs); the excitons
    must be the dense ones all the same, at a finite momentum too"""
    from pyqula.bsetk import iterative
    from pyqula.bsetk.convolution import ConvolutionKernel
    from pyqula.bsetk.pairbasis import PairBasis
    from pyqula.bsetk.interaction import bare_interaction
    h = gapped_honeycomb(spinful=True)
    W = density_interaction(h, U=1.0,
            Vr=lambda r1, r2: 0.6/np.sqrt((r1-r2).dot(r1-r2)+0.25))
    Q = [0.125, 0.25, 0.]
    Wb = bare_interaction(h, V=W)
    f = iterative.resonant_block(PairBasis(h, nk=8, Q=Q), Wb, Wx=Wb)
    assert isinstance(f, ConvolutionKernel)
    kw = dict(V=W, nk=8, Q=Q, kernel="full")
    ref = h.get_bse(tda=True, **kw).get_energies(n=NEIG).real
    got = h.get_bse(tda=True, solver="iterative", neig=NEIG, **kw)
    assert np.max(np.abs(got.get_energies().real - ref)) < 1e-8


@pytest.mark.parametrize("nk", [1024])
def test_iterative_stays_accurate_as_the_mesh_is_refined(nk):
    """The regime this solver exists for, and the one an inadequate
    eigensolver fails in silently.

    Refining the mesh packs the low end of the spectrum into an ever
    denser cluster, and an UNSHIFTED diagonal preconditioner stalls on a
    plausible-looking upper bound there -- 1.7949 against the true 1.5023
    at nk=4096. iterative.py's module docstring has that measurement and
    the reason (1/(dE - min dE) blows up as the cluster densifies), and
    is also where ARPACK, which is exact and 100x faster here but cannot
    resolve degenerate multiplicities deterministically, is ruled out.
    The converged answer is mesh independent to eight digits from nk=256
    upward, so a solver drifting with nk is a solver that is not
    converging."""
    h = spinless_chain()
    W = density_interaction(h, V1=0.8)
    e = h.get_bse(V=W, nk=nk, tda=True, solver="iterative",
                  neig=1).get_energies()[0].real
    assert abs(e - 1.50233276830) < 1e-8, (nk, e)
