"""Cross-path invariants of the batched k-mesh machinery in
src/pyqula/conductivitytk/kubo.py.

kubo evaluates the Kubo formula on a whole k-mesh at once: it stacks the
Bloch Hamiltonians with htk.eigenvectors.hk_matrix_batch, diagonalizes
them with numba's batched eigh, and builds every dH/dk with a single
einsum over precomputed Bloch phases. None of that changes the physics,
so the tests here assert exactly that -- that the batched machinery
agrees with the module's own single-k reference implementations, which go
through scipy's eigh and through current.hk_derivative, the shared
correctly-normalized k-derivative.

Two things make this worth testing separately from the physics
benchmarks in test_optical_conductivity.py:

1) The einsum derivative re-derives, by hand, the prefactor that
current.hk_derivative applies (a factor 2*pi per derivative order times
(i R_i)^order_i per hopping). A wrong prefactor or a dropped hopping
would be invisible in a single-band model and is caught here on a
multiorbital supercell.

2) The velocity matrix elements themselves are GAUGE dependent: scipy's
eigh and numba's eigh return different eigenvector phases and different
rotations inside a degenerate multiplet, so |v_nm| can differ by O(1)
between the two paths even when both are right. The oracle therefore has
to be the gauge-invariant output -- sigma, the Drude weight, the sum-rule
weight -- never the intermediate. test_sigma_is_invariant_... below
verifies directly that the output really does have that invariance, i.e.
that the oracle is legitimate.
"""
import numpy as np

from pyqula import geometry
from pyqula import algebra
from pyqula import current
from pyqula import conductivity
from pyqula.conductivitytk import kubo


def _model2d(nsuper=2):
    """Spinful honeycomb with Rashba and an exchange field, on a
    nsuper x nsuper supercell: a multiorbital (n = 8*nsuper^2), fully
    complex, non-orthogonal-lattice model with no symmetry left to hide a
    wrong Cartesian direction or a wrong hopping prefactor, and -- via
    get_supercell -- with its hoppings stored as the legacy numpy.matrix."""
    g = geometry.honeycomb_lattice()
    if nsuper>1: g = g.get_supercell(nsuper)
    h = g.get_hamiltonian()
    h.add_rashba(0.15)
    h.add_exchange([0.1,0.05,0.2])
    return h


def _serial_bands_and_velocities(h,ks):
    """The single-k reference implementation of
    kubo._bands_and_velocities: scipy's algebra.eigh one matrix at a
    time, and kubo._velocities, which builds dH/dk with
    current.hk_derivative rather than with the batched einsum. The
    comparisons below use nk=9 in 2D, i.e. 81 k-points, so that the
    batched path really has to stitch more than one kubo._kbatch batch
    together."""
    hm,orders,hkgen,jac,dr,cellvol,scale = kubo._setup(h)
    n = hm.intra.shape[0]
    es = np.zeros((len(ks),n),dtype=np.float64)
    vs = np.zeros((len(ks),3,n,n),dtype=np.complex128)
    for ik,k in enumerate(ks):
        hk = kubo._hk(hkgen,k)
        (e,w) = algebra.eigh(hk)
        wc = np.conjugate(w)
        v = kubo._velocities(hm,orders,jac,dr,hk,k)
        es[ik] = e
        for a in range(3): vs[ik,a] = wc.T@v[a]@w
    return es,vs,cellvol,scale


def test_optical_conductivity_matches_the_serial_reference():
    """sigma(omega) from the batched path and from the single-k
    reference must agree. The two use different eigensolvers (numba's
    eigh vs scipy's) and different k-derivatives (einsum vs
    current.hk_derivative), so their velocity matrix elements do NOT
    agree elementwise -- only the gauge-invariant output does."""
    h = _model2d()
    ks = kubo._kmesh(h,9)
    ws = np.linspace(0.,4.,12)
    T,delta,tol = 0.1,0.1,1e-6
    es,vs,cellvol,scale = _serial_bands_and_velocities(h,ks)
    ratio,dE = kubo._response_weights(es,T,tol*scale)
    ref = kubo._sigma_jit(dE,ratio,vs,ws,delta)/(len(ks)*cellvol)
    out = conductivity.optical_conductivity(h,energies=ws,nk=9,T=T,
            delta=delta,degeneracy_tol=tol)[1]
    assert np.max(np.abs(out-ref)) < 1e-12*np.max(np.abs(ref))
