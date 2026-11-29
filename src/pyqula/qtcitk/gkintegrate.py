# Helpers for "qtci" BZ integration by Gauss-Kronrod quadrature folded into a
# tensor cross interpolation (the vendored qutecipy port at qutecipytk/),
# used by topology.chern_qtci: the nk-to-quadrature-order mapping and the
# handling of a zero-valued (or underflowing) integrand at the default pivot.
# The qtci mean-field density matrix no longer uses this rule, since it
# cannot integrate a metallic Fermi step; it interpolates the band fields on
# a uniform mesh and applies the triangle weights (densitymatrix_qtci.py).
import numpy as np


def gkorder_from_nk(nk):
    """Map a requested mesh-like resolution nk to a Gauss-Kronrod order.
    Because Gauss-Kronrod quadrature converges spectrally (each extra
    order roughly doubles the number of accurate digits, much like each
    extra quantics bit doubles a grid's resolution), matching the accuracy
    of an nk-point mesh only takes an order growing logarithmically with
    nk, not linearly: bits=ceil(log2(nk)), GKorder=4*bits+1."""
    bits = max(1,int(np.ceil(np.log2(max(nk,2)))))
    return 4*bits+1


def _pivot_candidates(nnodes):
    """Order in which (i,j) Gauss-Kronrod node pairs are tried as the
    seed pivot: the diagonal first, then the off-diagonal pairs by
    increasing cyclic shift j-i. Every one of the nnodes**2 pairs appears
    exactly once, so exhausting this generator means f was evaluated at
    the whole quadrature node grid."""
    for i in range(nnodes): yield (i,i) # diagonal first
    for shift in range(1,nnodes): # then each shifted diagonal in turn
        for i in range(nnodes): yield (i,(i+shift)%nnodes)


def integrate_robust(dtype,f,GKorder,tolerance,**kwargs):
    """Integrate f (a function of k=[kx,ky] in [0,1]^2) over the BZ with
    qutecipy. TensorCI2 seeds its rank estimate from a single sample point
    (the first Gauss-Kronrod node along each axis, by default) and refuses
    to start if that one point is exactly zero ("maxsamplevalue is
    zero!"), which happens whenever the integrand is exactly zero there --
    e.g. a symmetry-protected zero (a spin-off-diagonal density-matrix
    element in a spin-conserving Hamiltonian, or Berry curvature at a
    high-symmetry point). Instead of guessing a nearby point is
    representative of the nearest grid node's value (it need not be),
    evaluate f directly at actual Gauss-Kronrod node combinations until
    one comes back nonzero, and seed crossinterpolate2 with that exact,
    already-verified-nonzero index.

    The search order is _pivot_candidates: the diagonal of the node grid
    first (which is what an integrand that is nonzero somewhere almost
    always hits immediately), then the rest of the grid. Scanning past
    the diagonal matters -- a symmetry can force f to vanish on the whole
    line kx=ky while leaving the integral nonzero: a mirror exchanging kx
    and ky makes any f obeying f(kx,ky)=-f(ky,kx) vanish there, and a
    product of two such factors (f ~ (kx-ky)**2) vanishes there while
    integrating to something finite. A diagonal-only scan reported 0 for
    exactly that case.

    If f is zero at *every* node of the grid then the tensorized
    Gauss-Kronrod sum is a weighted sum of zeros, so returning 0 is not a
    guess about f between the nodes -- it is the exact value of the
    quadrature rule being requested, obtained without ever building a
    tensor train. That full scan only runs for a genuinely
    zero-everywhere integrand (a true symmetry-protected zero); anything
    nonzero exits at its first nonzero node.

    "Nonzero" is tested on the value the cross interpolation itself sees,
    w_i*w_j*f*GKorder**2 (qutecipytk.integration.integrate), not on f. A
    field that is zero up to rounding (a spin-off-diagonal entry of a
    collinear state, at most 2e-16 on the honeycomb ferromagnet) can hold
    a subnormal value such as 1e-322 at a node. That f is nonzero, but
    times an edge weight it underflows to exactly zero, and TensorCI2 then
    stopped with "maxsamplevalue is zero!". Such a node is skipped like a
    zero, and a field that is zero in this sense at every node integrates
    to zero, which is again the exact value of the rule.

    f is evaluated once per node: the cross interpolation does not cache,
    and its pivot searches and sweeps come back to the same nodes many
    times (13 to 17 calls per node for the Berry curvature of a Haldane
    model). The nodes are fixed floats, so they are exact dictionary keys."""
    from ..qutecipytk import integrate
    from ..qutecipytk.gausskronrod import kronrod
    nodes1d,weights1d,_ = kronrod(GKorder//2,-1,1)
    knode = (nodes1d+1)/2 # map nodes from [-1,1] to the [0,1] domain
    w1 = weights1d/2 # the weights integrate() folds into its samples
    normalization = GKorder**2 # and its normalization, in 2D
    cache = {} # f at the nodes already evaluated
    def fcached(k):
        key = (float(k[0]),float(k[1]))
        if key not in cache: cache[key] = f(k)
        return cache[key]
    for (i,j) in _pivot_candidates(len(nodes1d)):
        # the same product, in the same order, as integrate()'s F
        if (w1[i]*w1[j])*fcached([knode[i],knode[j]])*normalization != 0:
            return integrate(dtype,fcached,[0.,0.],[1.,1.],GKorder=GKorder,
                    tolerance=tolerance,initialpivots=[(i,j)],**kwargs)
    return dtype(0.0)
