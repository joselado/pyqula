# The sum of one scalar field over a uniform 2^R x 2^R k-mesh from its
# quantics tensor cross interpolation (QTCI). The sum of a tensor train over
# all its indices is a product of small matrices, so the field is never
# rebuilt on the mesh, unlike in the simplex sums of meshfields.py. It is
# the zone integral of topology.chern_qtci: for a periodic smooth field the
# uniform mesh converges exponentially once its spacing resolves the peak.
import inspect
import warnings

import numpy as np

from .meshfields import _Layout,_MeshCache,_evaluator,_coarse_points


def qtci_mesh_sum(evaluate,R,tolerance,maxbonddim=None,ncoarse=32,ks=None,
        **kwargs):
    """Sum of the real field evaluate(ks) -> (len(ks),) over the 2^R x 2^R
    mesh of klist.kmesh. Returns the sum, the number of distinct k-points
    evaluated and the bond dimensions of the train.

    tolerance is absolute, in the units of the field: the interpolation
    stops when its estimate of the largest error at a point is below it, so
    it bounds the error of the mean over the mesh. A tolerance relative to
    the largest value would be too loose for a sharp peak, whose height is
    much larger than its mean. A train that stops above it, at maxbonddim or
    at the last iteration, gives a warning.

    A coarse scan of ncoarse x ncoarse points seeds one pivot at the largest
    value and one at the smallest, since a field with peaks of opposite sign
    in two places, as the Berry curvature of the two valleys, can lose one of
    them. A peak narrower than the spacing of the scan is lost without a
    warning, so a caller that knows where the field can have one gives the
    reduced momenta ks there, and the closest points of the mesh are pivots
    too. The peak is then found, and the error can still be above the tolerance
    when it is a few points of the mesh wide. When the scan is the whole mesh
    (R up to 5 with ncoarse=32) its sum is returned and nothing is
    interpolated. A field that vanishes on the
    whole scan gives zero. maxbonddim is by default 2^R, the full rank.
    kwargs go to qutecipytk.crossinterpolate2."""
    from ..qutecipytk import crossinterpolate2
    from ..qutecipytk.tci2 import optimize
    from ..qutecipytk.tensortrain.core import tensortrain
    options = dict(normalizeerror=False,pivotsearch="full")
    options.update(kwargs)
    # an unknown keyword raises here, also when nothing is interpolated
    inspect.signature(optimize).bind_partial(**options)
    layout = _Layout(R,2,"interleaved")
    cache = _MeshCache(evaluate,layout)
    idx,lin = _coarse_points(layout,ncoarse)
    f0 = cache.get(lin,0)
    if len(lin)==layout.n**2: return np.sum(f0),cache.count,[]
    seeds = [idx[np.argmax(f0)],idx[np.argmin(f0)]]
    if ks is not None:
        close = np.rint(np.array(ks)[:,:2]*layout.n).astype(int)
        seeds += list(close%layout.n)
    seeds = np.unique(seeds,axis=0)
    fs = cache.get(np.ravel_multi_index(tuple(seeds.T),(layout.n,)*2),0)
    if np.max(np.abs(fs))==0.: return 0.,cache.count,[]
    if maxbonddim is None: maxbonddim = layout.n
    tci,ranks,errors = crossinterpolate2(np.float64,
            _evaluator(cache,layout,0),layout.localdims,
            initialpivots=[layout.encode(i) for i in seeds],
            tolerance=tolerance,maxbonddim=maxbonddim,**options)
    if errors[-1]>tolerance:
        warnings.warn("the interpolation of the k-mesh stopped at rank "
                +str(ranks[-1])+" with an error of "+"%.1e"%errors[-1]
                +" of the summed field, above its tolerance "+"%.1e"%tolerance
                +"; raise maxbonddim or the tolerance")
    return tensortrain(tci).sum(),cache.count,[int(r) for r in ranks]
