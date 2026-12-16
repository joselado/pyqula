"""The RPA dressing of a stack of bare responses, chi = chi0 (1 - V chi0)^-1.

Every dressed response of chitk (chitk.rpa, chitk.channelchi, chitk.densitychi,
chitk.pairchi, chitk.kernelchern) ends in this product, one per frequency. It
used to be formed as chi0 @ inv(1 - V chi0) in a Python loop over the
frequencies. Here it is one batched linear solve, with the push-through
identity

    chi0 (1 - V chi0)^-1 = (1 - chi0 V)^-1 chi0,

which follows from chi0 (1 - V chi0) = (1 - chi0 V) chi0. So the dressed
response X solves (1 - chi0 V) X = chi0, and no inverse is formed. The two
kernels have the same determinant, det(1 - V chi0) = det(1 - chi0 V), so the
dressing is singular at exactly the same points, the RPA instabilities.

A singular kernel raises numpy.linalg.LinAlgError, as the inverse did. With
the package-wide switch on (pyqula.gpu.set_gpu(True)) the same solve runs on
the device with jax, chunk by chunk over the frequencies."""

import numpy as np
from .. import algebra
from .. import gpu

# frequencies per batched solve: a chunk holds at most this many entries of
# one stack, 2**25 complex128 numbers or 512 MB, so that the copies made by
# the solve stay bounded on the CPU and fit on the card. At n=512 operators
# that is 128 frequencies, and below n=64 every grid fits in one chunk
CHUNK_ENTRIES = 2**25


def dress(chi0,V):
    """The RPA dressing chi0 (1 - V chi0)^-1 of a stack of bare responses.

    chi0 is a stack of shape (nw,n,n), a list of nw (n,n) matrices, or one
    (n,n) matrix. V is one (n,n) interaction, dense or sparse, used at every
    frequency, or a stack (nw,n,n) of them. A kernel of the form 1 + K chi0
    is the dressing with V = -K. Returns an array of the shape of chi0, in
    complex128 at least, the type the old product had.

    Raises numpy.linalg.LinAlgError when 1 - V chi0 is singular at some
    frequency, an instability of the RPA"""
    chi0 = np.asarray(chi0)
    V = np.asarray(algebra.todense(V))
    dtype = np.result_type(chi0.dtype,V.dtype,np.complex128)
    single = chi0.ndim==2 # one matrix
    if single: chi0 = chi0[None,:,:]
    if chi0.ndim!=3 or chi0.shape[1]!=chi0.shape[2]:
        raise ValueError("dress takes chi0 as one square matrix or a stack "
                "(nw,n,n) of them, got shape "+str(np.shape(chi0)))
    n = chi0.shape[1]
    if V.shape[-2:]!=(n,n) or V.ndim not in (2,3) or \
            (V.ndim==3 and V.shape[0]!=chi0.shape[0]):
        raise ValueError("dress takes V as one ("+str(n)+","+str(n)+
                ") matrix or a stack of "+str(chi0.shape[0])+" of them, "
                "matching chi0, got shape "+str(V.shape))
    chi0 = chi0.astype(dtype,copy=False)
    V = V.astype(dtype,copy=False)
    if gpu.get_gpu(): out = _dress_device(chi0,V)
    else: out = _dress_cpu(chi0,V)
    return out[0] if single else out


def _chunk(n):
    """Frequencies per batched solve at n operators"""
    return max(1,CHUNK_ENTRIES//(n*n))


def _dress_cpu(chi0,V):
    """The batched solve on the CPU, chunk by chunk over the frequencies"""
    (nw,n,_) = chi0.shape
    out = np.empty_like(chi0)
    iden = np.identity(n,dtype=chi0.dtype)
    m = _chunk(n)
    for i in range(0,nw,m):
        c = chi0[i:i+m]
        v = V if V.ndim==2 else V[i:i+m]
        out[i:i+m] = np.linalg.solve(iden - c@v,c)
    return out


def _dress_device(chi0,V):
    """The same solve with jax on the device. Every chunk has the same
    shape, the last one padded with chi0 = 0 (a kernel equal to the
    identity), so the solve is compiled once per n and dtype. jax does not
    raise on a singular kernel and returns inf or nan, so a non-finite
    result of a finite input is reported as numpy's solve reports it"""
    from .rpadressjax import solve_chunk
    (nw,n,_) = chi0.shape
    m = min(_chunk(n),nw)
    out = np.empty_like(chi0)
    for i in range(0,nw,m):
        c = chi0[i:i+m]
        v = V if V.ndim==2 else V[i:i+m]
        k = c.shape[0]
        if k<m: # pad the last chunk to the common shape
            c = np.concatenate([c,np.zeros((m-k,n,n),dtype=c.dtype)])
            if v.ndim==3:
                v = np.concatenate([v,np.zeros((m-k,n,n),dtype=v.dtype)])
        x = solve_chunk(c,v)[0:k]
        if not np.all(np.isfinite(x)) and np.all(np.isfinite(chi0[i:i+k])) \
                and np.all(np.isfinite(V)):
            raise np.linalg.LinAlgError("Singular matrix: 1 - V chi0 is "
                    "singular at some frequency, an instability of the RPA")
        out[i:i+k] = x
    return out
