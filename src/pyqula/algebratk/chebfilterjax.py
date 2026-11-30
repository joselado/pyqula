from .. import gpu
# the package-wide CPU/GPU switch decides where this module's kernel runs
# (pyqula/gpu.py)
gpu.apply()

# The Chebyshev filter of chebfilter.py on the device: Y = sum_n c_n T_n(mhat) X
# for a block X, with mhat in the ELL form of kpmtk/pairmomentsjax.py (a sum
# of whole-row gathers, which that module measured 3 to 6 times faster than
# the BCOO product on a consumer card). The degree and the coefficients are
# traced, so one compiled kernel serves every degree of a bucket: the
# coefficients are padded with zeros to the next power of two, and the loop
# bound is a traced number, which fori_loop lowers to a while loop. The
# columns go in chunks of a fixed width, padded with zero columns.

import numpy as np
import jax
import jax.numpy as jnp

from ..kpmtk.pairmomentsjax import _ell, _hv, _MAX_BLOCK

_DTYPES = {"double":(jnp.complex128,jnp.float64),
        "single":(jnp.complex64,jnp.float32)}


def _apply(data,cols,X,coef,nsteps):
    """sum_n coef_n T_n(H) X for n below nsteps (at least 2)"""
    U0 = X
    U1 = _hv(data,cols,X)
    Y = coef[0]*U0 + coef[1]*U1
    def body(n,s):
        U0,U1,Y = s
        U2 = 2.*_hv(data,cols,U1) - U0
        return U1,U2,Y + coef[n]*U2
    return jax.lax.fori_loop(2,nsteps,body,(U0,U1,Y))[2]


_apply_jit = jax.jit(_apply)


def _bucket(n):
    """The next power of two of n"""
    return 1 << max(1,int(np.ceil(np.log2(max(n,2)))))


class Operator:
    """The filter of one matrix on the device. The ELL form goes to the
    device once per precision"""
    def __init__(self,mhat):
        data,cols = _ell([mhat],memo=False)
        self.n = mhat.shape[0]
        self.host = data[0]
        self.cols = jnp.asarray(cols)
        self.data = dict()
    def _data(self,prec):
        if prec not in self.data:
            self.data[prec] = jnp.asarray(self.host,dtype=_DTYPES[prec][0])
        return self.data[prec]
    def __call__(self,X,coef,prec="double"):
        if prec not in _DTYPES:
            raise ValueError("unknown precision "+repr(prec)+" of the "
                    "Chebyshev filter; the accepted ones are "
                    +", ".join(repr(p) for p in _DTYPES))
        cdt,rdt = _DTYPES[prec]
        data = self._data(prec)
        n,b = X.shape
        width = min(8*((b+7)//8),max(8,_MAX_BLOCK//(4*n)))
        cpad = np.zeros(_bucket(len(coef))) ; cpad[:len(coef)] = coef
        cpad = jnp.asarray(cpad,dtype=rdt)
        nsteps = jnp.asarray(len(coef),dtype=jnp.int32)
        out = np.zeros((n,b),dtype=np.complex128)
        for i0 in range(0,b,width):
            i1 = min(b,i0+width)
            Xc = np.zeros((n,width),dtype=np.complex128)
            Xc[:,:i1-i0] = X[:,i0:i1]
            Y = _apply_jit(data,self.cols,jnp.asarray(Xc,dtype=cdt),cpad,nsteps)
            out[:,i0:i1] = np.asarray(Y)[:,:i1-i0]
        return out
