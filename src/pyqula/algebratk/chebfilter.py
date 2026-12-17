"""Chebyshev polynomial filters of a Hermitian matrix, for the filter
solver of krylov.py (solver="chebyshev"), after Pieper et al.,
arXiv:1510.04895 (ChebFD).

The matrix is rescaled to mhat = (m-c)/h, with [c-h,c+h] a rigorous
interval holding its spectrum (Gershgorin discs), so that the Chebyshev
recursion T_{n+1} = 2 mhat T_n - T_{n-1} stays bounded. The filter is the
Chebyshev expansion of the rectangular window of an energy interval,
damped by the Lanczos kernel (mu=2), normalized to a maximum of 1.

With theta = arccos(x), the coefficients of the window [xlo,xhi] are
c_0 = (theta_lo-theta_hi)/pi and c_n = 2(sin(n theta_lo)-sin(n theta_hi))/(pi n),
with theta_lo = arccos(xlo) > theta_hi = arccos(xhi): the integral of
cos(n theta) from theta_hi to theta_lo. The equation printed in the paper
has the opposite overall sign.

The filter is applied to a block of vectors by the numba kernel below, or
on the device by chebfilterjax.py when the package switch pyqula.gpu says
so."""

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .. import gpu


def interval(m):
    """An interval [a,b] that holds the spectrum of the Hermitian m, from
    the Gershgorin discs, widened by 1e-6 of its width"""
    m = sp.csr_matrix(m)
    d = np.real(m.diagonal())
    R = np.asarray(abs(m).sum(axis=1)).ravel() - np.abs(m.diagonal())
    a = float(np.min(d-R)) ; b = float(np.max(d+R))
    pad = 1e-6*(b-a) + 1e-14*max(abs(a),abs(b),1e-300)
    return a-pad,b+pad


def rescaled(m,a,b):
    """mhat = (m-c)/h, whose spectrum is inside [-1,1]"""
    c = (a+b)/2. ; h = (b-a)/2.
    # in double precision whatever m is: a single-precision mhat leaves a
    # residual floor of 6e-8 of |m|, above the tolerance of the solver
    dtype = np.complex128 if np.iscomplexobj(m.data if sp.issparse(m) else m) else np.float64
    m = sp.csr_matrix(m,dtype=dtype)
    one = sp.identity(m.shape[0],dtype=dtype,format="csr")
    mhat = sp.csr_matrix((m-c*one)/h)
    mhat.sort_indices()
    return mhat


def window_coefficients(xlo,xhi,degree):
    """Chebyshev coefficients of the rectangular window [xlo,xhi] inside
    [-1,1], up to the given degree, without a kernel"""
    tlo = np.arccos(np.clip(xlo,-1.,1.))
    thi = np.arccos(np.clip(xhi,-1.,1.))
    n = np.arange(1,degree+1)
    c = np.empty(degree+1)
    c[0] = (tlo-thi)/np.pi
    c[1:] = 2.*(np.sin(n*tlo)-np.sin(n*thi))/(np.pi*n)
    return c


def lanczos_kernel(degree,mu=2):
    """The Lanczos damping factors g_n = (sin(x)/x)^mu, x = pi n/(degree+1)"""
    x = np.pi*np.arange(degree+1)/(degree+1)
    g = np.ones(degree+1)
    g[1:] = (np.sin(x[1:])/x[1:])**mu
    return g


def jackson_kernel(n):
    """The Jackson damping factors of n moments"""
    j = np.arange(n) ; N = n+1
    return ((N-j)*np.cos(np.pi*j/N)+np.sin(np.pi*j/N)/np.tan(np.pi/N))/N


def values(coef,x):
    """The polynomial sum_n coef_n T_n(x) at the points x"""
    return np.polynomial.chebyshev.chebval(np.asarray(x,dtype=float),coef)


def grid_values(coef,M):
    """The polynomial at x_j = cos(phi_j), phi_j = 2 pi j/M for j up to
    M/2, from one FFT: sum_n coef_n cos(n phi_j). Returns (phi,p)"""
    a = np.zeros(M) ; a[:len(coef)] = coef
    p = np.real(np.fft.fft(a))[:M//2+1]
    phi = 2.*np.pi*np.arange(M//2+1)/M
    return phi,p


def moments(mhat,nmom,nvec,seed):
    """Chebyshev moments mu_n = <v|T_n(mhat)|v>, averaged over nvec seeded
    random unit vectors, from nmom//2 steps of the recursion (two moments
    per step, mu_2n = 2<T_n|T_n>-mu_0 and mu_2n+1 = 2<T_n+1|T_n>-mu_1)"""
    n = mhat.shape[0]
    rng = np.random.RandomState(seed)
    V = rng.randn(n,nvec)+1j*rng.randn(n,nvec)
    V = V/np.linalg.norm(V,axis=0)[None,:]
    V = V.astype(np.complex128)
    # the real part of the overlap averaged over the vectors
    dot = lambda A,B: float(np.vdot(A,B).real)/nvec
    data2 = np.asarray(2.*mhat.data,dtype=V.dtype)
    mu = np.zeros(nmom)
    U0 = np.ascontiguousarray(V) ; U1 = np.ascontiguousarray(mhat@V)
    mu[0] = dot(V,V) ; mu[1] = dot(V,U1)
    for i in range(1,nmom//2):
        mu[2*i] = 2.*dot(U1,U1)-mu[0]
        recur(mhat.indptr,mhat.indices,data2,U1,U0) # U0 is the next one
        if 2*i+1<nmom: mu[2*i+1] = 2.*dot(U0,U1)-mu[1]
        U0,U1 = U1,U0
    return mu


def count(mu,n,xlo,xhi):
    """The number of states of an n x n matrix in [xlo,xhi] (rescaled
    energies), from its moments mu and the Jackson kernel, which keeps the
    estimate monotonic in the interval"""
    if xhi<=xlo: return 0.
    N = len(mu)
    c = window_coefficients(xlo,xhi,N-1)*jackson_kernel(N)
    return float(n*np.sum(c*mu))


@njit(parallel=True,cache=True)
def recur(indptr,indices,data2,V,W):
    """One step of the recursion, W <- 2 mhat V - W, rows in parallel, for
    mhat in CSR form with data2 = 2 mhat.data"""
    n,b = V.shape
    for r in prange(n):
        for j in range(b): W[r,j] = -W[r,j]
        for p in range(indptr[r],indptr[r+1]):
            d = data2[p] ; col = indices[p]
            for j in range(b): W[r,j] += d*V[col,j]


@njit(parallel=True,cache=True)
def _step(indptr,indices,data2,V,W,Y,c):
    """W <- 2 mhat V - W and Y <- Y + c W, rows in parallel, for mhat in
    CSR form with data2 = 2 mhat.data"""
    n,b = V.shape
    for r in prange(n):
        for j in range(b): W[r,j] = -W[r,j]
        for p in range(indptr[r],indptr[r+1]):
            d = data2[p] ; col = indices[p]
            for j in range(b): W[r,j] += d*V[col,j]
        for j in range(b): Y[r,j] += c*W[r,j]


def apply_cpu(mhat,X,coef):
    """sum_n coef_n T_n(mhat) X, with the numba kernel"""
    dtype = np.result_type(mhat.dtype,X.dtype)
    U0 = np.array(X,dtype=dtype,order="C")
    U1 = np.ascontiguousarray(mhat@U0,dtype=dtype)
    Y = coef[0]*U0 + coef[1]*U1
    data2 = np.asarray(2.*mhat.data,dtype=dtype)
    for i in range(2,len(coef)):
        _step(mhat.indptr,mhat.indices,data2,U1,U0,Y,coef[i])
        U0,U1 = U1,U0
    return Y


class Filter:
    """The filter of one matrix: on the CPU with the numba kernel, or on
    the device (chebfilterjax.py) when the package switch says so. prec is
    the precision of the device kernel, "double" or "single"; the CPU
    kernel is double precision only"""
    def __init__(self,mhat):
        self.mhat = mhat
        self.device = gpu.get_gpu()
        if self.device:
            from . import chebfilterjax
            self.op = chebfilterjax.Operator(mhat)
        self.columns = 0 # filter columns applied, times the degree
    def __call__(self,X,coef,prec="double"):
        self.columns += X.shape[1]*(len(coef)-1)
        if self.device:
            Y = self.op(X,coef,prec)
            if not (np.iscomplexobj(X) or np.iscomplexobj(self.mhat.data)):
                Y = np.real(Y) # a real matrix on a real block
            return np.asarray(Y,dtype=np.result_type(X.dtype,self.mhat.dtype))
        if prec!="double":
            raise NotImplementedError("the CPU kernel of the Chebyshev filter "
                    "is double precision only, got prec="+repr(prec))
        return apply_cpu(self.mhat,X,coef)
