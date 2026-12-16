from .. import gpu
# the package-wide CPU/GPU switch decides where this module's kernels run
# (pyqula/gpu.py); applying it here means importing this module does not
# leave the placement to jax's own default
gpu.apply()

# Double Chebyshev moments Tr_X[v_a T_n(H~) v_b T_m(H~)] of the KPM Kubo
# conductivity on the device, the jax counterpart of _vector_moments of
# conductivitytk/kpmkubo.py, which is the reference for every convention.
#
# For a block X of probe vectors the right set R_m = v_b T_m X and the
# left set L_n = T_n v_a X are built by the Chebyshev recursion, and
# mu_nm = L_n^dagger R_m is a dense matrix product. On the device:
#
# - H and the velocities are stored in ELL form, the entries of each row
#   padded to a common width, so that a sparse product is a sum of
#   whole-row gathers (see kpmtk/pairmomentsjax.py for why not BCOO). The
#   velocity v_a = i sum_R t_ij(R) d_ij^a exp(2 pi i k.R) has the entries
#   of H(k) times the bond vector, so H and every v_a share one pattern at
#   every k-point, one gather serves all of them, and the kernels compile
#   once per call. Two entries (i,j) of different lattice vectors keep a
#   slot each, so the pattern does not depend on k.
# - The right set is kept on the device in blocks of Br polynomials, as
#   many as the memory budget holds. The left set is never kept: it runs
#   in strips of Bl polynomials, each one contracted with the right block
#   as soon as it is built, one matrix product per pair of directions. So
#   nearly all of the budget goes to the right set, and the left
#   recursion is repeated once per right block, M/Br times.
# - Every block has the same shape, so the last one runs a few
#   polynomials beyond M, which are dropped.
# - The products are done in the precision of the recursion, and the
#   moments are accumulated on the host in double precision.
#
# Every contraction asks for Precision.HIGHEST, as in bsetk/chebyshevjax.py:
# without it jax runs a float32 product on an Ampere or later card in TF32,
# with a ten-bit mantissa.

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

_DTYPES = {"single":(jnp.complex64,jnp.float32),
        "double":(jnp.complex128,jnp.float64)}
_HI = jax.lax.Precision.HIGHEST

# polynomials of the left set built and contracted at once
_LEFT_BLOCK = 32


def get_precision_names():
    """Every precision the kernels of this module accept"""
    return sorted(_DTYPES)


class Pattern():
    """ELL slots of sparse entries (row,col) of an n x n matrix: the
    entries of each row, in the order given, padded to the widest row. A
    padding slot points at its own row and holds zero. The entries are
    not summed, so (row,col) may repeat"""
    def __init__(self,row,col,n):
        row = np.asarray(row,dtype=np.int64)
        self.n = int(n)
        self.order = np.argsort(row,kind="stable")
        self.row = row[self.order]
        counts = np.bincount(row,minlength=self.n)
        self.width = max(1,int(counts.max()) if len(row) else 1)
        first = np.concatenate([[0],np.cumsum(counts)[:-1]])
        self.slot = np.arange(len(row)) - first[self.row]
        cols = np.tile(np.arange(self.n)[None,:],(self.width,1))
        cols[self.slot,self.row] = np.asarray(col,dtype=np.int64)[self.order]
        self.cols = cols # (width,n), on the host
    def fill(self,vals):
        """The values of the entries, (...,nnz), in their slots,
        (...,width,n)"""
        vals = np.asarray(vals)
        out = np.zeros(vals.shape[:-1]+(self.width,self.n),dtype=vals.dtype)
        out[...,self.slot,self.row] = vals[...,self.order]
        return out


def operators(pattern,h,vs,b,kpm_prec="double"):
    """H~ + b = H/a and the velocities of one k-point on the device, from
    the values of their entries, h of shape (nnz) (already divided by a)
    and vs of shape (nd,nnz), with the shift b/a of the rescaling"""
    ct,rt = _DTYPES[kpm_prec]
    return dict(h=jnp.asarray(pattern.fill(h),dtype=ct),
            v=jnp.asarray(pattern.fill(np.asarray(vs)),dtype=ct),
            cols=jnp.asarray(pattern.cols,dtype=jnp.int32),
            # a float64 shift would promote the single precision vectors
            b=jnp.asarray(b,dtype=rt),prec=kpm_prec)


def _slots(cols,*ms):
    """The slots of the ELL arrays as lists, taken apart once, outside the
    loop of a recursion: the columns (n) of each slot, and for every
    matrix of ms its values (...,n,1)"""
    K = cols.shape[0]
    return ([cols[s] for s in range(K)],)+tuple(
            [m[...,s,:,None] for s in range(K)] for m in ms)


def _gathers(cs,t):
    """The rows of t that every slot points at, one array per slot"""
    return [t.at[c].get(mode="promise_in_bounds") for c in cs]


def _dot(ms,g):
    """A t for A in ELL form, from the gathered rows g of t (n,ncol)"""
    out = ms[0]*g[0]
    for s in range(1,len(g)): out = out + ms[s]*g[s]
    return out


@jax.jit
def _first(h,v,cols,b,X):
    """T_1(H~) X and the block (v_1 X, ..., v_nd X), (n,nd*ncol)"""
    cs,hs,vs = _slots(cols,h,v)
    g = _gathers(cs,X)
    VX = [_dot([m[a] for m in vs],g) for a in range(v.shape[0])]
    return _dot(hs,g) - b*X,jnp.concatenate(VX,axis=1)


@jax.jit
def _first_left(h,cols,b,VX):
    cs,hs = _slots(cols,h)
    return _dot(hs,_gathers(cs,VX)) - b*VX


@partial(jax.jit,static_argnums=0)
def _right(nb,h,v,cols,b,tm,t):
    """The next nb polynomials of the right set, R_m = v_b T_m X, as one
    array (nb,n*ncol) per direction, from the two vectors of the
    recursion, T_m-1 X and T_m X, which are returned advanced"""
    cs,hs,vs = _slots(cols,h,v)
    nd = v.shape[0]
    def step(c,_):
        tm,t = c
        g = _gathers(cs,t) # one gather for H and for every velocity
        R = tuple(_dot([m[a] for m in vs],g).reshape(-1) for a in range(nd))
        return (t,2.*(_dot(hs,g) - b*t) - tm),R
    return jax.lax.scan(step,(tm,t),None,length=nb)


@partial(jax.jit,static_argnums=0)
def _left(nb,h,cols,b,tm,t,R):
    """The next nb polynomials of the left set, L_n = T_n v_a X, contracted
    with a block of the right set: L_n^dagger R_m for every pair of
    directions a <= b, as (npairs,nb,len(R[0])) in double precision, with
    the two vectors of the left recursion advanced"""
    cs,hs = _slots(cols,h)
    nd = len(R)
    ncol = t.shape[1]//nd
    def step(c,_):
        tm,t = c
        L = tuple(jnp.conj(t[:,a*ncol:(a+1)*ncol]).reshape(-1)
                for a in range(nd))
        return (t,2.*(_dot(hs,_gathers(cs,t)) - b*t) - tm),L
    c,L = jax.lax.scan(step,(tm,t),None,length=nb)
    mu = jnp.stack([jnp.einsum("np,mp->nm",L[a],R[b],precision=_HI)
        for a in range(nd) for b in range(a,nd)])
    return c,mu.astype(jnp.complex128)


def _equal_blocks(M,B):
    """M polynomials in blocks of at most B, as equal as possible"""
    B = int(max(1,min(M,B)))
    return -(-M//(-(-M//B)))


def block_sizes(n,ncol,nd,width,M,memory,kpm_prec="double"):
    """Polynomials of the left and of the right set held at once, (Bl,Br),
    within the memory budget (GB) of the device.

    In units of one polynomial of one set, nd n ncol numbers, the device
    holds the right block (Br), the left strip and the copy of it that the
    product makes (2 Bl), the vectors of the two recursions with their
    work arrays (6), and H and the velocities in ELL form. The left strip
    takes at most a quarter of what is left for the polynomials, since it
    only sets how many of them one matrix product takes, while a smaller
    right block repeats the left recursion"""
    itemsize = np.dtype(_DTYPES[kpm_prec][0]).itemsize
    per = float(nd*n*ncol*itemsize)
    ell = n*width*((1+nd)*itemsize + 4.)
    slots = int(np.floor((memory*1e9 - ell)/per)) - 6
    Bl = _equal_blocks(M,min(_LEFT_BLOCK,slots//8))
    Br = _equal_blocks(M,slots - 2*Bl)
    return Bl,Br


def vector_moments(A,X,M,memory):
    """Raw moments Tr_X[v_a T_n(H~) v_b T_m(H~)], summed over the columns
    of X, as an array (nd,nd,M,M) on the host: _vector_moments of
    conductivitytk/kpmkubo.py on the device. A is the output of operators,
    X the probe vectors (n,ncol), and memory the budget in GB of the
    device arrays"""
    ct,rt = _DTYPES[A["prec"]]
    h,v,cols,b = A["h"],A["v"],A["cols"],A["b"]
    nd = v.shape[0]
    n,ncol = X.shape
    Bl,Br = block_sizes(n,ncol,nd,cols.shape[0],M,memory,A["prec"])
    nl,nr = -(-M//Bl),-(-M//Br)
    mu = np.zeros((nd,nd,nl*Bl,nr*Br),dtype=np.complex128)
    pairs = [(ia,ib) for ia in range(nd) for ib in range(ia,nd)]
    X = jnp.asarray(X,dtype=ct)
    X1,VX = _first(h,v,cols,b,X)
    VX1 = _first_left(h,cols,b,VX)
    # T_-1 = T_1, so both recursions start from the pair (T_1, T_0)
    right = (X1,X)
    for jr in range(nr): # blocks of the right set
        right,R = _right(Br,h,v,cols,b,*right)
        left = (VX1,VX)
        for jl in range(nl): # strips of the left set
            left,blk = _left(Bl,h,cols,b,*left,R)
            blk = np.asarray(blk)
            for ip,(ia,ib) in enumerate(pairs):
                mu[ia,ib,jl*Bl:(jl+1)*Bl,jr*Br:(jr+1)*Br] = blk[ip]
        del R # before the next block is built
    mu = mu[:,:,:M,:M]
    # Tr[v_b T_n v_a T_m] = Tr[v_a T_m v_b T_n], so mu^ba = (mu^ab)^T
    for ia in range(nd):
        for ib in range(ia+1,nd): mu[ib,ia] = mu[ia,ib].T
    return mu
