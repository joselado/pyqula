"""The grid Kubo-Greenwood optical conductivity on the GPU, the device
counterpart of the mesh sum of conductivitytk/kubo.py (_sigma_grid_channels
with no band window).

The CPU route builds H(k) on the host, diagonalizes it with numba, builds
the velocity operators on the host, rotates them into the eigenbasis and
only then sums the Kubo formula over frequencies. Here every one of those
steps runs inside one jit per chunk of the k-mesh: the Bloch sum, the
velocity operators, the eigensolve, the matrix elements <n|v_a|m>, the
occupation weights and the contraction over the frequencies. What comes
back is the (nw,3,3) tensor, independent of the k-mesh, and what goes in
is the hoppings once and the k-points of each chunk.

The physics is exactly that of kubo.py, and so are the conventions:

- H(k) = sum_R t_R exp(2 pi i k.R), with the hoppings of the generator
  kubo._setup builds (htk/bloch.py's bloch_data), so the same H(k) the
  CPU diagonalizes.
- v_a(k) = sum_R (i R_a) t_R exp(2 pi i k.R) + i H(k) o dr_a, with R_a the
  Cartesian component of the lattice vector, i.e. kubo's
  sum_i jac[i,a] dH/dk_i with dH/dk_i = sum_R (2 pi i R_i) t_R e^{...},
  plus the intracell bonds dr_a[i,j] = r_j[a] - r_i[a] (kubo._velocities
  documents why). This is the atomic-gauge velocity in the lattice-gauge
  eigenbasis. The derivative hoppings are kubo._hopping_arrays(hm), which
  keeps every stored hopping, while H(k) uses the generator's, which
  drops those below 1e-7, exactly as on the CPU.
- The occupation weights are kubo._response_weights, split into the pairs
  with |E_m - E_n| < tol (the intraband/Drude part, weight -df/dE) and the
  others (the interband part, (f_n - f_m)/(E_m - E_n)). Both parts are
  returned, so every (intraband,interband) switch of the caller is a
  linear combination of the two and one pass serves them all.

Every product asks for Precision.HIGHEST, as in dmtk/fulldmjax.py: without
it jax runs a float32 product on an Ampere card in TF32.
"""

import functools

import numpy as np

from .. import gpu
gpu.apply() # the package-wide CPU/GPU switch, see pyqula/gpu.py

import jax # in double precision, set by importing pyqula/gpu.py
import jax.numpy as jnp

from ..htk import eigenvectorsjax as evjax

_HI = jax.lax.Precision.HIGHEST

_DTYPES = {"single": np.complex64, "double": np.complex128}
_REAL_DTYPES = {"single": np.float32, "double": np.float64}

_device_bytes = 1e9 # device memory for the arrays of one k-chunk, besides
                    # the solver workspace, see _chunk_sizes
_wblock = 16 # frequencies per block of the contraction, see _sums_chunk


@functools.partial(jax.jit,static_argnames=("zero_t",))
def _sums_chunk(ms,ds,tv,dirs,drs,kb,kw,wblocks,delta,T,tol,zero_t=False):
    """The two unnormalized Kubo sums of one chunk of k-points,

        S_c[w,a,b] = sum_{k,n,m} r_c[k,n,m] v^a_nm v^b_mn/(w + i delta - dE)

    with c the intraband and the interband weights, as an array
    (nblocks,wb,2,na,na), the frequencies in blocks of wb.

    ms, ds: the hoppings of H(k) and their lattice vectors, cropped to the
    periodic directions (bloch_data). tv, dirs: the hoppings of the
    velocity, (na,nhop,n,n), already multiplied by i R_a, and their
    lattice vectors with three components. drs: the intracell bonds of the
    active axes, (na,n,n). kb: the k-points of the chunk with three
    components; kw: 1 for a k-point of the mesh, 0 for a padding one"""
    dim = ds.shape[1]
    ph = jnp.exp(2j*jnp.pi*jnp.matmul(kb[:,0:dim],ds.T,precision=_HI))
    hk = jnp.einsum("kh,hij->kij",ph,ms,precision=_HI) # H(k), (nk,n,n)
    pt = jnp.exp(2j*jnp.pi*jnp.matmul(kb,dirs.T,precision=_HI))
    v = jnp.einsum("kh,ahij->kaij",pt,tv,precision=_HI) # dH/dK_a
    v = v + 1j*hk[:,None]*drs[None] # the intracell bonds
    es,ws = jnp.linalg.eigh(hk)
    wc = jnp.conj(jnp.swapaxes(ws,1,2)) # the bras <n|
    vnm = jnp.matmul(jnp.matmul(wc[:,None],v,precision=_HI),ws[:,None],
            precision=_HI) # <n|v_a|m>, (nk,na,n,n)
    # the Fermi function, as a sigmoid so that a level far from the Fermi
    # energy saturates instead of overflowing, and -df/dE = f(1-f)/T
    if zero_t:
        f = jnp.where(es<0.,1.,0.).astype(es.dtype)
        fp = jnp.zeros_like(es) # a delta function, zero on a discrete mesh
    else:
        f = jax.nn.sigmoid(-es/T)
        fp = f*(1.-f)/T
    dE = es[:,None,:] - es[:,:,None] # dE[k,n,m] = E_m - E_n
    df = f[:,:,None] - f[:,None,:] # df[k,n,m] = f_n - f_m
    small = jnp.abs(dE)<tol # (near-)degenerate pairs, n==m included
    safe = jnp.where(small,1.,dE) # no 0/0 on the small entries
    w = kw[:,None,None] # padding k-points weigh nothing
    rintra = jnp.where(small,fp[:,:,None],0.)*w
    rinter = jnp.where(small,0.,df/safe)*w
    # the numerators v^a_nm v^b_mn, (nk,na,na,n,n)
    vv = vnm[:,:,None]*jnp.swapaxes(vnm,-1,-2)[:,None,:]
    nk,na,n = vnm.shape[0],vnm.shape[1],vnm.shape[2]
    def pairs(r): # the numerators of one part, one row per pair (k,n,m)
        a = (r[:,None,None]*vv).reshape(nk,na*na,n*n)
        return jnp.moveaxis(a,1,2).reshape(nk*n*n,na*na)
    Aintra,Ainter = pairs(rintra),pairs(rinter)
    # the pairs each part counts. As on the CPU, which skips a pair of zero
    # weight, a pair outside them contributes exactly zero: at delta=0 the
    # resolvent of a pair with dE=w is infinite, and 0*inf would be NaN
    lintra = (rintra!=0.).reshape(nk*n*n)
    linter = (rinter!=0.).reshape(nk*n*n)
    dEp = dE.reshape(nk*n*n) # the transition energy of every pair
    def block(ws_): # one block of frequencies, (wb,2*na*na)
        g = 1./(ws_[:,None] + 1j*delta - dEp[None,:]) # the resolvent
        g = g.astype(Aintra.dtype)
        gintra = jnp.where(lintra[None,:],g,0.)
        ginter = jnp.where(linter[None,:],g,0.)
        return jnp.concatenate([jnp.matmul(gintra,Aintra,precision=_HI),
                jnp.matmul(ginter,Ainter,precision=_HI)],axis=-1)
    out = jax.lax.map(block,wblocks) # (nblocks,wb,2*na*na)
    return out.reshape(out.shape[0],out.shape[1],2,na,na)


def _device_budget():
    """_device_bytes, capped by half of the free memory of the card when
    jax reports it (None on some backends)"""
    budget = _device_bytes
    st = jax.devices()[0].memory_stats()
    if st and "bytes_limit" in st:
        budget = min(budget,0.5*(st["bytes_limit"]-st["bytes_in_use"]))
    return max(budget,1e8)


def _chunk_sizes(nk,n,na,nw,itemsize):
    """k-points per chunk and frequencies per block. A chunk holds about
    6+4na+3na^2 matrices of n*n entries per k-point (H, the velocities,
    the eigenvectors, the matrix elements, the weights and the two
    numerators) plus one resolvent row per frequency of the block, and the
    eigensolver's workspace, which is bounded by evjax.CHUNK_ELEMENTS
    entries as in the batched solve"""
    wb = max(1,min(nw,_wblock))
    unit = n*n*itemsize # one matrix
    per_k = (6+4*na+3*na*na+wb)*unit
    kmax = max(1,min(nk,evjax.CHUNK_ELEMENTS//(n*n),
            int(_device_budget()//per_k)))
    nchunks = -(-nk//kmax) # chunks the budget asks for
    return -(-nk//nchunks),wb # balanced, so the last one is barely padded


def _pad(a,size):
    """a padded along its first axis to size with copies of its last row,
    so that every chunk has the same shape and the jit compiles once"""
    if len(a)>=size: return a
    return np.concatenate([a,np.repeat(a[-1:],size-len(a),axis=0)])


def active_axes(ms,tv,dr):
    """The Cartesian axes along which the velocity is not identically
    zero: some hopping has a lattice vector with a component there, or
    some nonzero entry of H joins two orbitals separated along it. The
    others give exactly zero, as kubo._sigma_sum's active axes do"""
    nonzero = np.any(np.asarray(ms)!=0.,axis=0) # entries H(k) can have
    return [a for a in range(3) if np.any(tv[a]!=0.)
            or np.any(nonzero & (dr[a]!=0.))]


def kubo_sums(ms,ds,tms,dirs,jac,dr,ks,omegas,delta,T,tol,prec="double"):
    """The intraband and the interband Kubo sums over the k-mesh ks, both
    multiplied by i and NOT normalized by the number of k-points or the
    cell volume (the caller does that, as on the CPU), as an array
    (2,nw,3,3) complex128: index 0 is the intraband part, 1 the interband.

    ms, ds are the generator's bloch_data; tms, dirs kubo._hopping_arrays;
    jac the reduced->Cartesian Jacobian and dr the intracell bonds of
    kubo._setup; tol the absolute degeneracy tolerance"""
    if prec not in _DTYPES:
        raise ValueError("the precision must be 'single' or 'double', got "
                +repr(prec))
    ct,rt = _DTYPES[prec],_REAL_DTYPES[prec]
    omegas = np.asarray(omegas,dtype=np.float64)
    nw = len(omegas)
    out = np.zeros((2,nw,3,3),dtype=np.complex128)
    # the velocity hoppings, i R_a t_R with R_a = sum_i 2 pi R_i jac[i,a],
    # which is the derivative prefactor of kubo._derivative_batch
    dim = jac.shape[0]
    rc = 2.*np.pi*np.asarray(dirs[:,0:dim],dtype=np.float64)@jac # (nhop,3)
    tv = np.array([1j*rc[:,a,None,None]*tms for a in range(3)])
    act = active_axes(ms,tv,dr)
    if not act or nw==0 or len(ks)==0: return out
    n,na = ms.shape[1],len(act)
    kchunk,wb = _chunk_sizes(len(ks),n,na,nw,np.dtype(ct).itemsize)
    nblocks = -(-nw//wb)
    wblocks = jnp.asarray(_pad(omegas,nblocks*wb).reshape(nblocks,wb),
            dtype=rt)
    args = (jnp.asarray(np.asarray(ms,dtype=ct)),
            jnp.asarray(np.asarray(ds,dtype=rt)),
            jnp.asarray(np.asarray(tv[act],dtype=ct)),
            jnp.asarray(np.asarray(dirs,dtype=rt)),
            jnp.asarray(np.asarray(dr[act],dtype=rt)))
    zero_t = not T>0.
    scal = (rt(delta),rt(T if T>0. else 1.),rt(tol))
    ks = np.asarray(ks,dtype=np.float64)
    acc = 0.
    for i0 in range(0,len(ks),kchunk): # loop over chunks of the k-mesh
        kb = ks[i0:i0+kchunk]
        kw = np.zeros(kchunk,dtype=np.float64)
        kw[0:len(kb)] = 1. # the padding k-points weigh nothing
        s = _sums_chunk(*args,jnp.asarray(_pad(kb,kchunk),dtype=rt),
                jnp.asarray(kw,dtype=rt),wblocks,*scal,zero_t=zero_t)
        # summed on the device in double and fetched once at the end
        acc = acc + s.astype(jnp.complex128)
    s = np.asarray(acc,dtype=np.complex128).reshape(nblocks*wb,2,na,na)[:nw]
    for (i,a) in enumerate(act):
        for (j,b) in enumerate(act):
            out[:,:,a,b] = 1j*np.moveaxis(s[:,:,i,j],1,0)
    return out
