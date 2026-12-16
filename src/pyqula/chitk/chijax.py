"""jax/GPU implementation of the Lindhard kernel behind the RPA response.

This is the device counterpart of chitk/chiAB.py's numba `chiAB_matrix`,
i.e. of `chiAB`'s mode="matrix" branch, which is what every RPA spin/charge
entry point bottoms out in (get_spinchi_full, get_spinchi_ladder,
get_magnon_bands(method="rpa"), get_rpa_kernel_poles, get_iets_ldos,
chitk/densitychi.py). mode="trace"/"diagonal" use a different kernel and
are deliberately NOT ported here -- see
future_development/gpu_rpa_spin_response.md.

The contraction

    out[i,j,w] = sum_ab MA[i,a,b] MB[j,b,a] (f_a-f_b)/(e_a-e'_b-w+i*delta)

(with a degenerate pair, e_a=e'_b, contributing i*delta*f'(e_a)/(i*delta-w)
instead, as in chiAB.lindhard_pair) is a GEMM in disguise: flattening
p=(a,b) and writing TA[i,p]=MA[i,a,b], TB[j,p]=MB[j,b,a],
D[p,w]=(f_a-f_b)/(e_a-e'_b-w+i*delta),

    out[w] = (TA * D[:,w]) @ TB.T

one (ni x P) x (P x nj) GEMM per frequency. That form is what a GPU wants
and it is bit-for-bit the same arithmetic as the numba loop (verified to
~1e-16 relative).

Two implementation points that are not cosmetic:

- The numba kernel skips pairs with |fac| < chiAB.PAIR_TOL*delta, a pair
  whose contribution is below 1e-14 at every frequency, which at low
  temperature is every occupied-occupied and empty-empty pair. Reproducing
  that as a mask would multiply zeros; here the surviving pairs are
  *gathered* into a compact index list. The number of survivors varies with
  k, q and filling, and a varying shape makes jax retrace the whole kernel,
  so the list is padded to a quantized fixed length with the padding
  entries carrying f_a-f_b = 0 (so they contribute exactly zero). Shape
  stability is what makes the jit compile once for a whole k-mesh/q-path
  instead of once per k-point.
- The frequency axis is mapped over with jax.lax.map (a scan), not vmap: it
  is a free output axis, so splitting it costs nothing, while vmap would
  materialize one (ni x P) scaled copy of TA per frequency at once. Same
  reasoning as kpmtk/kpmjax.py's chunked batch dispatch.

The k-mesh route, chi_matrix_kmesh_gpu, takes its bands from
chitk/gridchi.py's mesh_bands, as the CPU grid sum does, so the
diagonalization of the mesh is shared by every q of a path or of the local
response, and a q on the mesh takes its bands at k+q from it too. It
gathers the pairs of a whole chunk of k-points into one list, so a GEMM
covers many k-points at once, and the chunk and the blocks of pairs are
sized by max_memory_gb, so a fine mesh never asks the device for more.
"""

from .. import gpu
# the package-wide CPU/GPU switch decides where this kernel runs, see
# pyqula/gpu.py and the note in kpmtk/kpmjax.py
gpu.apply()

import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

# every product asks for Precision.HIGHEST, as in bsetk/chebyshevjax.py:
# without it jax runs a float32 product on an Ampere card in TF32, about
# 1e-4 relative instead of the 1e-7 of float32 rounding
_HI = jax.lax.Precision.HIGHEST


# chi_prec -> (real, complex) dtype of the operator tensors and the GEMM
_CHI_DTYPES = {"single": (np.float32, np.complex64),
               "double": (np.float64, np.complex128)}


def _chi_dtypes(chi_prec):
    if chi_prec not in _CHI_DTYPES:
        raise ValueError("chi_prec must be 'single' or 'double', got "
                         +repr(chi_prec))
    return _CHI_DTYPES[chi_prec]


PAIR_PAD_QUANTUM = 2048 # pad the gathered pair list up to a multiple of
# this, so that neighbouring k-points (whose survivor counts differ by a
# few) share one compiled kernel instead of triggering a retrace each


def _occupations(es,temp):
    """Fermi occupations in the tanh form, which does not overflow at low
    temperature, and a step at zero energy for temp=0, the occupations of
    chitk/gridchi.py"""
    from .gridchi import occupations
    return occupations(es,temp)


def _pair_factors(es1,es2,temp,delta):
    """Return (fac, dE), the (n,n) occupation factors and energy
    differences of every (a,b) pair, as chiAB.lindhard_pair builds them: a
    degenerate pair, |e_a-e_b| < chiAB.DEGENERATE_TOL, gets
    fac = i*delta*f'(e_a) and dE = 0 instead of the zero that f_a-f_b
    gives, the intraband continuum it stands for on the k-mesh (see
    lindhard_pair for the physics)"""
    from .chiAB import DEGENERATE_TOL
    o1 = _occupations(es1,temp)
    o2 = _occupations(es2,temp)
    fac = (o1[:,None] - o2[None,:]).astype(np.complex128) # (n,n)
    dE = np.asarray(es1)[:,None] - np.asarray(es2)[None,:] # (n,n)
    deg = np.abs(dE) < DEGENERATE_TOL # degenerate pairs
    # derivative of the Fermi function, zero for the step of temp=0
    fprime = -o1*(1.-o1)/temp if temp>0. else np.zeros(o1.shape)
    fac[deg] = (1j*delta*np.broadcast_to(fprime[:,None],fac.shape))[deg]
    dE[deg] = 0.
    return fac,dE


def pair_survivors(fac,delta):
    """Return the boolean mask of the pairs that chiAB_matrix does not
    skip, |fac| >= chiAB.PAIR_TOL*delta, the pairs whose contribution
    |fac|/delta is not negligible at some frequency"""
    from .chiAB import PAIR_TOL
    return np.abs(fac) >= PAIR_TOL*delta


def pair_plan(es1,es2,temp,delta,pair_pad=None):
    """Return (idx_ab, idx_ba, facs, dE), the gathered+padded list of
    (a,b) pairs that survive the occupation cutoff of chiAB_matrix.

    idx_ab indexes a flattened (a,b) array, idx_ba a flattened (b,a) one
    (TB is built from MB[j,b,a], hence the second index list). Padding
    entries carry facs=0, so they contribute exactly zero to the result
    while keeping every device-side shape constant."""
    n = len(es1)
    fac,dEab = _pair_factors(es1,es2,temp,delta) # (n,n) each
    sel = pair_survivors(fac,delta) # the pairs the numba loop does not skip
    idx = np.flatnonzero(sel.ravel()) # flat (a,b) indices
    count = len(idx)
    if pair_pad is None: # quantize, so nearby k-points share a compilation
        pair_pad = int(np.ceil(max(count,1)/PAIR_PAD_QUANTUM)*PAIR_PAD_QUANTUM)
        pair_pad = min(pair_pad,n*n) # never pad beyond the full pair set
    if count>pair_pad:
        raise ValueError(f"pair_pad={pair_pad} is smaller than the number "
                         f"of contributing pairs ({count})")
    pad = pair_pad - count
    idx_pad = np.concatenate([idx,np.zeros(pad,dtype=idx.dtype)])
    a = idx_pad//n # first state index
    b = idx_pad%n # second state index
    facs = np.concatenate([fac.ravel()[idx],np.zeros(pad)])
    dE = dEab.ravel()[idx_pad] # zero for a degenerate pair
    return idx_pad,(b*n+a),facs.astype(np.complex128),dE


@partial(jax.jit,static_argnums=())
def _gathered_operator_tensors(ws1,ws2,Ais,Bjs,idx_ab,idx_ba):
    """Build TA[i,p]=MA[i,a,b] and TB[j,p]=MB[j,b,a] for the gathered
    pairs. MA[i] = conj(ws1)@(Ais[i]@ws2.T) and MB[j] = conj(ws2)@(Bjs[j]
    @ws1.T), exactly as chiAB_matrix builds them."""
    ni = Ais.shape[0]
    nj = Bjs.shape[0]
    n = ws1.shape[0]
    MA = jnp.matmul(jnp.conjugate(ws1),jnp.matmul(Ais,ws2.T,precision=_HI),
            precision=_HI) # (ni,n,n)
    MB = jnp.matmul(jnp.conjugate(ws2),jnp.matmul(Bjs,ws1.T,precision=_HI),
            precision=_HI) # (nj,n,n)
    TA = MA.reshape(ni,n*n)[:,idx_ab] # (ni,P)
    TB = MB.reshape(nj,n*n)[:,idx_ba] # (nj,P), note the (b,a) index list
    return TA,TB


def _denominators(facs,dE,w,delta):
    """fac/(dE - w + i*delta), and zero where fac is zero: a padding pair
    (fac=0, dE=0) at w=0 and delta=0 would otherwise give 0/0, a NaN in
    the whole response"""
    return jnp.where(facs==0.,0.,facs/(dE - w + 1j*delta))


def _chi_from_tensors(TA,TB,facs,dE,energies,delta,cdt):
    """out[w] = (TA*D[:,w]) @ TB.T, mapped over the frequency axis.

    D is formed in double precision and only then rounded to cdt, the
    precision of the GEMM, as chiAB.chiAB_matrix and
    pairchijax._chi_from_tensor do: dE-w is a near cancellation right
    where the response is large, and rounding dE and w to float32 first
    gives an error of about 6e-8*max|dE|/delta. Forming D is O(P) against
    the GEMM's O(ni*nj*P)."""
    def one_frequency(w):
        D = _denominators(facs,dE,w,delta).astype(cdt) # (P,)
        return jnp.matmul(TA*D,TB.T,precision=_HI) # (ni,nj)
    return jax.lax.map(one_frequency,energies) # (nw,ni,nj)


_chi_from_tensors_jit = jax.jit(_chi_from_tensors,static_argnums=(6,))


def chiAB_matrix_gpu(ws1,es1,ws2,es2,energies,Ais,Bjs,temp,delta,
                     pair_pad=None,chi_prec="single"):
    """Drop-in replacement for chiAB.chiAB_matrix: same arguments, same
    (nw,ni,nj) complex128 return value (with chi_prec="double" also the
    same arithmetic). Provided so the two can be diffed on identical
    input; production calls should use chi_matrix_kmesh_gpu, which
    contracts a whole chunk of k-points at once."""
    _,cdt = _chi_dtypes(chi_prec) # only the tensors and the GEMM are rounded
    idx_ab,idx_ba,facs,dE = pair_plan(es1,es2,temp,delta,pair_pad=pair_pad)
    TA,TB = _gathered_operator_tensors(jnp.asarray(ws1,dtype=cdt),
                                       jnp.asarray(ws2,dtype=cdt),
                                       jnp.asarray(Ais,dtype=cdt),
                                       jnp.asarray(Bjs,dtype=cdt),
                                       jnp.asarray(idx_ab),jnp.asarray(idx_ba))
    out = _chi_from_tensors_jit(TA,TB,jnp.asarray(facs,dtype=np.complex128),
                                jnp.asarray(dE,dtype=np.float64),
                                jnp.asarray(energies,dtype=np.float64),
                                delta,cdt) # D in double, see _chi_from_tensors
    return np.array(out,dtype=np.complex128)


max_memory_gb = 2. # device memory that one k-mesh response holds at once
# beyond its inputs and output: the eigenvectors of a chunk of k-points and
# their matrix elements, and the gathered pairs of one block. The same
# number as simplexchi.max_memory_gb, the budget of the host cache of the
# mesh. It is a sixth of a 12 GB card and half of the slice a shared
# card gives one job, which leaves room for the workspace of the batched
# eigh of the k+q bands (htk/eigenvectorsjax.py, about 1 GB at most) and
# for the buffers of the jit. The chunks it gives are large enough that
# the GEMMs fill the card: 60 k-points of a 64-band cell with the full
# spin response, 4 of a 200-band one


_PAIR_BLOCK_MAX = 2**16 # pairs per contraction at most. Past it the
# GEMMs fill the card anyway, and the sum over the pairs inside one GEMM
# runs in the precision of chi_prec, so a longer block only adds rounding


def _pow2_floor(x):
    """The largest power of two not above x, one at least"""
    return 1 if x<2 else 1<<(int(x).bit_length()-1)


def chunk_sizes(n,ni,nj,nw,nkp,chi_prec,max_gb=None):
    """(kc, pmax): the k-points of one chunk and the pairs of one block of
    the contraction, so that what chi_matrix_kmesh_gpu holds on the device
    stays within max_gb (max_memory_gb by default).

    Per k-point a chunk holds the eigenvectors at k and k+q, 2 n^2 entries,
    and the matrix elements <a|A_i|b> and <b|B_j|a> with the intermediate
    products, about 3 (ni + nj) n^2. Per pair a block holds TA, TB and the
    scaled TA*D of one frequency, (2 ni + nj) entries. A quarter of the
    budget goes to the block and the rest, minus the output, to the
    chunk. A cell whose matrix elements at one k-point are above the budget
    still runs, one k-point per chunk"""
    if max_gb is None: max_gb = max_memory_gb
    s = 8 if chi_prec=="single" else 16 # bytes of one complex entry
    budget = max_gb*1e9
    per_pair = s*(2*ni + nj) + 48 # plus fac, dE and the three indices
    pmax = min(_PAIR_BLOCK_MAX,_pow2_floor(budget/4/per_pair))
    per_k = s*n*n*(2 + 3*(ni + nj))
    rest = 0.75*budget - 2*16*nw*ni*nj # the output and one block result
    kc = int(max(1,min(nkp,rest//per_k)))
    return kc,pmax


@jax.jit
def _chunk_elements(U1,U2,Ais,Bjs):
    """The matrix elements of a chunk of k-points: MA[k,i,a,b] =
    <a,k|A_i|b,k+q> and MB[k,j,b,a] = <b,k+q|B_j|a,k>, with the
    eigenvectors U1 (at k) and U2 (at k+q) as columns, the products of
    chiAB_matrix_gpu"""
    def one(u1,u2):
        MA = jnp.matmul(jnp.conjugate(u1.T),jnp.matmul(Ais,u2,precision=_HI),
                precision=_HI) # (ni,n,n)
        MB = jnp.matmul(jnp.conjugate(u2.T),jnp.matmul(Bjs,u1,precision=_HI),
                precision=_HI) # (nj,n,n)
        return MA,MB
    return jax.vmap(one)(U1,U2)


def _block_contract(MA,MB,kk,aa,bb,facs,dE,energies,delta,cdt,out):
    """out[w,i,j] plus sum_p TA[p,i] TB[p,j] D[p,w], over the pairs
    p = (k,a,b) of one block, TA[p,i] = MA[k,i,a,b], TB[p,j] = MB[k,j,b,a],
    D formed in double and rounded to cdt (see _chi_from_tensors). The
    block is summed in cdt and added to out in double"""
    TA = MA[kk,:,aa,bb] # (P,ni)
    TB = MB[kk,:,bb,aa] # (P,nj)
    def one_frequency(w):
        D = _denominators(facs,dE,w,delta).astype(cdt) # (P,)
        return jnp.matmul((TA*D[:,None]).T,TB,precision=_HI) # (ni,nj)
    return out + jax.lax.map(one_frequency,energies).astype(np.complex128)


_block_contract_jit = jax.jit(_block_contract,static_argnums=(9,))


def _block_length(count,pmax):
    """The padded length of a block of count pairs: pmax for a full block,
    and a power of two, PAIR_PAD_QUANTUM at least, for the last one, so
    that the jit compiles for a few lengths only, whatever the k-point, the
    q and the filling"""
    if count>=pmax: return pmax
    return min(pmax,max(PAIR_PAD_QUANTUM,1<<int(count-1).bit_length()))


def chi_matrix_kmesh_gpu(h,q,nk,energies,Ais,Bjs,temp,delta,
                         chi_prec="single",occupations=None,eigen=None,
                         fdeg=1.0):
    """The response of chiAB_q on the device, the mean over the k-mesh of
    nk, at q, for the operators Ais and Bjs, as (nw,ni,nj) complex128.
    occupations and eigen as in chitk.chiAB.chiAB_q: the LoopOccupations
    of the mean-field loop, which corrects the energies the pairs are
    selected with, and a MeshEigen of h and nk, the diagonalization of the
    mesh shared by several q. fdeg is the weight of a degenerate pair, as
    in gridchi.lindhard_factors.

    The bands come from chitk.gridchi.mesh_bands, the source of the CPU
    grid sum: the bands at k from one diagonalization of the mesh, and for
    a q on the mesh those at k+q too, reindexed; the bands at k+q of a q
    off the mesh, and every band of a mesh above the budget of the host
    cache (gridchi.cache_fits), diagonalized chunk by chunk and dropped.
    The diagonalization runs on the device for a cell of 32 bands or more,
    under the same switch (htk/eigenvectors.py).

    The mesh is summed in chunks of k-points, and the pairs of a chunk in
    blocks, of the sizes chunk_sizes gives for max_memory_gb, so a fine
    mesh never asks the device for more than that. The pairs that survive
    the occupation cutoff of chiAB_matrix, gathered over the whole chunk,
    are contracted in one GEMM per frequency and block, and the blocks are
    summed in double. chi_prec sets the precision of the matrix elements
    and of the GEMM; the eigendecompositions, the occupations, the energy
    denominators and the sum over the blocks stay in double"""
    from .chiAB import PAIR_TOL
    from .gridchi import mesh_bands, mesh_points, lindhard_factors
    _,cdt = _chi_dtypes(chi_prec) # only the tensors and the GEMM are rounded
    energies = np.asarray(energies,dtype=np.float64)
    Ais = np.asarray(Ais)
    Bjs = np.asarray(Bjs)
    n = h.intra.shape[0]
    ni,nj,nw = Ais.shape[0],Bjs.shape[0],len(energies)
    kc,pmax = chunk_sizes(n,ni,nj,nw,len(mesh_points(h,nk)),chi_prec)
    nkp,batches = mesh_bands(h,q,nk,eigen=eigen,batch=kc)
    Ais_d = jnp.asarray(Ais,dtype=cdt)
    Bjs_d = jnp.asarray(Bjs,dtype=cdt)
    energies_d = jnp.asarray(energies) # D is formed in double
    out = jnp.zeros((nw,ni,nj),dtype=np.complex128)
    for _,E1,U1,E2,U2 in batches():
        if occupations is not None: # the levels of the loop, see chiAB_q
            E1 = occupations.energies(E1,temp)
            E2 = occupations.energies(E2,temp)
        fac,dE = lindhard_factors(E1,E2,temp,delta,fdeg) # (k,n,n)
        idx = np.flatnonzero(np.abs(fac)>=PAIR_TOL*delta) # the pairs kept
        if len(idx)==0: continue
        # the chunk padded to kc k-points, so that the jit sees one shape;
        # the padding k-points are zero and no pair indexes them
        U1p = np.zeros((kc,n,n),dtype=cdt) ; U1p[:len(U1)] = U1
        U2p = np.zeros((kc,n,n),dtype=cdt) ; U2p[:len(U2)] = U2
        MA,MB = _chunk_elements(jnp.asarray(U1p),jnp.asarray(U2p),Ais_d,Bjs_d)
        fac,dE = fac.ravel()[idx],dE.ravel()[idx]
        kk,ab = idx//(n*n),idx%(n*n) # the pair (k,a,b)
        aa,bb = ab//n,ab%n
        for p0 in range(0,len(idx),pmax): # blocks of pairs
            sl = slice(p0,p0+pmax)
            c = len(idx[sl])
            P = _block_length(c,pmax)
            def pad(x,dtype): # padding pairs carry fac=0 and add nothing
                y = np.zeros(P,dtype=dtype) ; y[:c] = x[sl] ; return y
            out = _block_contract_jit(MA,MB,
                    jnp.asarray(pad(kk,np.int64)),
                    jnp.asarray(pad(aa,np.int64)),
                    jnp.asarray(pad(bb,np.int64)),
                    jnp.asarray(pad(fac,np.complex128)),
                    jnp.asarray(pad(dE,np.float64)),
                    energies_d,delta,cdt,out)
        del MA,MB # free the chunk before the next one is diagonalized
    return np.array(out,dtype=np.complex128)/nkp # the mean over the mesh
