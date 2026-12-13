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


def _chi_from_tensors(TA,TB,facs,dE,energies,delta,cdt):
    """out[w] = (TA*D[:,w]) @ TB.T, mapped over the frequency axis.

    D is formed in double precision and only then rounded to cdt, the
    precision of the GEMM, as chiAB.chiAB_matrix and
    pairchijax._chi_from_tensor do: dE-w is a near cancellation right
    where the response is large, and rounding dE and w to float32 first
    gives an error of about 6e-8*max|dE|/delta. Forming D is O(P) against
    the GEMM's O(ni*nj*P)."""
    def one_frequency(w):
        D = (facs/(dE - w + 1j*delta)).astype(cdt) # (P,)
        return jnp.matmul(TA*D,TB.T,precision=_HI) # (ni,nj)
    return jax.lax.map(one_frequency,energies) # (nw,ni,nj)


_chi_from_tensors_jit = jax.jit(_chi_from_tensors,static_argnums=(6,))


def chiAB_matrix_gpu(ws1,es1,ws2,es2,energies,Ais,Bjs,temp,delta,
                     pair_pad=None,chi_prec="single"):
    """Drop-in replacement for chiAB.chiAB_matrix: same arguments, same
    (nw,ni,nj) complex128 return value (with chi_prec="double" also the
    same arithmetic). Provided so the two can be diffed on identical
    input; production calls should use chi_matrix_kmesh_gpu, which keeps
    the whole k-mesh on the device."""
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


def chi_matrix_kmesh_gpu(hks1,hks2,energies,Ais,Bjs,temp,delta,
                         pair_pad=None,chi_prec="single",occupations=None):
    """Full k-mesh response, averaged over k, without returning to the
    host in between. occupations: None, or the LoopOccupations of the
    mean-field loop (see chitk.chiAB.chiAB_q), which corrects the host
    copies of the eigenvalues the pair plan is built from.

    hks1[ik], hks2[ik] are H(k) and H(k+q) for every k of the mesh. The
    eigendecompositions are done once as a single batched eigh; the pair
    plan is built for every k first so that one padded length covers the
    whole mesh, which is what keeps the kernel compiled exactly once.

    chi_prec sets the precision of the operator tensors and of the GEMM,
    which is where the time goes. The eigendecompositions, the pair plan,
    the energy denominators and the k-sum stay in double precision either
    way: they are cheap, and doing
    them in double keeps single precision's error at the rounding of the
    contraction rather than compounding it with eigenvector error."""
    _,cdt = _chi_dtypes(chi_prec) # only the tensors and the GEMM are rounded
    hks1 = jnp.asarray(hks1)
    hks2 = jnp.asarray(hks2)
    es1k,wsk1 = jnp.linalg.eigh(hks1) # batched over the mesh
    es2k,wsk2 = jnp.linalg.eigh(hks2)
    es1k_h = np.array(es1k) # occupations/pair selection are host-side
    es2k_h = np.array(es2k)
    if occupations is not None: # the levels of the loop, see chiAB_q
        es1k_h = occupations.energies(es1k_h,temp)
        es2k_h = occupations.energies(es2k_h,temp)
    nk = hks1.shape[0]
    if pair_pad is None: # one padded length for the whole mesh
        n = hks1.shape[1]
        counts = []
        for ik in range(nk):
            fac,_ = _pair_factors(es1k_h[ik],es2k_h[ik],temp,delta)
            counts.append(int(np.sum(pair_survivors(fac,delta))))
        pair_pad = int(np.ceil(max(max(counts),1)/PAIR_PAD_QUANTUM)
                       *PAIR_PAD_QUANTUM)
        pair_pad = min(pair_pad,n*n)
    Ais = jnp.asarray(Ais,dtype=cdt)
    Bjs = jnp.asarray(Bjs,dtype=cdt)
    energies = jnp.asarray(energies,dtype=np.float64) # D is formed in double
    out = None
    for ik in range(nk): # loop over k, everything stays on the device
        idx_ab,idx_ba,facs,dE = pair_plan(es1k_h[ik],es2k_h[ik],temp,delta,
                                          pair_pad=pair_pad)
        # eigenvectors come back as columns; the kernel wants states as rows
        ws1 = wsk1[ik].T.astype(cdt)
        ws2 = wsk2[ik].T.astype(cdt)
        TA,TB = _gathered_operator_tensors(ws1,ws2,Ais,Bjs,
                                           jnp.asarray(idx_ab),
                                           jnp.asarray(idx_ba))
        chik = _chi_from_tensors_jit(TA,TB,
                                     jnp.asarray(facs,dtype=np.complex128),
                                     jnp.asarray(dE,dtype=np.float64),
                                     energies,delta,cdt)
        # the k-sum accumulates in double even when the GEMM ran in single,
        # as in pairchijax: a single precision accumulator drifts with the
        # size of the mesh
        chik = chik.astype(np.complex128)
        out = chik if out is None else out + chik
    return np.array(out/nk,dtype=np.complex128) # mean over the mesh, as the CPU path
