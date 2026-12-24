from .. import keywords
import numpy as np
from numba import jit,prange
from .. import parallel
from .interaction import interaction_at_q,interaction_at_qs,qkey,regular_mesh


# The terms of the BSE kernel each kernel= option includes, as (direct,
# exchange). Every module that builds the kernel (here, factorize.py,
# convolution.py, qtt.py) reads its options from this one table
_kernel_terms = {"full":(True,True),"direct":(True,False),
        "exchange":(False,True),"none":(False,False)}

# The three blocks of the BSE matrix, resonant, antiresonant and coupling.
# They are matrix symbols, so they stay case-sensitive
_blocks = ("A","Abar","B")


def get_kernel_names():
    """Every value kernel= accepts"""
    return sorted(_kernel_terms)


def kernel_terms(kernel):
    """(direct,exchange): whether kernel= includes the direct (ladder) and
    the exchange (Hartree) term"""
    kernel = keywords.canonical(kernel,_kernel_terms) # any case
    if kernel not in _kernel_terms: raise ValueError("kernel must be one "
            "of %s, got %r"%(", ".join(repr(k) for k in get_kernel_names()),
                kernel))
    return _kernel_terms[kernel]


def qdifference_map(kpoints):
    """Return (qs,iq) where qs is the list of distinct k-k' differences of
    the mesh (modulo a reciprocal lattice vector) and iq[i,j] indexes the
    difference kpoints[i]-kpoints[j] into it.

    The interaction only ever enters the direct kernel through W(k-k'), and
    W(q) is periodic in q (the Bloch phase exp(2 pi i q.d) has integer d),
    so on the regular Gamma-centered mesh geometry.get_kmesh returns there
    are only nk distinct differences rather than nk^2. Fourier transforming
    the interaction once per distinct difference instead of once per pair
    of k-points is what keeps the kernel build from dominating the cost.

    The returned q is the EXACT difference kpoints[i]-kpoints[j], not the
    folded and rounded qkey used to recognize it. qkey rounds to seven
    decimals so it can be a dictionary key, and a mesh whose points are
    not exactly representable at that precision -- any nk that is not a
    power of two, 1/6 = 0.1666667 for instance -- then gets Fourier
    transformed at a q that is off by ~1e-8, which lands in the kernel and
    therefore in the exciton energies. Keeping the exact difference costs
    nothing and makes the kernel independent of the key's precision;
    tests/bse/test_bse_factorize.py is what exposed this, since the
    low-rank factorization uses the mesh points themselves and so
    disagreed with the rounded reference at exactly that size."""
    nk = len(kpoints)
    mesh = regular_mesh(kpoints)
    if mesh is not None:
        # the same map from the multi-indices of the mesh: the class of
        # (i,j) is the point j' whose difference with point 0 matches,
        # k_i - k_j = k_0 - k_j' mod G, and the first occurrence of every
        # class is in row 0, so qs is exactly what the loop below gives,
        # at O(nk^2) integer work instead of nk^2 dictionary lookups (11.7
        # s at 1296 points)
        n = np.array(mesh)[:,None,None] # points per direction
        idx = np.array(np.unravel_index(np.arange(nk),mesh)) # (dim,nk)
        diff = (idx[:,None,:] - idx[:,:,None])%n # idx_j - idx_i
        iq = np.ravel_multi_index(tuple(diff),mesh).astype(np.int64)
        return np.array(kpoints[0] - kpoints,dtype=np.float64),iq
    keys,qs = dict(),[]
    iq = np.zeros((nk,nk),dtype=np.int64)
    for i in range(nk):
        for j in range(nk):
            q = kpoints[i]-kpoints[j]
            key = qkey(q) # fold into [0,1), for recognition only
            if key not in keys:
                keys[key] = len(qs)
                qs.append(np.array(q))
            iq[i,j] = keys[key]
    return np.array(qs),iq


def interaction_tensor(W,g,qs):
    """Return the (nq,norb,norb) array of W(q) for every q in qs"""
    return interaction_at_qs(W,g,qs)


def nonzero_pattern(Wqs,tol=1e-10):
    """Return the (row,col) indices where the interaction is non-zero.

    W(q) = sum_d W(d) exp(2 pi i q.d) has the same sparsity pattern in the
    orbital indices as the real-space interaction, whatever q is, and that
    pattern is typically very sparse -- a Hubbard U only couples the two
    spin components of each site, so 2*nsites entries out of (2*nsites)^2.
    Restricting the kernel's inner contraction to those entries turns its
    cost from O(norb^2) per matrix element into O(nnz).

    An RPA-screened W is the exception: eps^-1 is dense, so screening
    fills the pattern in completely and the direct term costs the full
    O(norb^2) per element again. That is unavoidable (it is what screening
    physically does -- the interaction stops being short ranged), but it
    is worth knowing that turning screening on can slow the kernel build
    down by a large factor on a model whose bare interaction was very
    sparse."""
    mask = np.max(np.abs(Wqs),axis=0)>tol
    rows,cols = np.nonzero(mask)
    return np.array(rows,dtype=np.int64),np.array(cols,dtype=np.int64)


# entries of the pair factors R[n,t] held at once by direct_block, which
# bounds its memory to about 16 bytes times this
_CHUNK_ENTRIES = 2**22


@jit(nopython=True,parallel=True,cache=True)
def direct_block_jit(u1,w2,R,Wv,iq,rows,cols,norm):
    """Generic direct (screened-interaction) block, see direct_block,

      out[m,n] = norm * sum_t L[m,t] Wv[iq[m,n],t] R[n,t]

    with L[m,t] = conj(u1[m,a_t]) w2[m,b_t] built here, one row at a time,
    and R and Wv built by the caller. The product L[m,t] Wv[q,t] is built
    again only when q changes along the row, which is once per k-point of
    the columns, since the pairs of one k-point come together."""
    n1 = u1.shape[0]
    n2 = R.shape[0]
    nnz = rows.shape[0]
    out = np.zeros((n1,n2),dtype=np.complex128)
    for m in prange(n1): # loop over rows, in parallel
        L = np.empty(nnz,dtype=np.complex128) # the factors of row m
        for t in range(nnz):
            L[t] = np.conj(u1[m,rows[t]])*w2[m,cols[t]]
        LW = np.empty(nnz,dtype=np.complex128) # L times the W(q) in use
        qold = -1
        for n in range(n2): # loop over columns
            q = iq[m,n] # which W(q) this matrix element needs
            if q!=qold:
                for t in range(nnz): LW[t] = L[t]*Wv[q,t]
                qold = q
            acc = 0.0+0.0j
            for t in range(nnz): # loop over the non-zero entries of W
                acc = acc + LW[t]*R[n,t]
            out[m,n] = acc*norm
    return out


def direct_block(u1,u2,w1,w2,Wqs,iq,rows,cols,norm):
    """Generic direct (screened-interaction) block,

      out[m,n] = norm * sum_{ab} conj(u1[m,a]) u2[n,a] W_q(m,n)[a,b]
                                 conj(w1[n,b]) w2[m,b]

    All three direct blocks of the BSE (resonant, antiresonant and the
    resonant-antiresonant coupling) have this shape and differ only in
    which electron/hole coefficient array is passed as u1,u2,w1,w2 -- see
    build_blocks.

    The sum runs over the non-zero entries t=(a_t,b_t) of W only, and the
    five factors are grouped in three, conj(u1[m,a]) w2[m,b] of the row,
    u2[n,a] conj(w1[n,b]) of the column and W_q[a,b], each built once
    rather than once per matrix element, which is faster for an
    RPA-screened W, where every entry is non-zero. The columns go in chunks, so that the
    column factors stay bounded on a large pair basis."""
    parallel.set_num_threads() # honor parallel.py's thread configuration
    Wv = np.ascontiguousarray(Wqs[:,rows,cols]) # (nq,nnz)
    u1,w2 = np.ascontiguousarray(u1),np.ascontiguousarray(w2)
    n2 = u2.shape[0]
    out = np.zeros((u1.shape[0],n2),dtype=np.complex128)
    step = max(1,_CHUNK_ENTRIES//max(1,len(rows)))
    for i in range(0,n2,step): # blocks of columns
        R = u2[i:i+step][:,rows]*np.conj(w1[i:i+step][:,cols]) # (n,nnz)
        out[:,i:i+step] = direct_block_jit(u1,w2,R,Wv,
                np.ascontiguousarray(iq[:,i:i+step]),rows,cols,norm)
    return out


# pairs per k-point of the rows from which direct_block_kpoints takes the
# batched route. Measured on one core for a dense W (nnz=256) and for the
# bare U+V1 of a magnon (nnz=112): 16 pairs per k-point give 2.6-3.2x over
# the prange kernel, 8 give 1.5-2x, 6 give 1.2x and 4 give 0.9-1x, because
# the batched route multiplies W(q) into the column factors once per row
# k-point, which costs as much as the matrix product itself when a k-point
# holds only a few pairs
_BATCHED_MIN_PAIRS = 8


def direct_block_kpoints(u1,u2,w1,w2,Wqs,iqk,k1,k2,rows,cols,norm):
    """direct_block for pairs given by their k-points: k1[m] is the mesh
    index of row pair m, k2[n] that of column pair n, and iqk the
    difference map of qdifference_map, so that W(k1[m]-k2[n]) is
    Wqs[iqk[k1[m],k2[n]]].

    When the k-points of the rows hold enough pairs each, this is
    direct_block_batched, otherwise the prange kernel of direct_block. The
    two give the same block to round-off; tests/bse/test_direct_block_batched.py
    checks it."""
    nk1 = len(np.unique(k1))
    if len(k1)>=_BATCHED_MIN_PAIRS*max(1,nk1):
        return direct_block_batched(u1,u2,w1,w2,Wqs,iqk,k1,k2,rows,cols,norm)
    iq = iqk[np.ix_(k1,k2)] # per-pair difference index
    return direct_block(u1,u2,w1,w2,Wqs,iq,rows,cols,norm)


def direct_block_batched(u1,u2,w1,w2,Wqs,iqk,k1,k2,rows,cols,norm):
    """The block of direct_block as one matrix product per k-point of the
    rows, see direct_block_kpoints for k1, k2 and iqk.

    All the row pairs m of one k-point k see the column pair n through the
    same W(k-k2[n]), so

      out[m,n] = sum_t L[m,t] (Wv[iqk[k,k2[n]],t] R[n,t])

    is, for all the rows of k at once, the product of their factors L with
    the column factors R multiplied by W. The rows of a k-point need not be
    contiguous, and every k-point can hold a different number of pairs (the
    spin-flip and metallic masks of spinflip.py give that): each k-point is
    its own product, so there is no padding to a common size. The columns
    go in chunks, as in direct_block, so the column factors stay bounded;
    the per-pair index iq of direct_block, an integer per matrix element, is
    never built."""
    parallel.set_num_threads() # honor parallel.py's thread configuration
    n1,n2,nnz = u1.shape[0],u2.shape[0],len(rows)
    out = np.zeros((n1,n2),dtype=np.complex128)
    if n1==0 or n2==0: return out
    Wv = np.complex128(norm)*Wqs[:,rows,cols] # (nq,nnz), the norm folded in
    order = np.argsort(k1,kind="stable") # the rows grouped by k-point
    ks,starts = np.unique(k1[order],return_index=True)
    ends = np.append(starts[1:],n1)
    groups = [(k,order[s:e]) for (k,s,e) in zip(ks,starts,ends)]
    step = max(1,_CHUNK_ENTRIES//max(1,nnz))
    for i in range(0,n2,step): # blocks of columns
        R = u2[i:i+step][:,rows]*np.conj(w1[i:i+step][:,cols]) # (n,nnz)
        RW = np.empty_like(R) # R times the W(q) of each column
        kc = k2[i:i+step]
        for k,m in groups: # one product per k-point of the rows
            np.take(Wv,iqk[k,kc],axis=0,out=RW,mode="clip") # unbuffered
            RW *= R
            L = np.conj(u1[m][:,rows])*w2[m][:,cols] # (len(m),nnz)
            out[m,i:i+step] = L@RW.T
    return out


def exchange_block(F1,F2,WQ,norm,conjugate=True):
    """Exchange (bare-interaction) block. Unlike the direct term this one
    factorizes: every exchange matrix element involves the interaction at
    the single center-of-mass momentum Q, never at k-k', so the block is
    just a product of the per-pair density form factors F[m,a] =
    conj(electron[m,a])*hole[m,a] with W(Q) between them. No loop over
    pairs is needed, and no numba kernel either.

    conjugate=True gives F1 W(Q) F2^dagger (the resonant and antiresonant
    diagonal blocks), conjugate=False gives F1 W(Q) F2^T (the coupling
    block, whose second index is an antiresonant pair and therefore enters
    unconjugated)."""
    G = F2.conj().T if conjugate else F2.T
    return norm*(F1@WQ@G)


def build_blocks(pb,W,Wx=None,kernel="full",blocks=("A","Abar","B")):
    """Return (A,Abar,B), the three blocks of the BSE matrix at pb.Q.

      A     resonant block,        A[m,m']    = dE_m delta + X - D
      Abar  antiresonant block,    Abar[n,n'] = dEA_n delta + X - D
      B     coupling block,        B[m,n]     = X - D

    with the direct term D built from W(k-k') and the exchange term X from
    W(Q), following the standard localized-orbital BSE of the Xatu code
    (arXiv:2307.01572) generalized to the full (non-Tamm-Dancoff) problem.
    Signs follow the Casida convention A = dE + X - D, so the direct term
    binds and the exchange term (which is the only one surviving if the
    direct term is switched off) reproduces the RPA.

    W is the interaction of the DIRECT (ladder) term and Wx that of the
    EXCHANGE (Hartree / local-field) one. Wx=None means "the same as W",
    which is the bare-interaction, time-dependent-Hartree-Fock case and
    what every caller wanted before screening existed. They differ as soon
    as the direct term is screened: the standard GW-BSE construction pairs
    a screened W in the ladder with the BARE interaction in the exchange
    term, because screening the exchange term as well would resum the same
    RPA bubbles a second time (and, incidentally, would destroy the
    kernel="exchange" cross-check against chitk/rpa.py).

    Either of them can also be the list of (W,R) spin-frame channels of an
    exchange interaction (interaction.interaction_channels), whose kernel is
    the sum of the ones of the channels.

    kernel selects which terms are included:
      "full"     both, i.e. time-dependent Hartree-Fock on top of the mean
                 field -- the physical choice
      "direct"   ladder only (no exchange): no singlet/triplet splitting
      "exchange" Hartree only: this is exactly the RPA, and is what
                 tests/bse cross-checks against chitk.rpa's independent
                 frequency-scan implementation. NOTE this term never uses
                 the screened interaction, so screening has no effect here
      "none"     no interaction: eigenvalues collapse onto the
                 independent-particle transition energies

    blocks names the blocks that are built, the others come back as None:
    the Tamm-Dancoff problem reads A alone and asks for ("A",).
    """
    want = {b: (b in blocks) for b in _blocks}
    if Wx is None: Wx = W # exchange defaults to the direct interaction
    direct,exchange = kernel_terms(kernel)
    if not hasattr(Wx,"at") and not (direct and hasattr(W,"at")):
        # real-space dictionaries: each block is exactly a diagonal plus a
        # fixed number of rank-one terms (factorize.py), so it is one
        # matrix product, where the loop below does O(nnz) scalar work per
        # element (3.5 s against a few ms at npair=1024 on the honeycomb
        # lattice with V1 and V2). The loop stays for a tabulated W in the
        # direct term; W does not enter without it
        from .factorize import KernelFactorization
        return tuple(KernelFactorization(pb,W,Wx=Wx,kernel=kernel,
                block=b).to_dense() if want[b] else None
                for b in _blocks)
    g = pb.geometry
    norm = 1.0/len(pb.kpoints) # 1/N, N the number of unit cells
    A = np.diag(pb.dE).astype(np.complex128) if want["A"] else None
    Abar = np.diag(pb.dEA).astype(np.complex128) if want["Abar"] else None
    B = np.zeros((pb.npair,pb.npair),dtype=np.complex128) if want["B"] \
            else None
    if exchange: # exchange (Hartree) term
        WQ = interaction_at_q(Wx,g,pb.Q) # W(+Q), the BARE interaction
        WmQ = np.conj(WQ) # W(-Q); W(d) is real, so this is the same as
        # interaction_at_q(W,g,-pb.Q), just without a second Fourier sum
        Fr = np.conj(pb.el)*pb.ho # resonant density form factors
        Fa = np.conj(pb.elA)*pb.hoA # antiresonant density form factors
        # NOTE the antiresonant block takes W(-Q), not W(+Q). Its pair
        # densities run the other way round -- the resonant pair puts the
        # electron at k+Q and the hole at k, the antiresonant one the hole
        # at k+Q and the electron at k -- so its lattice sum picks up
        # exp(-i Q.d) instead of exp(+i Q.d). W(Q) is Hermitian but not
        # real once the interaction reaches beyond the unit cell, so
        # W(-Q) = conj(W(Q)) genuinely differs from W(Q) there, and using
        # W(Q) for both silently gives wrong energies at finite Q for any
        # extended (V1, V2, ... ) interaction while staying exactly right
        # for a purely onsite Hubbard U. tests/bse/test_bse_supercell.py
        # is what separates the two cases.
        if want["A"]: A = A + exchange_block(Fr,Fr,WQ,norm)
        if want["Abar"]: Abar = Abar + exchange_block(Fa,Fa,WmQ,norm)
        if want["B"]: B = B + exchange_block(Fr,Fa,WQ,norm,conjugate=False)
    if direct: # direct (screened) term, W(k-k')
        qs,iqk = qdifference_map(pb.kpoints)
        Wqs = interaction_tensor(W,g,qs)
        rows,cols = nonzero_pattern(Wqs)
        k = pb.kindex # k-point of every pair
        args = (Wqs,iqk,k,k,rows,cols,norm)
        if want["A"]: A = A - direct_block_kpoints(pb.el,pb.el,pb.ho,pb.ho,
                                                   *args)
        if want["Abar"]: Abar = Abar - direct_block_kpoints(pb.elA,pb.elA,
                                    pb.hoA,pb.hoA,*args)
        if want["B"]: B = B - direct_block_kpoints(pb.el,pb.hoA,pb.elA,
                                                   pb.ho,*args)
    return A,Abar,B
