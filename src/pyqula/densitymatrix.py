from __future__ import print_function, division
import numpy as np
from numba import jit
from . import parallel
from .kpointstk.kmesh import filling_nk

delta_dm = 1e-6 # default energy smearing for density matrix
# ds not None does not use it yet

def nonzero_smearing(delta):
    """delta, or 1e-15 when it is zero: the occupation 1/(1+exp(e/delta))
    of a level exactly at the Fermi energy is 0/0 at delta=0, a NaN in
    every entry it reaches, so a zero smearing stands for a very small
    one, the T=0 limit. Every route that builds the occupations from a
    smearing applies it at its entry."""
    return 1e-15 if delta==0. else delta

dm_mode = "accumulate" # default mode to compute density matrix

# accumulate is the new mode, it may be worth checking
# if it yields the same results as simultaneous

def step_smearing(h):
    """The energy smearing that stands for the step of T=0: delta_dm, in
    units of the largest hopping of h when that is below one
    (multicell.hopping_scale)"""
    from .multicell import hopping_scale
    return delta_dm*min(1.,hopping_scale(h) or 1.) # 1 for a zero h

def default_smearing(h):
    """The energy smearing a density matrix of h is built with when the
    caller does not give one: the temperature of the self-consistent loop
    that produced h (stored as h.temperature next to h.nk), or, for any
    other Hamiltonian, step_smearing, delta_dm in units of its largest
    hopping when that is below one. So the density matrix of a
    Hamiltonian in a small unit of energy is the one of the same
    Hamiltonian in units of its hopping, where an absolute delta_dm would
    be a finite temperature.

    A converged Hamiltonian has its zero of energy at the chemical
    potential the loop found at its own T, and that zero is only exact at
    that T: two states degenerate with the Fermi level (the +k_F and -k_F
    states of a chain whose electron count is even on the mesh) sit
    roughly T*exp(-spacing/T) below it, not at it. Read at a smearing much
    smaller than that offset, both are counted as fully occupied, one
    electron too many on the mesh, while at the loop's own T they share
    the electron as the loop did."""
    T = getattr(h,"temperature",0.) # absent on pickles that predate it
    if T is not None and T>0.: return T
    return step_smearing(h)

def full_dm(h,T=None,dm_mode=dm_mode,delta=None,nk=None,default_nk=None,
        **kwargs):
    """Compute the full density matrix.

    INDEX CONVENTION, which is not the textbook one: this returns

        dm[i,j] = sum_occ conj(psi_i) psi_j

    i.e. the TRANSPOSE of the usual rho[i,j] = sum_occ psi_i conj(psi_j).
    Contracting it directly therefore gives Tr(dm@A) = <A^T> = <A*>, which
    equals <A> for a real operator (the density, sx, sz, a projector) and
    has the OPPOSITE SIGN for a purely imaginary one -- sy, the valley
    operator, any current/velocity operator i[H,r]. Transpose first:
    Tr(dm.T@A). spectrum.ev and vev.get_dm_vev do; getting this wrong is
    invisible in every single-axis test and shows up only as a reflected
    vector for a generic direction.

    The convention is not changed here because the mean-field machinery is
    built around it: scftk/densitydensity.py's normal-term kernels,
    magnetism.compute_magnetization (which reads the matrix elements
    directly and is correct as written) and restricted_dm (which swaps its
    indices to compensate) all depend on it, as does everything the SCF
    loops do with h.get_density_matrix(ds=...).

    nk is the k-mesh. By default it is the one of the mean-field loop or of
    the set_filling that produced h, where h holds its filling, and for any
    other Hamiltonian the default of set_filling (kpointstk.kmesh.filling_nk,
    temperaturetk.occupations.readout_nk). A routine
    that contracts the density matrix with an operator gives its own
    default_nk, which replaces both the default and the mesh of set_filling.

    After a mean field with integration="triangle" or "qtci", the density
    matrix on the mesh of the loop is integrated over the simplices as in
    the loop, so it is the one of the loop
    (temperaturetk.occupations.loop_simplex). Any other one is the sum over
    the k-points of the mesh nk, and without nk this mesh is then at least
    as fine as the default without a loop.
    """
    # T is forwarded below as full_dm_accumulate's `delta`, the same
    # smearing under another name, so a caller who spelled it `delta` --
    # the name the rest of the library uses -- collided with it and got
    # "got multiple values for keyword argument 'delta'". Accept the
    # alias, and refuse the ambiguity loudly if both are given.
    if delta is not None:
        if T is not None:
            raise TypeError("full_dm got both T="+str(T)+" and delta="
              +str(delta)+", which are the same energy smearing under two "
              +"names; pass only one")
        T = delta
    # no smearing given: the T a self-consistent h was converged at, so the
    # observables read the occupations the loop converged, else delta_dm
    if T is None: T = default_smearing(h)
    # the occupations of the loop that produced h, at this T, so that a
    # level the loop filled in part keeps its fraction (see
    # temperaturetk.occupations); before nonzero_smearing, so that T=0
    # reaches the closed form of the step. Not with a Fermi level or a
    # shell of the caller, which set the occupations themselves
    occupations = None
    if np.all(np.asarray(kwargs.get("fermi",0.))==0.) and \
            kwargs.get("shell") is None:
        from .temperaturetk.occupations import (loop_occupations,
                loop_simplex_dm,partly_filled_normal_state,
                nambu_density_matrix)
        # a loop that integrated over the simplices of its mesh is read
        # with the same weights, on that mesh, by both modes. A keyword or
        # a mode that neither of them takes goes on to its error below
        if dm_mode in ("accumulate","simultaneous") and \
                set(kwargs)<={"ds","fermi","shell","batch_size"}:
            ds = kwargs.get("ds")
            dm = loop_simplex_dm(h,[(0,0,0)] if ds is None else ds,T=T,
                    nk=nk)
            if dm is not None: return dm[(0,0,0)] if ds is None else dm
        # a Nambu h without pairing takes them from its electrons
        h0,_ = partly_filled_normal_state(h,T)
        if h0 is not None:
            dm = full_dm(h0,T=T,dm_mode=dm_mode,nk=nk,default_nk=default_nk,
                    **kwargs)
            if kwargs.get("ds") is None:
                return nambu_density_matrix({(0,0,0):dm})[(0,0,0)]
            return nambu_density_matrix(dm)
        occupations = loop_occupations(h,T)
    from .temperaturetk.occupations import readout_nk
    if default_nk is None: nk = readout_nk(h,nk,filling_nk(h))
    else: nk = readout_nk(h,nk,default_nk,charge=False)
    kwargs["nk"] = nk
    T = nonzero_smearing(T) # just very small
    if dm_mode=="accumulate":
        return full_dm_accumulate(h,delta=T,occupations=occupations,
                **kwargs)
    elif dm_mode=="simultaneous":
        # the accumulate-only keywords (batch_size, dense_fraction, ...)
        # would otherwise fail inside full_dm_simultaneous, with a message
        # that names neither full_dm nor the dm_mode that rules them out
        import inspect
        accepted = [p for p in inspect.signature(full_dm_simultaneous).parameters
                    if p not in ("h","delta","occupations")]
        extra = [k for k in kwargs if k not in accepted]
        if extra:
            raise TypeError("full_dm(dm_mode='simultaneous') does not take "
                +", ".join(extra)+"; it accepts "+", ".join(accepted)
                +", and the other keywords belong to dm_mode='accumulate'")
        return full_dm_simultaneous(h,delta=T,occupations=occupations,
                **kwargs)
    else:
        raise ValueError("unknown dm_mode; the density matrix accepts "
                "'accumulate' and 'simultaneous'")

# it may be worth to implement some adaptive integration with quad_vec

def kpoint_batch(n,batch_size=None):
    """The number of k-points diagonalized together for a Hamiltonian of
    dimension n: batch_size when given, else as many as fit 2^18 matrix
    entries (4 MB of H(k)), and at least 16. Each batch is one call to the
    parallel diagonalization and one to the density-matrix kernels, whose
    overhead dominated a small cell: 25 batches of 16 4x4 matrices were
    half of an iteration of the honeycomb mean field at nk=20"""
    if batch_size is not None: return batch_size
    return max(16,2**18//max(n*n,1))


def full_dm_accumulate(h,nk=10,fermi=0.0,
        delta=delta_dm,
        ds=None,batch_size=None,shell=None,occupations=None):
    """Compute the full density matrix by adding the
    contributions to the matrix kpoint by kpoint. K-points are processed
    in batches: each batch is diagonalized in parallel across numba
    threads (see htk.eigenvectors.parallel_diagonalization), then every
    kpoint's density-matrix contribution is computed in parallel too
    (see dmtk.fulldm.full_dm_batch_vectorized) and pooled with a single
    sum at the end of the batch -- no interprocess communication anywhere
    in this function, unlike parallel.pcall, so it scales with the number
    of threads instead of being dominated by IPC overhead. batch_size
    bounds how many k-points' eigenvectors are held in memory at once,
    keeping the memory footprint low regardless of how dense the k-mesh
    is; None sizes it to the matrix, see kpoint_batch.

    Under pyqula.gpu.set_gpu(True) this instead goes to dmtk/fulldmjax.py,
    which keeps the whole calculation on the device: the eigenvectors are
    the largest array here and they exist only to be summed away, so
    sending them back to the host -- once per SCF iteration -- is the part
    worth removing. What comes back is the finished (n,n) density matrix
    per direction, whatever the k-mesh. batch_size does not apply there;
    that route chunks the mesh itself, against the device's memory.

    A non-Hermitian Hamiltonian (h.non_hermitian) gets its biorthogonal
    density matrix instead, see biorthogonal_dm, always on the CPU.

    shell: None, or a scftk.superscf.ShellFilling for a Bogoliubov-de
    Gennes h at a filling, which fills the shell of levels at zero energy
    in part when the charge misses the requested one. While
    the pairing lives, shell.start says so and the density matrix is the
    one without shell. Once it has died, the shell takes the eigenpairs
    of the k-points with levels in it. On the device route the density
    matrix stays on the device, and when it misses the charge the shell
    finds its k-points from one more pass of eigenvalues there and
    diagonalizes again only those, on the host.

    occupations: None, or the temperaturetk.occupations.LoopOccupations
    of the loop that produced h (full_dm passes it), whose energies()
    replace es-fermi, so that a level the loop filled in part keeps its
    occupation. It takes the host route, since the device route takes a
    scalar Fermi level."""
    delta = nonzero_smearing(delta) # a level at the Fermi energy, see there
    if h.non_hermitian: # left and right eigenvectors, see biorthogonal_dm
        return biorthogonal_dm(h,ds=ds,nk=nk,fermi=fermi,delta=delta)
    from .htk.eigenvectors import peigh_bloch, bloch_on_gpu
    hk = h.get_hk_gen() # get the Hamiltonian generator
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # get the mesh
    fac = 1./len(ks) # normalization
    bloch = bloch_on_gpu(hk) # the device route, where it is worth taking
    if occupations is not None: bloch = None # one readout, on the host
    if shell is not None and not shell.start(h,delta,len(ks)): shell = None
    if shell is not None: from scipy.special import expit
    if bloch is not None:
        # everything stays on the device: the eigenvectors are the biggest
        # array here and they exist only to be summed away, so they never
        # come back to the host (see dmtk/fulldmjax.py)
        from .dmtk.fulldmjax import full_dm_gpu
        dirs = [[0.,0.,0.]] if ds is None else ds # the undirected dm is d=0
        dm = fac*full_dm_gpu(bloch[0],bloch[1],ks,dirs,fermi=fermi,delta=delta)
        outd = {tuple(d): dm[i] for (i,d) in enumerate(dirs)}
        if shell is not None and not shell.held_already(outd):
            # the k-points of the shell, and their eigenpairs on the host
            from .htk.eigenvectors import (peigvalsh_bloch, hk_matrix_batch,
                    parallel_diagonalization)
            es = np.asarray(peigvalsh_bloch(hk,ks))-fermi
            sel = np.nonzero(np.any(np.abs(es)<shell.tol,axis=1))[0]
            if len(sel)>0:
                e2,v2 = parallel_diagonalization(hk_matrix_batch(hk,ks[sel]))
                e2 = np.asarray(e2)-fermi
                shell.collect(ks[sel],e2,np.asarray(v2),expit(-e2/delta))
            shell.fill(outd)
        if ds is None: return outd[(0.,0.,0.)] # the single array
        return outd
    dm = None # accumulator, one slot per batch
    batch_size = kpoint_batch(h.intra.shape[0],batch_size)
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
        kbatch = ks[i0:i0+batch_size]
        # peigh_bloch densifies every H(k): hk(k) is sparse for an
        # is_sparse Hamiltonian, and np.array of those gives an object
        # array that the numba kernels below reject with an opaque
        # TypingError (this path diagonalizes fully anyway)
        es_batch,vs_batch = peigh_bloch(hk,kbatch) # diagonalize in parallel
        if occupations is None: es_batch = es_batch-fermi # substract fermi energy
        else: es_batch = occupations.energies(es_batch,delta) # of the loop
        if ds is None:
            contribs = full_dm_batch_vectorized(es_batch,vs_batch,delta=delta) # one per kpoint, in parallel
            batch_total = np.sum(contribs,axis=0) # pool the batch's contributions
        elif len(ds)==1: # one direction, its phase in the kernel
            contribs = full_dm_batch_d_vectorized(es_batch,vs_batch,kbatch,
                    np.array(ds[0],dtype=np.float64),delta=delta) # one per kpoint, in parallel
            batch_total = np.sum(contribs,axis=0)[None,:,:] # pool the batch
        else: # every direction from the projectors of the batch
            batch_total = _phase_sum(es_batch,vs_batch,kbatch,ds,delta)
        if shell is not None: # the occupations of the kernels above
            occ = expit(-es_batch/delta)
            shell.collect(kbatch,es_batch,vs_batch,occ)
        dm = batch_total if dm is None else dm+batch_total # pool across batches
    dm = dm*fac # renormalize
    if ds is None:
        if shell is not None: dm = shell.fill({(0,0,0): dm})[(0,0,0)]
        return dm # return the single array
    else: # if ds were given
        outd = dict() # dictionary
        for i in range(len(ds)): outd[tuple(ds[i])] = dm[i,:,:] # as dictionary
        if shell is not None: shell.fill(outd) # the shell at zero energy
        return outd
    


def full_dm_accumulate_sparse(h,pairs,nk=10,fermi=0.0,
        delta=delta_dm,batch_size=None,dense_fraction=0.01,collinear=False,
        sparse_output=False):
    """Sparse-position counterpart of full_dm_accumulate: for each
    direction, only computes the (row,col) entries listed in pairs[d]
    instead of the full (n,n) matrix (see dmtk.fulldm.full_dm_batch_d_sparse
    and scftk.spinspin._build_sparse_pairs for why this is safe
    -- a short-range interaction matrix v[d] is mostly zero, so most of a
    full (n,n) density matrix at that direction is never read downstream).
    Still returns a dense {direction: (n,n)} dict, zero everywhere except
    at the requested pairs (or fully populated, for a direction that fell
    back to the dense kernel -- see dense_fraction), so it is a drop-in
    replacement for full_dm_accumulate(...,ds=list(pairs)) wherever only
    those entries are consumed -- used only by
    scftk.spinspin._run_anisotropic_scf (Jinteraction/
    VJinteraction's shared SCF core), not by the generic (Vinteraction/
    SzSz/SxSx/SySy) path, which still gets the full matrix via
    full_dm_accumulate.

    dense_fraction: per-direction fallback threshold. full_dm_batch_d_sparse
    does asymptotically less work than the dense (n,n)@(n,n) matmul
    (full_dm_batch_d_vectorized) for a truly sparse direction, but it is a
    gather + elementwise-multiply-and-reduce, not a BLAS call, so its
    per-entry constant is much worse than a matmul's -- measured on a
    196-orbital system, the sparse kernel is ~7x *slower* than the dense
    one at 8.8% of n^2 requested entries (a common density for a bond
    direction that happens to fold entirely within one cell, e.g.
    second-neighbor bonds in a compact supercell) despite doing an order of
    magnitude fewer FLOPs, and the crossover is around 1-2% of n^2. Below
    dense_fraction*n^2 requested entries for a direction, use the sparse
    kernel and scatter its output into the (initially zero) container;
    above it, just run the dense kernel for that direction and keep its
    full result -- strictly more information than requested, but correct
    and, past the crossover, cheaper too.

    A non-Hermitian Hamiltonian gets the full biorthogonal density matrix
    of every direction in pairs, see biorthogonal_dm.

    collinear: diagonalize each spin alone, see
    full_dm_accumulate_sparse_with_fermi.

    sparse_output: return {direction: csr_matrix} holding the entries of
    pairs only, see PairAccumulator."""
    delta = nonzero_smearing(delta) # a level at the Fermi energy, see there
    if collinear: _require_collinear_route(h)
    if h.non_hermitian: # every entry, which is more than was asked for
        dm = biorthogonal_dm(h,ds=list(pairs),nk=nk,fermi=fermi,
                delta=delta)
        return _dense_at_pairs(dm,pairs) if sparse_output else dm
    from .htk.eigenvectors import peigh_bloch,peigh_bloch_spin_blocks
    hk = h.get_hk_gen() # get the Hamiltonian generator
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # get the mesh
    n = h.intra.shape[0]
    acc = PairAccumulator(pairs,n,dense_fraction,collinear=collinear,
            sparse_output=sparse_output)
    batch_size = kpoint_batch(h.intra.shape[0],batch_size)
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
        kbatch = ks[i0:i0+batch_size]
        # peigh_bloch densifies every H(k): hk(k) is sparse for an
        # is_sparse Hamiltonian, and np.array of those gives an object
        # array that the numba kernels below reject with an opaque
        # TypingError (this path diagonalizes fully anyway)
        if collinear: # each spin alone, see _accumulate_dm_spin_blocks
            es_batch,vs_batch = peigh_bloch_spin_blocks(hk,kbatch)
        else:
            es_batch,vs_batch = peigh_bloch(hk,kbatch) # in parallel
        acc.add(es_batch-fermi,vs_batch,kbatch,delta) # minus the Fermi energy
    return acc.result(1./len(ks)) # normalized


def _require_collinear_route(h):
    """Refuse collinear=True where the density matrix is not built from
    the eigenvectors of each spin: a non-Hermitian Hamiltonian, whose
    density matrix is the biorthogonal one, and the device, which takes
    the hoppings and not H(k)"""
    from . import gpu
    if h.non_hermitian:
        raise NotImplementedError("collinear=True is not built for a "
            "non-Hermitian Hamiltonian, whose density matrix comes from "
            "the left and right eigenvectors of the full matrix; drop "
            "collinear=True")
    if gpu.get_gpu():
        raise NotImplementedError("collinear=True is not built on the "
            "device: under pyqula.gpu.set_gpu(True) the full H(k) is "
            "diagonalized there; drop collinear=True, or call "
            "pyqula.gpu.set_gpu(False)")


def _spin_pairs(pairs):
    """The entries of pairs that stay within one spin, for each spin. pairs
    is {direction: (rows,cols)} in the spinful index 2i+s. The output is a
    list of two such dictionaries, one per spin s, with the indices of the
    orbitals, i. An entry between spin up and spin down is in neither: in
    a collinear state it is exactly zero"""
    out = []
    for s in (0,1):
        ps = dict()
        for d,(rows,cols) in pairs.items():
            sel = (rows%2==s)&(cols%2==s)
            ps[d] = (rows[sel]//2,cols[sel]//2)
        out.append(ps)
    return out


def _accumulate_dm_spin_blocks(outd,spin_pairs,dense_fraction,es,vs,kbatch,
        delta):
    """_accumulate_dm_batch for the eigenstates of each spin alone, as
    htk.eigenvectors.peigh_spin_blocks returns them: es of shape (2,nb,N)
    and vs of shape (2,nb,N,N). The density matrix of spin s goes into the
    entries of outd with both indices of that spin, outd[d][s::2,s::2],
    and the entries between the two spins are left at zero. Each kernel
    then works on matrices of half the size: on 1296 states the
    accumulation of a Hubbard mean field was 4 times cheaper than with the
    eigenvectors of H(k). outd can also be a list of two containers, one
    per spin and in the indices of the orbitals, as PairAccumulator keeps
    them for a sparse output"""
    N = es.shape[-1]
    for s in (0,1):
        if isinstance(outd,list): sub = outd[s] # one container per spin
        else: sub = {d: outd[d][s::2,s::2] for d in outd} # views, in place
        _accumulate_dm_batch(sub,spin_pairs[s],dense_fraction*N*N,es[s],
                vs[s],kbatch,delta)


def _phase_sum(es_batch,vs_batch,kbatch,ds,delta):
    """The contribution of one k-batch to the density matrix of each
    direction of ds, as an (nd,n,n) array. The phase exp(2 pi i k.d) is a
    number at each k, so the occupied projector P_k of each k-point is
    built once, and each direction is the sum over k of its phase times
    P_k, instead of one (n,n)@(n,n) product per direction and k-point. On
    196 orbitals at 36 k-points the whole density matrix was 1.5 times
    faster with 3 directions, 2.6 with 9 and 6 with 25, the same to 1e-16.
    The projectors are the (nb,n,n) array the one-direction kernel also
    allocates, and each k-point writes its own slot, so the result does
    not depend on the number of threads"""
    projectors = full_dm_batch_vectorized(es_batch,vs_batch,delta=delta) # (nb,n,n), in parallel
    dvecs = np.array(ds,dtype=np.float64).reshape(-1,3)
    phases = np.exp(2j*np.pi*(np.asarray(kbatch)@dvecs.T)) # (nb,nd)
    return np.tensordot(phases.T,projectors,axes=(1,0)) # (nd,n,n)


def _accumulate_dm_batch(outd,pairs,threshold,es_batch,vs_batch,kbatch,delta):
    """Add one k-batch's contribution to outd (in place), choosing the
    sparse or dense kernel per direction -- the shared per-batch step of
    full_dm_accumulate_sparse and full_dm_accumulate_sparse_with_fermi.
    Two or more dense directions share the projectors of the batch, see
    _phase_sum. outd[d] of a direction that takes the sparse kernel is
    the (n,n) matrix, filled at its pairs, or a one-dimensional array of
    the values at pairs[d], in their order (PairAccumulator)."""
    dense = [d for d,(rows,cols) in pairs.items() if len(rows)>threshold]
    if len(dense)>1: # the projectors of the batch, once for all of them
        totals = _phase_sum(es_batch,vs_batch,kbatch,dense,delta)
        for d,m in zip(dense,totals): outd[d] += m # pool the batch
    for d,(rows,cols) in pairs.items():
        npairs = len(rows)
        if npairs==0: continue # nothing requested in this direction
        if npairs>threshold: # dense direction: the plain matmul wins
            if len(dense)>1: continue # added above
            contribs = full_dm_batch_d_vectorized(es_batch,vs_batch,kbatch,
                    np.array(d,dtype=np.float64),delta=delta)
            outd[d] += np.sum(contribs,axis=0) # pool the batch
        else:
            contribs = full_dm_batch_d_sparse(es_batch,vs_batch,kbatch,
                    np.array(d,dtype=np.float64),rows,cols,delta=delta)
            total = np.sum(contribs,axis=0) # pool the batch
            if outd[d].ndim==1: outd[d] += total # the values at the pairs
            else: outd[d][rows,cols] += total


def _dense_at_pairs(dm,pairs):
    """The entries pairs = {direction: (rows,cols)} of the dense matrices
    dm, as csr matrices"""
    from scipy.sparse import csr_matrix
    return {d: csr_matrix((np.asarray(dm[d])[rows,cols],(rows,cols)),
        shape=np.shape(dm[d])) for d,(rows,cols) in pairs.items()}


class PairAccumulator():
    """The density matrix at the entries pairs = {direction: (rows,cols)}
    of a Hamiltonian of dimension n, added up batch by batch of k-points:
    add() takes the eigenpairs of a batch and result() returns the sum
    times a factor. It is the container shared by
    full_dm_accumulate_sparse and full_dm_accumulate_sparse_with_fermi.

    sparse_output=False keeps an (n,n) matrix per direction, zero away
    from the pairs, and result() returns those. sparse_output=True keeps
    only the values at the pairs, and result() returns csr matrices that
    hold exactly those entries, with the same numbers bit for bit. A
    mean-field loop that stores its density matrix sparse then allocates
    no (n,n) matrix here. On 1296 states with 2592 pairs, an (n,n) matrix
    is 27 MB that the normalization alone has to walk. A direction above
    dense_fraction still takes the dense kernel: its (n,n) matrix is
    computed whole, and result() reads it at the pairs.

    collinear=True takes the eigenpairs of each spin alone, of shapes
    (2,nb,N) and (2,nb,N,N), see _accumulate_dm_spin_blocks. The entries
    of pairs between spin up and spin down are then exactly zero: the
    (n,n) matrix has a zero there and the csr matrix does not store
    them."""
    def __init__(self,pairs,n,dense_fraction,collinear=False,
            sparse_output=False):
        self.pairs,self.n,self.dense_fraction = pairs,n,dense_fraction
        self.collinear,self.sparse_output = collinear,sparse_output
        self.threshold = dense_fraction*n*n
        if collinear: self.spin_pairs = _spin_pairs(pairs)
        if not sparse_output:
            self.outd = {d: np.zeros((n,n),dtype=np.complex128)
                    for d in pairs}
        elif collinear: # one container per spin, on its orbitals
            N = n//2
            self.outd = [self._values(ps,N,dense_fraction*N*N)
                    for ps in self.spin_pairs]
        else: self.outd = self._values(pairs,n,self.threshold)
    @staticmethod
    def _values(pairs,n,threshold):
        """The values at the pairs of each direction, or its (n,n) matrix
        when it takes the dense kernel (_accumulate_dm_batch)"""
        return {d: np.zeros((n,n) if len(rows)>threshold else len(rows),
            dtype=np.complex128) for d,(rows,cols) in pairs.items()}
    def add(self,es,vs,kbatch,delta):
        """Add the batch of k-points kbatch, with energies es measured
        from the Fermi energy and eigenvectors vs"""
        if self.collinear:
            _accumulate_dm_spin_blocks(self.outd,self.spin_pairs,
                    self.dense_fraction,es,vs,kbatch,delta)
        else:
            _accumulate_dm_batch(self.outd,self.pairs,self.threshold,es,vs,
                    kbatch,delta)
    def result(self,fac=1.):
        """The accumulated density matrix times fac"""
        if not self.sparse_output:
            for d in self.outd: self.outd[d] *= fac
            return self.outd
        from scipy.sparse import csr_matrix
        def read(out,pairs): # the values at the pairs of one container
            return {d: (out[d][rows,cols] if out[d].ndim==2 else out[d])
                    for d,(rows,cols) in pairs.items()}
        dm = dict()
        if not self.collinear:
            vals = read(self.outd,self.pairs)
            for d,(rows,cols) in self.pairs.items():
                dm[d] = csr_matrix((vals[d]*fac,(rows,cols)),
                        shape=(self.n,self.n))
            return dm
        vals = [read(self.outd[s],self.spin_pairs[s]) for s in (0,1)]
        for d in self.pairs: # the two spins back in the index 2i+s
            rows = np.concatenate([2*self.spin_pairs[s][d][0]+s
                for s in (0,1)])
            cols = np.concatenate([2*self.spin_pairs[s][d][1]+s
                for s in (0,1)])
            data = np.concatenate([vals[s][d]*fac for s in (0,1)])
            dm[d] = csr_matrix((data,(rows,cols)),shape=(self.n,self.n))
        return dm


def group_degenerate_levels(es,center,T,tol=None):
    """The energies es (any shape), with every multiplet near center
    given its mean energy. A multiplet is a run of sorted energies, over the
    whole k-mesh, each within tol of the next; only the energies within
    50 T of center are touched, since further away the Fermi-Dirac weight
    at T is 0 or 1 to 2e-22.

    Levels degenerate by symmetry (a star of k-points, a spin doublet)
    come out of the diagonalization split by the rounding, about 1e-14. A
    Fermi level that sits in such a level, as a fractional charge puts it
    (spectrum.get_fermi_energy_T with fractional=True), turns that
    splitting into occupations that differ by splitting/(4T), 1e-8 at
    T=1e-7. That is a noise of the density matrix, and it kept a mean
    field at filling 0.3 on a Haldane lattice (76.8 of 256 states) from
    converging below 8e-8. With the mean energy every state of a multiplet
    has the same occupation, and the density matrix of the multiplet is
    its projector times that occupation, whatever basis the
    diagonalization picked inside it. scftk.superscf.ShellFilling does the
    same for the shell of a Bogoliubov-de Gennes state.

    tol is limits.degeneracy_tolerance when not given. The energies of the
    two spins of a collinear state come here pooled (collinear=True of
    full_dm_accumulate_sparse_with_fermi), so an up and a down level at
    the same energy are one multiplet, as they are for the eigenvalues of
    the full H(k)."""
    if tol is None:
        from .limits import degeneracy_tolerance as tol
    es = np.array(es,dtype=float)
    flat = es.reshape(-1)
    near = np.where(np.abs(flat-center)<50.*max(T,0.))[0]
    if len(near)<2: return es
    order = near[np.argsort(flat[near])]
    vals = flat[order]
    # a new multiplet starts wherever the gap to the previous level is
    # larger than tol (relative to the energy, at least absolute tol)
    gaps = np.diff(vals) > tol*np.maximum(1.,np.abs(vals[1:]))
    labels = np.concatenate([[0],np.cumsum(gaps)])
    sums = np.bincount(labels,weights=vals)
    counts = np.bincount(labels)
    flat[order] = (sums/counts)[labels]
    return es


def full_dm_accumulate_sparse_with_fermi(h,pairs,filling,nk=10,
        delta=delta_dm,batch_size=None,dense_fraction=0.01,max_memory_gb=2.0,
        search_T=None,collinear=False,sparse_output=False):
    """Like full_dm_accumulate_sparse, but also determines and returns the
    Fermi energy for `filling` from the SAME diagonalization used to build
    the density matrix, instead of paying for a second, independent
    diagonalization sweep first the way
    scftk.spinspin._run_anisotropic_scf's callback_h
    (Hamiltonian.get_fermi4filling) otherwise would before calling
    get_dm/full_dm_accumulate_sparse on the (separately, again-diagonalized)
    shifted Hamiltonian. Shifting a Hamiltonian by a constant
    (H' = H - fermi*I) does not change its eigenVECTORS, only shifts the
    eigenvalues by that same constant -- so diagonalizing the UNSHIFTED h
    once, determining fermi from the pooled eigenvalues, then subtracting
    it from the already-computed eigenvalues before building the density
    matrix, is exactly equivalent to the two-diagonalization version, at
    (up to) half the diagonalization cost.

    Unlike full_dm_accumulate_sparse's own batching (which only ever needs
    one batch of eigenvectors in memory at a time, since fermi is already
    known there), this holds every batch's (es,vs,kbatch) for the whole
    k-mesh at once, since the Fermi energy needs every eigenvalue in the
    mesh before any density-matrix contribution can be computed -- unlike
    full_dm_accumulate's own batch_size, which bounds memory "regardless of
    how dense the k-mesh is" (that function's own docstring), this one does
    not, and the eigenvector memory for the whole mesh can get large for an
    unusually fine k-mesh (e.g. ~6GB for a 196-orbital system on a 100x100
    2D mesh). max_memory_gb guards against that: above it, this falls back
    to the same batch_size-bounded, memory-safe (but two-diagonalization)
    sequence full_dm_accumulate_sparse's own caller used before this
    function existed -- get_fermi4filling on `h` directly, then
    full_dm_accumulate_sparse on a shifted copy -- trading back the
    dedup for a bounded memory footprint only in that regime.

    Used by scftk.spinspin._run_anisotropic_scf and by
    scftk.densitydensity.densitydensity for the normal-state (has_eh=False)
    case with mu=None (a Fermi-level search is actually needed) -- see that function's docstring for why the Nambu
    case is out of scope: BdG's own get_fermi4filling diagonalizes an
    entirely different (de-paired) Hamiltonian, not just a shifted copy of
    the one the density matrix comes from, so this trick does not apply
    there.

    A non-Hermitian Hamiltonian takes the same route with its complex
    eigenvalues and left and right eigenvectors: the Fermi energy cuts the
    real parts of the eigenvalues, and the density matrix is the
    biorthogonal one (see biorthogonal_dm).

    search_T: the temperature of the Fermi search, delta when None. The
    density-density loop (scftk.densitydensity) searches at its own T,
    which may be 0, where the count rounds to whole states, while the
    occupations of the density matrix take the nonzero smearing.

    collinear: every spin is along z and nothing flips a spin, so H(k) is
    one matrix per spin, and each is diagonalized alone
    (htk.eigenvectors.peigh_bloch_spin_blocks, which raises when H(k)
    couples the two spins above limits.degeneracy_tolerance). The
    eigenvalues of the two spins are pooled before the Fermi search and
    the grouping of the degenerate levels: the spectrum of H(k) is the
    union of the two, so the Fermi level is the same, with one chemical
    potential for both spins and the magnetization free. The density
    matrix of each spin is then built on its own entries
    (_accumulate_dm_spin_blocks). On the same Hamiltonian it is the
    density matrix of the full diagonalization to 1e-15, also with the
    Fermi level inside a level degenerate between up and down, since that
    level gets one occupation. It has exactly no entry between the two
    spins, where the full diagonalization leaves a rounding of 1e-16, so
    a loop built on it cannot leave the collinear states.

    sparse_output: return the density matrix as {direction: csr_matrix}
    holding the entries of pairs only, see PairAccumulator."""
    if search_T is None: search_T = nonzero_smearing(delta)
    delta = nonzero_smearing(delta) # a level at the Fermi energy, see there
    if collinear: _require_collinear_route(h)
    from .htk.eigenvectors import peigh_bloch,peigh_bloch_spin_blocks
    # fractional=True: the charge of the normal-state mean field, a filling
    # between two whole numbers of states held as a fraction, as in
    # spinspin's callback_h (spectrum.get_fermi_energy_T)
    # the T-aware Fermi search, because the density matrix below weights
    # the states with the Fermi-Dirac occupation at this same `delta`: a
    # T=0 eigenvalue count would hold a different number of electrons
    from .spectrum import get_fermi_energy_T
    if h.non_hermitian: # one diagonalization for both, as below
        eigs = biorthogonal_eigenstates(h,nk=nk)
        fermi = get_fermi_energy_T(eigs[0].real.ravel(),filling,T=search_T,
                fractional=True)
        dm = biorthogonal_dm(h,ds=list(pairs),nk=nk,fermi=fermi,delta=delta,
                eigs=eigs)
        if sparse_output: dm = _dense_at_pairs(dm,pairs)
        return dm,fermi
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # get the mesh
    n = h.intra.shape[0]
    if len(ks)*n*n*16 > max_memory_gb*1e9: # see max_memory_gb's docstring
        fermi = h.get_fermi4filling(filling,nk=nk,T=search_T,fractional=True)
        h_shifted = h.copy()
        h_shifted.shift_fermi(-fermi)
        dm = full_dm_accumulate_sparse(h_shifted,pairs,nk=nk,delta=delta,
                batch_size=batch_size,dense_fraction=dense_fraction,
                collinear=collinear,sparse_output=sparse_output)
        return dm,fermi
    hk = h.get_hk_gen() # get the Hamiltonian generator
    batches = [] # (es_batch, vs_batch, kbatch) for the whole mesh
    all_es = []
    batch_size = kpoint_batch(h.intra.shape[0],batch_size)
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
        kbatch = ks[i0:i0+batch_size]
        # peigh_bloch densifies every H(k): hk(k) is sparse for an
        # is_sparse Hamiltonian, and np.array of those gives an object
        # array that the numba kernels below reject with an opaque
        # TypingError (this path diagonalizes fully anyway)
        if collinear: # each spin alone: (2,nb,N) and (2,nb,N,N)
            es_batch,vs_batch = peigh_bloch_spin_blocks(hk,kbatch)
        else:
            es_batch,vs_batch = peigh_bloch(hk,kbatch) # in parallel
        batches.append((es_batch,vs_batch,kbatch))
        all_es.append(es_batch.ravel()) # both spins pooled
    all_es = np.concatenate(all_es)
    fermi = get_fermi_energy_T(all_es,filling,T=search_T,fractional=True)
    # the multiplets at the Fermi level share one occupation, see
    # group_degenerate_levels, and the Fermi level is found again on the
    # grouped energies, so the density matrix holds the filling exactly
    grouped = group_degenerate_levels(all_es,fermi,delta)
    if not np.array_equal(grouped,all_es):
        fermi = get_fermi_energy_T(grouped,filling,T=search_T,fractional=True)
    acc = PairAccumulator(pairs,n,dense_fraction,collinear=collinear,
            sparse_output=sparse_output)
    i0 = 0
    for es_batch,vs_batch,kbatch in batches:
        es_g = grouped[i0:i0+es_batch.size].reshape(es_batch.shape)
        i0 += es_batch.size
        acc.add(es_g-fermi,vs_batch,kbatch,delta)
    return acc.result(1./len(ks)),fermi # normalized


def full_dm_accumulate_sparse_local_fermi(h,pairs,filling,lam,nk=10,
        delta=delta_dm,batch_size=None,dense_fraction=0.01,collinear=False,
        sparse_output=False):
    """Sparse density matrix under a per-site local chemical potential
    (Lagrange multiplier) `lam`, for the Abrikosov-pseudofermion / hard
    local-occupation-constraint case (Savary & Balents, "Quantum Spin
    Liquids: a review", arXiv:1601.03742, Sec. 4.1): unlike the scalar
    Fermi search (Hamiltonian.get_fermi4filling /
    full_dm_accumulate_sparse_with_fermi), a per-SITE array `filling`
    cannot be enforced by sorting the pooled eigenvalues and index-picking
    one cut -- a generic eigenstate is spread over many sites, so there is
    no single energy cut that fixes every site's occupation independently.
    It has to be enforced by n_sites independent onsite potentials (one per
    site, applied identically to both spin channels via
    Hamiltonian.shift_fermi's existing per-site-array support -- see that
    function's docstring), tuned so that <n_i> = filling[i] at every site
    simultaneously.

    PERFORMANCE/CORRECTNESS TRADEOFF (why this function only takes ONE
    diagonalization, not several): a scalar Fermi shift is a RIGID shift of
    the whole spectrum -- it commutes with H, so it changes only the
    eigenVALUES, never the eigenVECTORS, which is exactly what lets
    full_dm_accumulate_sparse_with_fermi reuse a single diagonalization for
    both the Fermi search and the density matrix (see its own docstring). A
    per-site onsite potential does NOT commute with H's off-diagonal
    (hopping) part, so it generally changes the eigenVECTORS too -- there is
    no analogous "diagonalize once, read off lam from the same eigenvectors"
    trick here. Finding the n_sites lam_i's that exactly satisfy
    <n_i>=filling[i] is therefore a genuine nonlinear root-find that needs a
    fresh diagonalization per proposed lam -- filling.set_individual_filling
    already does this for a *static* (non-mean-field) Hamiltonian, via
    scipy.optimize.fsolve with a numerically-estimated Jacobian, at a cost
    of ~n_sites+1 diagonalizations for one call. That is fine there (it runs
    once), but prohibitive here: this function is called once per iteration
    of scftk.spinspin._run_anisotropic_scf's own outer SCF
    fixed-point loop (already tens to hundreds of iterations), where
    n_sites+1 extra diagonalizations per iteration would multiply the
    total cost by that same factor for no asymptotic benefit -- the fixed
    point converged to is the same either way.

    So this function does not itself iterate lam to convergence. It takes
    ONE diagonalization at the caller-supplied `lam` (in practice, the
    previous outer SCF iteration's value -- warm-started, since lam should
    barely move once the mean field is close to converged, exactly the
    same reasoning that lets `mf` itself be only mixed, not re-solved, at
    every outer iteration) and returns the resulting density matrix plus
    the per-site occupation fraction, so the caller
    (_run_anisotropic_scf's array-filling branch) can take a cheap,
    Jacobian-free proportional update step
    (lam_i += step*(filling_i - occ_i)) and let lam co-converge with the
    mean field across the SAME outer loop, at the SAME one-diagonalization-
    per-iteration cost the scalar path already pays -- see
    _run_anisotropic_scf's docstring for the exact step used and why a full
    multi-dimensional Newton solve was rejected here.

    NORMALIZATION: `filling` (and the returned `occ`) use the SAME
    convention as the scalar `filling` kwarg everywhere else in this
    module -- a FRACTION of a site's own 2-orbital (spin up + spin down)
    capacity, so filling[i]=0.5 uniformly is exactly the array equivalent
    of scalar filling=0.5 (average 1 electron/site: half of the 2-orbital
    capacity, filled). filling[i]=1.0 (not 0.5) would be needed to request
    a FULLY occupied site (2 electrons) -- filling[i]=0.5 is "exactly one
    fermion per site". This is verified empirically against the scalar
    path (get_fermi4filling(0.5) -> a site's occupation from get_vev is
    1.0, i.e. 2*0.5) and is NOT the same convention
    filling.set_individual_filling/Hamiltonian.get_vev use internally (they
    compare directly against the raw electron COUNT, 0 to 2, not a 0-to-1
    fraction -- effectively off by a factor of 2 from this module's
    convention for the same physical target). That pre-existing function is
    not reused here for that reason (among others -- it is also, as of this
    writing, uncallable at all with a nonzero smearing due to an unrelated
    get_vev/densitymatrix.full_dm keyword-argument collision when it
    forwards delta=; independent of this work, not fixed here, see
    scftk.spinspin's per-site-filling design notes).

    TOTAL CHARGE vs SITE-RESOLVED PART: only the site-resolved part of the
    constraint is left to that proportional step. The uniform part, the
    total electron count mean(filling), is fixed exactly at every call by a
    scalar Fermi search (full_dm_accumulate_sparse_with_fermi, i.e.
    spectrum.get_fermi_energy_T) on the lam-shifted spectrum, which returns
    the extra uniform shift `mu`. A fixed-gain step cannot do that job: on
    a finite k-mesh near T=0 the count is a staircase in the uniform shift
    (the step overshoots a partially filled k-shell forever), and inside a
    gap at finite T it is nearly flat (the step crawls). The Fermi search
    sorts and counts instead, so it handles both, and it rounds the target
    to a whole number of k-states exactly as the scalar path does.

    Returns (dm, occ, mu): `dm` is full_dm_accumulate_sparse's usual
    {direction: (n,n)} dict, computed at the given (UN-updated) `lam` plus
    the uniform shift `mu` -- the caller is responsible for shifting
    whatever Hamiltonian this dm is associated with by lam+mu before using
    it downstream, exactly paralleling how
    full_dm_accumulate_sparse_with_fermi's caller shifts by the fermi it
    returns. `occ` is the per-site occupation FRACTION, shape
    (n_sites,), read off dm[(0,0,0)]'s diagonal as (dm_uu+dm_dd)/2 for each
    site -- valid only because scftk.spinspin._build_sparse_pairs
    always includes the full onsite (0,0,0) 2x2 spin block for every site
    unconditionally (see the last paragraph of its own docstring), so this
    diagonal is guaranteed populated regardless of which channels (V/J/U)
    are actually active. sparse_output: dm as csr matrices on the entries
    of pairs, see PairAccumulator."""
    h_shifted = h.copy()
    h_shifted.shift_fermi(-np.asarray(lam))
    # the uniform part of the constraint (the total electron count) is
    # solved exactly here, by the same T-aware Fermi search the scalar path
    # uses, on the lam-shifted spectrum: a uniform shift does not change
    # the eigenvectors, so this costs no extra diagonalization
    dm,mu = full_dm_accumulate_sparse_with_fermi(h_shifted,pairs,
            float(np.mean(filling)),nk=nk,delta=delta,
            batch_size=batch_size,dense_fraction=dense_fraction,
            collinear=collinear, # a shift per site flips no spin
            sparse_output=sparse_output)
    diag = np.real(dm[(0,0,0)].diagonal())
    occ = (diag[0::2] + diag[1::2])/2.0 # (n_up+n_down)/2 per site, a fraction in [0,1]
    return dm,occ,mu


def full_dm_simultaneous(h,nk=10,fermi=0.0,
        delta=delta_dm,
        ds=None,occupations=None):
    """Compute the full density matrix by first computing all the
    eigenvectors, and after adding all the contributions together.
    This can become memore expesive for large kmesh and moderate
    matrices. A non-Hermitian Hamiltonian gets its biorthogonal density
    matrix, see biorthogonal_dm, which already works this way. occupations,
    see full_dm_accumulate"""
    delta = nonzero_smearing(delta) # a level at the Fermi energy, see there
    if h.non_hermitian:
        return biorthogonal_dm(h,ds=ds,nk=nk,fermi=fermi,delta=delta)
    from .klist import kmesh
    # the same mesh get_eigenvectors diagonalizes, so a list-valued nk
    # works as it does in full_dm_accumulate
    fac = 1./len(kmesh(h.dimensionality,nk=nk)) # normalization
    if ds is None: # no directions required
      es,vs = h.get_eigenvectors(nk=nk) # get eigenvectors
      es = es - fermi if occupations is None else \
              occupations.energies(es,delta) # from the Fermi energy
      return np.array(full_dm_python(es,np.array(vs),
                             delta=delta))*fac # call the function
    else: # directions required
      es,vs,ks = h.get_eigenvectors(nk=nk,kpoints=True) # get eigenvectors
      es = es - fermi if occupations is None else \
              occupations.energies(es,delta) # from the Fermi energy
      es = np.array(es,dtype=np.float64)
      vs = np.array(vs,dtype=np.complex128)
      ks = np.array(ks,dtype=np.float64) # to array
      ds_arr = np.array(ds,dtype=np.float64)
      n = h.intra.shape[0] # dimensionality
      from .dmtk import fulldm
      if fulldm.mode=="vectorized": # every direction in one batched call
          out = full_dm_d_batch_vectorized(es,vs,ks,ds_arr,delta=delta)*fac
      else: # the reference implementation, one direction at a time --
          # full_dm_python_d is what reads dmtk.fulldm.mode here, so an
          # unrecognized mode is reported there instead of being ignored
          out = np.array([full_dm_python_d(es,vs,ks,d,delta=delta)
                  for d in ds_arr])*fac
      outd = dict() # dictionary
      for i in range(len(ds)): outd[tuple(ds[i])] = out[i] # as dictionary
      return outd


def biorthogonal_eigenstates(h,nk=10):
    """Complex eigenvalues and biorthonormal eigenvectors of a
    non-Hermitian Bloch Hamiltonian on the k-mesh of biorthogonal_dm.

    Returns (es,lc,r), one row per k-point: es the eigenvalues, shape
    (nks,n); r the right eigenvectors, shape (nks,n,n), as columns; and
    lc = (R^-1)^T, whose column m is the complex conjugate of the left
    eigenvector <L_m| normalized so that <L_m|R_m> = 1. The left
    eigenvectors are taken as the rows of R^-1, as the biorthogonal
    weights of nonhermitiantk/bandstructure.py are, which keeps them
    biorthonormal to the right ones inside a degenerate level too. Close
    to an exceptional point R is ill conditioned, and exactly at one it is
    singular and there is no such basis."""
    from .htk.eigenvectors import hk_matrix_batch
    import scipy.linalg as lg
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the mesh
    mats = hk_matrix_batch(h.get_hk_gen(),ks) # H(k) at every k-point
    n = mats.shape[1]
    es = np.zeros((len(ks),n),dtype=np.complex128)
    r = np.zeros((len(ks),n,n),dtype=np.complex128)
    lc = np.zeros((len(ks),n,n),dtype=np.complex128)
    for ik,m in enumerate(mats):
        (es[ik],r[ik]) = lg.eig(m) # right eigenvectors as columns
        try: lc[ik] = lg.inv(r[ik]).T # the rows of R^-1 are the <L_m|
        except lg.LinAlgError:
            raise ValueError("the non-Hermitian Hamiltonian is at an "
                "exceptional point at k="+str(ks[ik])+": its eigenvectors "
                "do not span the space, so there is no biorthogonal basis "
                "to build the density matrix from") from None
    return es,lc,r


def biorthogonal_dm(h,ds=None,nk=10,fermi=0.0,delta=delta_dm,eigs=None):
    """Density matrix of a non-Hermitian Hamiltonian, in the biorthogonal
    sense: rho = sum_m f(Re E_m - fermi) |R_m><L_m| with <L_m|R_m> = 1, so
    that Tr(rho A) is the sum of the biorthogonal expectation values
    <L_m|A|R_m> of the occupied states (D. C. Brody, Biorthogonal quantum
    mechanics, J. Phys. A 47, 035305 (2014), arXiv:1308.2609, Eqs. (10)
    and (27)). The states are occupied by the real parts of their
    energies, with the Fermi-Dirac weight of width delta, and rho is not
    Hermitian: a density comes out complex when the Hamiltonian breaks
    the symmetries that make it real.

    What is returned has the index convention of full_dm, the transpose
    of rho, dm[i,j] = sum_m f_m conj(L_m(i)) R_m(j), which is the
    Hermitian dm[i,j] = sum_m f_m conj(psi_m(i)) psi_m(j) with the left
    eigenvector in place of the first conj(psi): the mean-field kernels of
    scftk/densitydensity.py read it exactly as they read a Hermitian one,
    and for a Hermitian matrix the two coincide. Like full_dm_accumulate
    it is a single array for ds=None, and a dictionary {direction: array}
    otherwise, with the Bloch phase exp(2 pi i k.d) of each direction.

    Every eigenvector of the mesh is held at once, which is fine for the
    small cells a non-Hermitian calculation is usually done on. eigs
    passes (es,lc,r) from biorthogonal_eigenstates, when the caller
    already has them."""
    from scipy.special import expit
    if h.has_eh:
        raise NotImplementedError("the biorthogonal density matrix is only "
                "implemented for a normal-state (non-Nambu) Hamiltonian")
    if delta==0.: delta = 1e-15 # just very small, as in full_dm
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the mesh
    if eigs is None: eigs = biorthogonal_eigenstates(h,nk=nk)
    (es,lc,r) = eigs
    occ = expit(-(es.real-fermi)/delta) # Fermi-Dirac weight of Re E
    dirs = [(0,0,0)] if ds is None else ds
    out = dict()
    for d in dirs:
        phase = np.exp(2j*np.pi*ks@np.array(d,dtype=np.float64)) # per k
        w = lc*(occ*phase[:,None])[:,None,:] # weight every left column
        out[tuple(d)] = np.einsum("kim,kjm->ij",w,r)/len(ks)
    if ds is None: return out[(0,0,0)] # the single array
    return out


def nonhermitian_eigenvalues(h,nk=10):
    """Complex eigenvalues of a non-Hermitian Hamiltonian on the k-mesh
    of biorthogonal_dm, as a flat array. Its real parts are what the
    Fermi energy of a mean-field calculation cuts, see
    spectrum.get_fermi4filling"""
    import scipy.linalg as lg
    from .htk.eigenvectors import hk_matrix_batch
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the mesh
    mats = hk_matrix_batch(h.get_hk_gen(),ks) # H(k) at every k-point
    return np.concatenate([lg.eigvals(m) for m in mats])


from .dmtk.fulldm import full_dm_python
from .dmtk.fulldm import full_dm_python_d
from .dmtk.fulldm import full_dm_batch_vectorized
from .dmtk.fulldm import full_dm_batch_d_sparse
from .dmtk.fulldm import full_dm_batch_d_vectorized
from .dmtk.fulldm import full_dm_d_batch_vectorized




def restricted_dm(h,mode="KPM",pairs=[],
                   scale=None,npol=400,ne=None):
  """Calculate certain elements of the density matrix, <c_j^dagger c_i> for
  every (i,j) of pairs. mode="KPM" expands them in npol Chebyshev
  polynomials, with an energy resolution of about pi*scale/npol, where the
  spectrum has to lie inside [-scale,scale]. scale=None takes 1.1 times a
  bound of the largest energy. mode="full" diagonalizes the Hamiltonian"""
  if h.dimensionality != 0:
      raise ValueError("restricted_dm is only implemented for 0d Hamiltonians")
  if mode=="full": # full inversion and then select
    dm = full_dm(h) # Full DM
    outm = np.array([dm[j,i] for (i,j) in pairs]) # get the desired ones
    return outm # return elements
  elif mode=="KPM": # use Kernel polynomial method
    if ne is None: ne = npol*4
    from . import kpm
    if scale is None:
        from .kpmtk.densitymatrix_kpm import _estimate_kpm_scale
        scale = _estimate_kpm_scale(h.get_hk_gen(),[[0.,0.,0.]]) or 1.
    xin = np.linspace(-.99*scale,0.0,ne) # input x array
    out = np.zeros(len(pairs),dtype=np.complex128)
    ii = 0
    for (i,j) in pairs: # loop over inputs
      (x,y) = kpm.dm_ij_energy(h.intra,i=i,j=j,scale=scale,npol=npol,
                      ne=ne,x=xin)
      out[ii] = np.trapezoid(y,x=x)/np.pi # pi is here so it normalizes to 0.5
      ii += 1
    return out
  else:
      raise ValueError("unknown mode; restricted_dm accepts 'full' and 'KPM'")
       
from . import algebra

def occupied_projector(m,delta=None):
    """Return a projector onto the states of m below zero energy.

    What is returned is the TRANSPOSE of the projector, the same index
    convention as full_dm (see its docstring), so take .T before using it
    as P, as topologytk/realspace.py does.

    delta is the width of the Fermi-Dirac occupation; None keeps
    full_dm_python's own default smearing, and 0 is taken as a hard
    cutoff at zero energy"""
    (es,vs) = algebra.eigh(m) # diagonalize
    vs = vs.T # transpose
    if delta is None: return np.array(full_dm_python(es,np.array(vs)))
    if delta==0.: delta = 1e-15 # just very small, as in full_dm
    return np.array(full_dm_python(es,np.array(vs),delta=delta))

