import numpy as np
import scipy.linalg as lg
from .pairbasis import PairBasis, exciton_nk
from .interaction import exciton_interaction,single_frame_interaction
from .kernel import build_blocks
from .. import keywords


# solver= of the BSE: the dense diagonalization, the iterative
# (matrix-free) Tamm-Dancoff solver of iterative.py, and the quantics
# tensor-train solver of qtt.py
_solvers = ("dense","iterative","qtt")


def get_solver_names():
    """Every value solver= of the BSE accepts"""
    return sorted(_solvers)


def check_solver(solver):
    """Refuse an unknown solver= and return its canonical spelling, in any
    case"""
    solver = keywords.canonical(solver,_solvers)
    if solver not in _solvers:
        raise ValueError("solver must be one of %s, got %r"%(
            ", ".join(repr(s) for s in get_solver_names()),solver))
    return solver


def neig_for(n,kwargs):
    """The keywords of BSE for a routine that returns the n lowest excitons.
    A solver that computes only neig excitons is asked for n of them when
    neig is not given, since n alone would only cut the default ones"""
    solver = check_solver(kwargs.get("solver","dense")) # any case
    if solver=="dense" or kwargs.get("neig") is not None: return kwargs
    if n is None or n<1: return kwargs # n=0 returns no exciton
    return dict(kwargs,neig=n)


class BSE():
    """Solution of the Bethe-Salpeter equation at a fixed center-of-mass
    momentum Q, on top of a (mean-field) Hamiltonian.

    screening selects the interaction of the DIRECT (ladder) term:

      None (default)  the bare interaction, i.e. time-dependent
                      Hartree-Fock -- the behavior this class always had
      "rpa"           the static RPA screened interaction W = eps^-1 v,
                      built from the bands of the mean field itself
                      (bsetk/screening.py). This is the GW-BSE-style
                      construction and is what physically binds excitons
      "crpa"          the same, with the transitions inside the nv/nc BSE
                      band window excluded from the polarization
      a ScreenedInteraction  a precomputed one, e.g. to reuse the same W
                      across a scan of Q without rebuilding it

    channel picks where the dielectric matrix is built: "charge" (the
    default, the standard GW construction, spin-rotation invariant) or
    "orbital" (dress the full spin-orbital matrix, which does not
    preserve SU(2)). See bsetk/screening.charge_channel. The two coincide
    for a spinless Hamiltonian.

    The EXCHANGE term always keeps the bare interaction, whatever this is
    set to -- see build_blocks for why.

    nk is the k-mesh of the pairs. With the interaction of the mean field
    (V=None) it is by default the mesh its loop was converged on (h.nk),
    since the kernel is the derivative of the mean field only there: the
    Goldstone mode of a magnet is at zero energy on that mesh and on no
    other one. With an interaction V=, or without a loop, it is 10, and 16
    for solver="qtt". Another nk is taken as given, since the mesh is also
    a parameter to converge, see pairbasis.exciton_nk. The dense matrix has
    nk^d nv nc electron-hole pairs, so in 2d its memory grows as nk^4 and its
    time as nk^6: for the antiferromagnet of the honeycomb lattice with spin
    it takes 2.5 s at nk=10 and 2 minutes at nk=20, and at nk=24 it is above
    max_memory and raises MemoryError. After a loop on such a mesh give a
    smaller nk, a window nv, nc, tda=True or solver="iterative".

    solver picks how the eigenproblem is solved:

      "dense" (default)  assemble the matrix and diagonalize it. The only
                  route that gives the FULL (non-Tamm-Dancoff) spectrum
                  and every exciton, and the only one whose behavior is
                  unchanged by this option existing. Its cost is the
                  (2*npair)^2 matrix that check_memory guards.
      "iterative" apply the kernel matrix-free, through its exact
                  low-rank factorization (bsetk/factorize.py) or as a
                  convolution on the mesh (bsetk/convolution.py),
                  whichever is cheaper (iterative.resonant_block), and
                  run LOBPCG for the neig lowest excitons. No dense
                  matrix ever exists, so the memory wall is gone;
                  Tamm-Dancoff only.
      "qtt"       quantics tensor train: compress the kernel into an MPO
                  and solve it with DMRG (bsetk/qtt.py). Cost grows with
                  log(nk) rather than nk, at the price of a smooth-gauge
                  requirement, a tensor-train tolerance and a dmrgpy
                  dependency. Tamm-Dancoff only.

    neig is how many excitons solver="iterative" returns; "dense" returns
    all of them and ignores it, and "qtt" accepts only neig=1. The default
    None means 4 for "iterative" and 1 for "qtt".

    gauge smooths the arbitrary phase algebra.eigh leaves on each Bloch
    eigenvector (bsetk/gauge.py). It changes no energy -- it rotates
    only inside degenerate multiplets, where it commutes with the band
    energies of the pair basis -- so the default "auto"
    turns it on only for solver="qtt", which cannot work without it, and
    leaves the other two in the raw gauge where it makes no difference.
    Setting it explicitly ("phase", "projection" or None) applies to every
    solver, which is how the invariance is checked on the dense one.

    BEFORE TURNING SCREENING ON, read bsetk/screening.py's module
    docstring. In short: a Hubbard U fitted to a material is already an
    effective screened interaction and must not be screened again, and the
    default V=h.V from a Hubbard SCF is exactly that case. Screening is
    for a genuinely bare interaction, i.e. a long-range Coulomb tail from
    interaction.density_interaction(Vr=...).

    vectors=False skips the eigenvectors of the dense solver: the
    energies are the same to roundoff, about three times faster, and
    amplitudes and amplitudesY are left as None. The other two solvers
    return their amplitudes whatever it is set to.

    Attributes after solving:
      energies    exciton energies, one per pair, sorted by their real part.
                  They are positive for a stable mean field, with zeros for
                  its Goldstone modes at Q=0. A negative or a complex one
                  means that the mean field is unstable against it
      amplitudes  (nexciton,npair) resonant amplitudes A_{vc}(k)
      amplitudesY (nexciton,npair) antiresonant amplitudes; identically
                  zero under the Tamm-Dancoff approximation
      pairs       the PairBasis, holding the k-mesh, the band window and
                  the (ik,iv,ic) label of every pair index -- or, for
                  solver="qtt", an oracle.PairOracle, which exposes the
                  same things but computes them per k-point on demand and
                  reports how many it actually diagonalized (.ndiag())
      W           the interaction of the direct term (screened, if asked)
      Wx          the bare interaction, used by the exchange term. Both are
                  a list of (W,R) spin-frame channels for a mean field with
                  an exchange in the x or y spin channel, see
                  interaction.interaction_channels
    """
    def __init__(self,h,V=None,Q=None,nk=None,nv=None,nc=None,
            kernel="full",tda=False,max_memory=2.0,
            screening=None,nkW=None,channel="charge",
            solver="dense",neig=None,gauge="auto",vectors=True,**kwargs):
        from .gauge import check_gauge
        solver = check_solver(solver) # any case
        gauge = check_gauge(gauge,auto=True)
        if isinstance(screening,str): # any case
            from .screening import check_screening
            screening = check_screening(screening)
        if solver!="dense" and not tda:
            # not a silent switch: the two answers differ, and which one
            # was computed has to be unambiguous
            raise ValueError("solver=%r solves the Tamm-Dancoff problem "
                "only, so it needs tda=True. The full (non-Tamm-Dancoff) "
                "BSE matrix is not Hermitian and is diagonalized through a "
                "Cholesky factorization of S@H (see "
                "solve_pseudo_hermitian), which needs the dense matrix; "
                "large-scale BSE codes use the Tamm-Dancoff approximation "
                "for the same reason. tests/bse/test_bse_physics.py shows "
                "the two agreeing at weak coupling, which is the regime "
                "bound excitons live in"%(solver,))
        if solver=="dense" and kwargs:
            # the extra keywords are the other two solvers' own options,
            # so here they would be dropped without a word, a misspelt
            # nk or kernel included. metal= is refused too: PairBasis
            # would build every (k,v,c) triple and leave the occupancy
            # filter to the caller, and build_blocks has none
            raise TypeError("solver='dense' got unexpected keyword "
                "argument(s) %s; the extra options belong to "
                "solver='iterative' (maxiter, tol, shift) and solver='qtt' "
                "(see bsetk/qtt.solve_qtt)"%(", ".join(sorted(kwargs)),))
        if solver=="iterative" and screening is not None:
            # refused here, before the screened interaction is computed.
            # The convolution apply of iterative.resonant_block would take
            # a tabulated W; lifting this refusal is a decision not taken
            raise ValueError("solver='iterative' does not take a screened "
                "interaction, which is tabulated on the mesh rather than "
                "given in real space. Truncate it in real space with "
                "ScreenedInteraction.get_dict(tol=...) and pass that as "
                "V=, or use solver='dense'")
        if neig is None:
            # the quantics solver returns the lowest exciton only (see
            # qtt.solve_qtt for the measurements behind that), so the
            # default cannot be the same for both
            neig = 1 if solver=="qtt" else 4
        if gauge=="auto":
            # the gauge is unobservable, so only the solver that needs it
            # pays for it: "qtt" cannot work without a smooth gauge, the
            # other two are exact in any gauge. An explicit gauge= is
            # honored everywhere, which is what makes the invariance
            # testable on the dense solver
            gauge = "projection" if solver=="qtt" else None
        nk = exciton_nk(h,nk,V=V,default=solver_nk(solver))
        self.solver = solver
        self.neig = neig
        self.gauge = gauge
        if solver=="qtt": # never builds the mesh-wide pair basis
            from .qtt import solve_qtt
            # note PairBasis is deliberately not constructed above: it
            # diagonalizes every point of the mesh, which is the one thing
            # this solver exists not to do
            self.pairs,self.W,self.Wx,out = solve_qtt(h,V=V,Q=Q,nk=nk,
                    nv=nv,nc=nc,kernel=kernel,neig=neig,gauge=gauge,
                    screening=screening,nkW=nkW,channel=channel,**kwargs)
            self.screening = screening
            self.kernel = kernel
            self.tda = tda
            self.A = self.Abar = self.B = None
            self.energies,self.amplitudes = out
            self.amplitudesY = np.zeros(self.amplitudes.shape,
                    dtype=np.complex128)
            return
        self.pairs = PairBasis(h,Q=Q,nk=nk,nv=nv,nc=nc,gauge=gauge)
        # bare, for the exchange term
        self.Wx = exciton_interaction(h,V=V,kernel=kernel)
        self.W = get_direct_interaction(h,self.pairs,V=V,nk=nk,
                screening=screening,nkW=nkW,kernel=kernel,channel=channel)
        self.screening = screening
        self.kernel = kernel
        self.tda = tda
        self.vectors = vectors
        if solver=="iterative":
            from .iterative import solve_iterative
            self.A = self.Abar = self.B = None
            es,ws = solve_iterative(self.pairs,self.W,Wx=self.Wx,
                    kernel=kernel,neig=neig,**kwargs)
            self.energies = es.astype(np.complex128)
            self.amplitudes = ws
            self.amplitudesY = np.zeros(ws.shape,dtype=np.complex128)
            return
        check_memory(self.pairs.npair,nk,tda=tda,max_memory=max_memory)
        # the Tamm-Dancoff problem reads the resonant block alone
        self.A,self.Abar,self.B = build_blocks(self.pairs,self.W,
                Wx=self.Wx,kernel=kernel,
                blocks=("A",) if tda else ("A","Abar","B"))
        self.solve()
    def _get_matrix(self):
        """Return the full BSE matrix that is diagonalized,

            [[   A   ,     B      ],
             [ -B^dag, -conj(Abar)]]

        NOTE the lower-left block is -B^dag, not the -B^* the
        Casida/linear-response equations are usually written with. Those
        two agree only when B is symmetric, which holds at Q=0 (where the
        resonant and antiresonant pair sets coincide) but NOT at finite Q,
        where B connects two different sets -- pairs (v,k)->(c,k+Q) on one
        side and (c,k)->(v,k+Q) on the other. Using -B^* there silently
        gives eigenvalues that are not the BSE poles at all, while still
        looking perfectly plausible; tests/bse/test_bse_rpa.py is what
        catches it, since the exchange-only cross-check against chitk.rpa
        passes at Q=0 and fails at Q!=0 with the conjugate. Likewise the
        lower-right block is built from the antiresonant block Abar, not
        from A -- at finite Q the antiresonant transition energies
        e_c(k)-e_v(k+Q) differ from the resonant ones e_c(k+Q)-e_v(k).

        With A and Abar Hermitian this makes diag(1,-1) @ H Hermitian, so
        the spectrum is real and comes in +-E pairs as long as the
        mean-field reference is stable against this excitation."""
        if self.tda: return self.A
        return np.block([[self.A,self.B],
                         [-self.B.conj().T,-np.conj(self.Abar)]])
    def solve(self):
        """Diagonalize the BSE matrix and keep the positive branch"""
        vectors = self.vectors
        if self.tda: # Tamm-Dancoff: the resonant block alone, Hermitian
            if not vectors:
                self.energies = lg.eigh(self.A,driver="evd",
                        eigvals_only=True)
                self.amplitudes = self.amplitudesY = None
                return
            # divide and conquer, twice as fast as the default MRRR
            # driver on these blocks, with the same energies to 1e-14
            es,ws = lg.eigh(self.A,driver="evd")
            self.energies = es
            self.amplitudes = np.array(ws.T,dtype=np.complex128)
            self.amplitudesY = np.zeros(self.amplitudes.shape,
                    dtype=np.complex128)
            return
        es,ws = solve_pseudo_hermitian(self.get_matrix(),positive=True,
                vectors=vectors)
        np_ = self.pairs.npair
        # The npair excitons at +Q; the other half of the spectrum are the
        # ones at -Q with the opposite sign. An imaginary part means the
        # mean-field reference is unstable against this excitation (the
        # interaction has overcome the gap), which is physically
        # meaningful, so it is reported rather than discarded -- but it is
        # sorted by its real part.
        order = np.argsort(es.real,kind="stable")
        es = es[order]
        if ws is None: # vectors=False
            self.energies = es
            self.amplitudes = self.amplitudesY = None
            return
        ws = ws[order]
        X,Y = ws[:,0:np_],ws[:,np_:]
        norm = np.sum(np.abs(X)**2,axis=1)-np.sum(np.abs(Y)**2,axis=1)
        # X^dag X - Y^dag Y is the conserved norm of the linear-response
        # problem, not X^dag X + Y^dag Y; it is positive on the positive
        # branch of a stable reference state
        safe = np.abs(norm)>1e-12
        scale = np.ones(len(norm))
        scale[safe] = 1./np.sqrt(np.abs(norm[safe]))
        self.energies = es
        self.amplitudes = X*scale[:,None]
        self.amplitudesY = Y*scale[:,None]
    def get_energies(self,n=None):
        """Return the exciton energies, optionally only the n lowest. A
        solver that computed only neig of them refuses a larger n, unless
        there are no more"""
        es = self.energies
        if n is not None and len(es)<min(n,self.pairs.npair):
            raise ValueError("n=%d excitons were asked for, but solver=%r "
                "computed only the %d lowest ones; ask for more with neig="
                %(n,self.solver,len(es)))
        if not np.any(es.imag): es = es.real
        if n is None: return es
        return es[0:n]
    def get_binding_energies(self,n=None):
        """Return the binding energies, i.e. how far below the lowest
        independent-particle transition on this mesh each exciton lies.
        Positive means bound."""
        return self.get_lowest_transition() - self.get_energies(n=n)
    def get_lowest_transition(self):
        """The lowest independent-particle transition on this mesh.

        A minimum over the mesh for the solvers that hold it; for the
        quantics solver, whose pair basis is never materialized, the same
        number computed as the ground state of the diagonal MPO alone --
        which is exactly what kernel="none" means, and stays logarithmic
        in the mesh."""
        if self.solver=="qtt": return self.pairs.lowest_transition
        return np.min(self.pairs.dE)
    def get_matrix(self):
        if self.A is None:
            raise ValueError("solver=%r never builds the BSE matrix -- "
                "that is the point of it. Use solver='dense' if the "
                "matrix itself is what is wanted"%(self.solver,))
        return self._get_matrix()


def get_direct_interaction(h,pb,V=None,nk=None,screening=None,nkW=None,
        kernel="full",channel="charge"):
    """Return the interaction the direct (ladder) term should use. nk is the
    k-mesh of the pair basis pb.

    screening=None gives the bare interaction back. Otherwise the static RPA screened interaction is
    built on the mesh -- reusing the PairBasis's own diagonalizations when
    the screening mesh is the BSE mesh, which is the common case and makes
    the screening almost free next to the kernel build."""
    import warnings
    if nk is None: nk = pb.nk
    if screening is None: return exciton_interaction(h,V=V,kernel=kernel)
    v = single_frame_interaction(h,V=V,kernel=kernel,
            what="the screening of the excitons") # bare
    if hasattr(screening,"at"): return screening # precomputed, reuse it
    from .screening import screened_interaction,check_screening
    screening = check_screening(screening) # any case, before "crpa" is read
    from .kernel import kernel_terms
    if not kernel_terms(kernel)[0]: # no direct term to screen
        warnings.warn("screening=%r has no effect with kernel=%r: the "
            "screened interaction only enters the direct (ladder) term, "
            "and the exchange term deliberately keeps the bare "
            "interaction. The result is the unscreened one"
            %(screening,kernel),stacklevel=3)
    nkW = nk if nkW is None else nkW
    # one entry per direction, so that a numpy array or a list compares
    # and divides as a number does
    from ..kpointstk.kmesh import nk_per_direction
    dim = max(h.dimensionality,1)
    nks,nkWs = nk_per_direction(nk,dim),nk_per_direction(nkW,dim)
    reuse = (nkWs==nks) # can the pair basis's own eigenstates be reused?
    if not reuse:
        # A Gamma-centered mesh of m*nk points contains every point of the
        # nk one, so the q-points the direct term asks for are still
        # tabulated; any other ratio leaves holes and is refused rather
        # than interpolated over.
        if not all(w%n==0 and w>=n for w,n in zip(nkWs,nks)):
            raise ValueError("nkW = %s must be a positive integer multiple "
                "of nk = %s in every direction. The direct term needs W at "
                "the differences of the BSE k-mesh, and only a mesh whose "
                "density is a multiple of it contains those points; "
                "anything else would have to be interpolated, which is not "
                "done here"%(nkW,nk))
    exclude = (pb.vbands,pb.cbands) if screening=="crpa" else None
    return screened_interaction(h,V=v,nk=nkW,screening=screening,
            exclude=exclude,channel=channel,
            kpoints=pb.kpoints if reuse else None,
            ek=pb.ek if reuse else None,
            ck=pb.ck if reuse else None)


def solve_pseudo_hermitian(H,positive=False,n1=None,vectors=True):
    """Diagonalize the BSE matrix, exploiting its structure.

    H itself is not Hermitian, but S@H with S = diag(1,...,1,-1,...,-1) is
    (that is what the block layout in BSE.get_matrix buys). The first n1
    entries of S are +1, the excitation half of H, and the rest -1; n1
    defaults to half of H, as in the exciton BSE, where the two halves
    have the same size. The magnon problem of spinflip.py has halves of
    different sizes as soon as the magnet is not an antiferromagnet, and
    passes its own n1: with S split in the middle there, K below was not
    Hermitian, so the Cholesky always failed and the result came from the
    general solver, and a matrix of odd size could not be solved at all
    (the Lieb ferrimagnet at nk=5, 25 + 100 pairs). Handing H
    straight to a general non-Hermitian eigensolver therefore throws that
    structure away and pays for it in accuracy: H is non-normal, so its
    eigenvalue errors scale with the conditioning of its eigenvector
    matrix, and on a degenerate spectrum that costs several digits
    (measured: ~5e-5 absolute error on a 128x128 BSE whose exact answer is
    known by supercell folding, against ~3e-14 for the route below).

    So instead: write K = S@H, which is Hermitian and, for a mean-field
    reference that is stable against every excitation, positive definite.
    Cholesky it, K = L@L^dag. Then H = S@K is similar to L^dag@S@L, which
    is Hermitian, so eigh gives its eigenvalues to machine precision, and
    the eigenvectors come back as x = L^-dag y.

    If the Cholesky fails, or one of its pivots is close to zero, the lowest
    eigenvalue of K says why. When it is
    zero to roundoff, K is positive semidefinite: the reference is stable
    and has a mode at zero energy, the Goldstone mode of a magnet at Q=0,
    see _solve_semidefinite. When it is negative, the reference state is
    unstable against some excitation (the interaction has overcome the
    gap), whose energy is imaginary, or negative. That is physically
    meaningful rather than an error, so fall back to the general solver and
    let the caller see it.

    positive=True returns only the excitation branch, n1 modes in every
    case, which is all BSE.solve keeps. For a stable reference it is the
    positive half of the spectrum: L^dag@S@L is congruent to S, so by
    Sylvester's law of inertia exactly n1 of its eigenvalues are positive,
    the upper n1 of the sorted ones, and only their eigenvectors are taken
    back through the triangular solve. For an unstable one see
    excitation_modes. positive=False returns every eigenpair, and takes
    the general solver whenever the Cholesky fails.

    vectors=False returns (energies,None): the same eigenvalues, without
    the eigenvectors of eigh and without the triangular solve."""
    n1 = H.shape[0]//2 if n1 is None else int(n1)
    S = np.ones(H.shape[0])
    S[n1:] = -1.
    K = S[:,None]*H # S@H, S diagonal
    K = (K+K.conj().T)/2. # symmetrize away roundoff
    try:
        L = lg.cholesky(K,lower=True)
        # with a mode at zero energy the smallest pivot is rounding, and its
        # sign, so the success of the Cholesky, is chance
        if positive and np.min(np.abs(np.diag(L)))**2 \
                < 1e-10*np.max(np.abs(np.diag(K))): raise lg.LinAlgError
    except lg.LinAlgError:
        if positive:
            ks,us = lg.eigh(K,driver="evd")
            # the roundoff of an eigenvalue, relative to the largest one
            tol = 10*len(ks)*np.finfo(float).eps*np.max(np.abs(ks))
            if ks[0]>-tol: es,ws = _solve_semidefinite(ks,us,S,n1,tol)
            else:
                es,ws = _general_eig(H)
                norm = np.sum(np.abs(ws)**2*S[None,:],axis=1)
                keep = excitation_modes(es,norm,n1)
                es,ws = _zero_rounding(es)[keep],ws[keep]
            return es,(ws if vectors else None)
        if not vectors: return lg.eigvals(H).astype(np.complex128),None
        return _general_eig(H)
    M = (L.conj().T*S[None,:])@L # L^dag @ S @ L, Hermitian (S is diagonal)
    M = (M+M.conj().T)/2.
    # divide and conquer: 1.2 to 1.3 times faster than the default MRRR
    # driver here, with the same energies to 1e-14
    if not vectors:
        es = lg.eigh(M,driver="evd",overwrite_a=True,eigvals_only=True)
        if positive: es = es[H.shape[0]-n1:] # the upper n1, see above
        return es.astype(np.complex128),None
    es,ys = lg.eigh(M,driver="evd",overwrite_a=True)
    if positive: # the upper n1, see above
        n2 = H.shape[0]-n1
        es,ys = es[n2:],ys[:,n2:]
    # x = L^-dag y, i.e. solve L^dag x = y
    xs = lg.solve_triangular(L.conj().T,ys,lower=False)
    return es.astype(np.complex128),np.array(xs.T,dtype=np.complex128)


def _general_eig(H):
    """Eigenvalues and eigenvectors, as rows, of a general matrix"""
    es,ws = lg.eig(H)
    return es,np.array(ws.T,dtype=np.complex128)


def _solve_semidefinite(ks,us,S,n1,tol):
    """The n1 excitations of H = S@K, S = diag(1,-1), for a K that is
    positive semidefinite, given by its eigenvalues ks and eigenvectors us,
    where the ones below tol are zero.

    With K = L@L^dag, L = us@sqrt(ks), the matrix L^dag@S@L is Hermitian
    and has the eigenvalues of H, as with the Cholesky factor, and the
    excitations are its upper n1, now with zeros among them. A mode y at
    energy E>0 comes back as x = S@L@y/E, and the modes at zero are in the
    kernel of K, where the ones of largest Casida norm x^dag@S@x are the
    excitations."""
    zero = ks<tol # the kernel of K
    L = us*np.sqrt(np.where(zero,0.,ks))[None,:]
    M = (L.conj().T*S[None,:])@L
    es,ys = lg.eigh((M+M.conj().T)/2.,driver="evd")
    es,ys = es[len(S)-n1:],ys[:,len(S)-n1:]
    ze = es<tol # the modes at zero energy
    es = np.where(ze,0.,es)
    xs = np.zeros((len(S),n1),dtype=np.complex128)
    xs[:,~ze] = S[:,None]*(L@ys[:,~ze])/es[~ze]
    if np.any(ze):
        u0 = us[:,:max(np.sum(zero),np.sum(ze))]
        cs = lg.eigh((u0.conj().T*S[None,:])@u0)[1] # ascending norm
        xs[:,ze] = u0@cs[:,::-1][:,:np.sum(ze)]
    return es.astype(np.complex128),xs.T


def _zero_rounding(es):
    """Set to zero the real and imaginary parts below the rounding. The
    energy of a zero mode moves with the square root of the error of the
    matrix, so this is what separates it from an imaginary one"""
    tol = np.sqrt(len(es)*np.finfo(float).eps)*np.max(np.abs(es))
    return (np.where(np.abs(es.real)<tol,0.,es.real)
            + 1j*np.where(np.abs(es.imag)<tol,0.,es.imag))


def excitation_modes(es,norm,n1):
    """Indices of the n1 excitations among all the eigenvalues es of the
    matrix of solve_pseudo_hermitian, stable reference state or not. norm
    is the Casida norm of each mode, |x_1|^2-|x_2|^2 over the two halves of
    its eigenvector.

    An excitation of real energy has a positive norm, and a de-excitation a
    negative one, whatever the sign of the energy: a reference that is not
    a minimum has excitations of negative energy. The complex energies come
    in conjugate pairs of zero norm, each pair one excitation and one
    de-excitation, and the excitation is taken as the one that grows in
    time, of positive imaginary part. Then the modes at zero energy, the
    ones of largest norm first, complete the n1."""
    es = _zero_rounding(es)
    sign = np.where(es.imag!=0.,np.sign(es.imag),
                    np.where(es.real!=0.,np.sign(norm),0.))
    return np.lexsort((-norm,-sign))[:n1]


def solver_nk(solver):
    """The k-mesh of the excitons of a Hamiltonian that comes from no
    mean-field loop. The one of the quantics solver is a power of two"""
    return 16 if solver=="qtt" else 10


def check_memory(npair,nk,tda=False,max_memory=2.0):
    """Raise before allocating if the dense BSE matrix would not fit.

    The BSE matrix is (2*npair)^2 complex128 for the full problem (npair^2
    under the Tamm-Dancoff approximation), but that is not the footprint:
    assembling it, symmetrizing it, factorizing it and running the dense
    eigensolver each need working copies on top. The multipliers below are
    measured rather than guessed -- a 3200x3200 full BSE matrix is 164 MB
    on its own and was observed to cost about 1.5 GB of resident memory
    end to end, i.e. roughly eight times the matrix.

    npair = nv*nc*nk grows fast with the k-mesh, which is exactly the knob
    users turn first, so failing here with the numbers spelled out beats
    an opaque MemoryError (or a machine that starts swapping) later. nk is
    the k-mesh of the pairs, for the message."""
    n = npair if tda else 2*npair
    gb = n*n*16/1e9 # complex128
    total = gb*(4. if tda else 8.) # plus the eigensolver's working copies
    if total>max_memory:
        raise MemoryError("this BSE calculation needs about %.1f GB "
            "(a %d x %d dense matrix from npair = %d electron-hole pairs, "
            "plus eigensolver workspace), above the max_memory = %.1f GB "
            "limit. The k-mesh is nk=%s. When nk= is not given it is the one "
            "of the mean-field loop, and nk= takes another one. Give a "
            "smaller nk, narrow the band window with nv/nc, use tda=True "
            "(4x smaller), or raise max_memory"
            %(total,n,n,npair,max_memory,nk))
