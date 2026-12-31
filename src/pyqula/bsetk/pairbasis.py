import numpy as np
from numba import njit
from .. import algebra
from ..check import require_hermitian


def exciton_nk(h,nk=None,V=None,default=10):
    """The k-mesh of the excitons of h: nk when it is given. Without one it
    is the mesh the mean-field loop of h was converged on (h.nk) when the
    kernel takes the interaction of that loop (V=None), and otherwise default,
    the mesh of the routine for a Hamiltonian that comes from no loop.

    The kernel is the derivative of the mean field only on the mesh of the
    loop. On another one the mode at Q=0 of a magnet, which costs no energy,
    leaves zero, to an imaginary or to a real energy: the antiferromagnet of
    the honeycomb lattice with U=3 has it at 0.36i on nk=10 after a loop at
    nk=4, and at 0.12 after one at nk=6. The magnons refuse another mesh for
    this reason (chitk.channelchi.loop_nk). The excitons take any nk that is
    given, since the energy of a Wannier exciton converges with a mesh
    finer than the one a gapped mean field needs. A supercell that does not
    fit the mesh of the loop needs nk. A ribbon cut from a converged bulk is
    not the state of the loop on any mesh (interaction._require_loop_kernel)"""
    if nk is not None: return nk
    if V is not None: return default
    if (h.dimensionality>0 and getattr(h,"integration",None) is not None
            and getattr(h,"nk",None) is None):
        raise ValueError("this Hamiltonian comes from a mean-field loop and "
            "has no k-mesh on which it is self-consistent, so the excitons "
            "have no mesh to take from it. For a supercell that does not fit "
            "the mesh of the loop give nk. For a cell cut out of a converged "
            "bulk converge the mean field of this Hamiltonian itself")
    from ..chitk.channelchi import loop_nk
    return loop_nk(h,None,default)


class PairBasis():
    """Electron-hole pair basis of a BSE calculation at a fixed
    center-of-mass momentum Q.

    Two index sets are built over the same loop (ik,iv,ic), so both reuse
    the same two diagonalizations per k-point:

      - resonant pairs, the excitations  c^dag_{c,k+Q} c_{v,k}, with
        energy  e_{c,k+Q} - e_{v,k}
      - antiresonant pairs, the de-excitations c^dag_{v,k+Q} c_{c,k},
        with energy e_{c,k} - e_{v,k+Q}

    The antiresonant set is the resonant set at -Q, relabelled by k -> k+Q;
    keeping it as a separate (but identically indexed) set is what lets the
    full non-Tamm-Dancoff BSE at finite Q be assembled without any further
    momentum bookkeeping. At Q=0 the two sets coincide.

    metal=True drops the requirement that the reference be gapped. The band
    window is then every band, and which pairs actually exist is decided
    per k-point from the occupations (self.occk/self.occkq) rather than
    once for the whole mesh -- so the number of pairs per k-point varies,
    which everything downstream already tolerates (the flattened arrays
    carry a kindex per pair and bsetk/kernel.py indexes the interaction
    through it). Note this class does NOT apply that filter: it builds
    every (k,v,c) triple and leaves the masking to the caller, because the
    resonant and antiresonant halves need DIFFERENT occupancy conditions
    (a resonant pair needs v occupied at k and c empty at k+Q, its
    antiresonant partner needs v occupied at k+Q and c empty at k) and only
    the caller knows which half it is building. bsetk/spinflip.py's
    occupancy_masks does it. The exciton path leaves metal=False and is
    unaffected: for a gapped reference the occupancy filter is a no-op.

    gauge, if given, smooths the arbitrary phase (or intra-multiplet
    unitary) algebra.eigh leaves on each eigenvector -- see bsetk/gauge.py.
    It changes no observable: the exciton spectrum is invariant, because
    the gauge rotates only inside degenerate multiplets, so it commutes
    with the dE that build() keeps on the band labels (a rotation across
    bands of different energy would not, which is why the projection
    gauge does not rotate a whole window). It exists for
    the quantics solver, whose tensor-train ranks are destroyed by the raw
    gauge, and it is applied here (rather than only there) so the dense
    solver can be used to check that invariance directly.

    occupations: the occupations of the mean-field loop that produced h
    at T=0 (temperaturetk.occupations.loop_occupations(h,T=0.)), which
    decide the split into occupied and empty bands, or None for the step
    at zero energy. The default "loop" builds them here; a caller that
    builds many pair bases of one h passes them in. The pairs are built
    from step occupations, every state full or empty, so a loop at a
    filling between two whole numbers of states, which left a level
    partly filled, raises a ValueError: a step cannot hold that charge,
    and a thermal pair basis is a formalism not built here. For the same
    reason a loop converged at a temperature that is not small against the
    gap raises one, see refuse_thermal_occupations.

    nk: the k-mesh, by default the one of the loop of h, see exciton_nk."""
    def __init__(self,h,Q=None,nk=None,nv=None,nc=None,gauge=None,metal=False,
            occupations="loop"):
        if h.has_eh:
            raise ValueError("BSE is not implemented for Nambu/BdG "
                "Hamiltonians (h.has_eh): a superconducting mean field "
                "needs a different two-particle structure, not the "
                "electron-hole pair basis built here")
        require_hermitian(h,"the electron-hole pair basis")
        if isinstance(occupations,str) and occupations=="loop":
            occupations = step_occupations(h)
        self.occupations = occupations
        from .gauge import check_gauge
        gauge = check_gauge(gauge) # before the diagonalization of the whole mesh
        nk = exciton_nk(h,nk)
        h = h.get_multicell().get_dense() # canonical form
        self.h = h
        self.nk = nk
        self.geometry = h.geometry
        if Q is None: Q = [0.,0.,0.]
        self.Q = np.array(Q,dtype=np.float64)
        self.kpoints = np.array(h.geometry.get_kmesh(nk=nk),dtype=np.float64)
        self.Qzero = not np.any(np.abs(self.Q)>1e-12)
        # energies (nk,norb) and coefficients (nk,norb,norb), ck[ik][n] =
        # C^{n,k}, at k and at k+Q
        hk = h.get_hk_gen() # Bloch Hamiltonian generator
        self.ek,self.ck = mesh_eigenstates(hk,self.kpoints)
        if self.Qzero: # copies, since a gauge rotates the two separately
            self.ekq,self.ckq = self.ek.copy(),self.ck.copy()
        else:
            self.ekq,self.ckq = mesh_eigenstates(hk,self.kpoints+self.Q)
        self.metal = metal
        if metal: # occupancy decided per k-point, see select_bands
            if nv is not None or nc is not None:
                raise ValueError("nv/nc select a band window around a gap, "
                    "which is what metal=True says there is not. Every band "
                    "is kept and the pairs are filtered by occupation "
                    "instead; restrict them there if a window is wanted")
            norb = self.ek.shape[1]
            self.vbands = self.cbands = list(range(norb))
        else:
            self.vbands,self.cbands = select_bands(self.ek,nv=nv,nc=nc,
                    occupations=occupations)
        # occupation of every band at k and at k+Q. The Fermi energy is at
        # zero by pyqula convention (the same one chitk/chiAB.py's
        # occupations use). For a gapped reference these are constant over
        # the mesh and say nothing the band window does not already say;
        # for a metal they are what defines which pairs exist at all
        self.occk = occupied(self.ek,occupations)
        self.occkq = occupied(self.ekq,occupations)
        if not metal: check_window(self.occkq,self.vbands)
        T = getattr(h,"temperature",None) # the one of the mean-field loop
        refuse_thermal_occupations(T,self.ek,self.occk)
        refuse_thermal_occupations(T,self.ekq,self.occkq)
        self.gauge = gauge
        if gauge not in (None,"none"): # smooth the eigenvector gauge
            from .gauge import fix_gauge,default_trials,default_refs
            groups = [self.vbands,self.cbands]
            trials = default_trials(self.ck,groups)
            refs = default_refs(self.ck)
            kw = dict(mode=gauge,trials=trials,refs=refs)
            self.ck = fix_gauge(self.ck,groups,ek=self.ek,**kw)
            # the SAME trial orbitals and reference orbitals at k+Q, so
            # the two are gauged consistently: a pair basis whose k and
            # k+Q sides were smoothed towards different references is not
            # smooth in the pair index, which is the only thing the gauge
            # is for
            self.ckq = fix_gauge(self.ckq,groups,ek=self.ekq,**kw)
        self.build()
    def build(self):
        """Build the flattened pair index and its coefficient arrays"""
        nk = len(self.kpoints)
        vb,cb = self.vbands,self.cbands
        norb = self.ck.shape[1]
        nv,nc = len(vb),len(cb)
        npair = nk*nv*nc
        self.npair = npair
        # the pair m = (ik,iv,ic) is row m of every array, with ic fastest
        shape = (nk,nv,nc,norb)
        def pairs(C,bands,axis): # the coefficients of bands, per pair
            Cb = C[:,bands,:] # (nk,nbands,norb)
            out = np.empty(shape,dtype=np.complex128) # one copy, owned
            out[...] = Cb[:,:,None,:] if axis==1 else Cb[:,None,:,:]
            return out.reshape(npair,norb)
        # resonant: hole (v,k), electron (c,k+Q)
        self.el,self.ho = pairs(self.ckq,cb,2),pairs(self.ck,vb,1)
        self.dE = (self.ekq[:,cb][:,None,:] - self.ek[:,vb][:,:,None]
                ).reshape(-1) # resonant energies
        # antiresonant: hole (v,k+Q), electron (c,k). At Q=0 these are the
        # resonant arrays themselves, shared rather than copied, which
        # halves the largest arrays of the pair basis
        if self.Qzero and np.array_equal(self.ckq,self.ck):
            self.elA,self.hoA,self.dEA = self.el,self.ho,self.dE
        else:
            self.elA,self.hoA = pairs(self.ck,cb,2),pairs(self.ckq,vb,1)
            self.dEA = (self.ek[:,cb][:,None,:] - self.ekq[:,vb][:,:,None]
                    ).reshape(-1) # antiresonant energies
        self.kindex = np.repeat(np.arange(nk),nv*nc) # k-point of each pair
        # (ik,iv,ic) of each pair, for postprocessing
        ik,iv,ic = np.meshgrid(np.arange(nk),vb,cb,indexing="ij")
        self.labels = list(zip(ik.reshape(-1).tolist(),
                iv.reshape(-1).tolist(),ic.reshape(-1).tolist()))
    def in_spin_frame(self,R):
        """This pair basis with the coefficients of every pair written in
        the spin frame R, the one a channel of interaction_channels acts
        in (interaction.py); R=None is the laboratory frame, the pair basis
        itself. The pairs, their energies and their order are the same, and
        so is the sharing of the arrays between the two pair sets at Q=0"""
        if R is None: return self
        from copy import copy
        from .interaction import rotate_spinors
        out = copy(self)
        out.el,out.ho = rotate_spinors(self.el,R),rotate_spinors(self.ho,R)
        if self.elA is self.el and self.hoA is self.ho:
            out.elA,out.hoA = out.el,out.ho
        else:
            out.elA = rotate_spinors(self.elA,R)
            out.hoA = rotate_spinors(self.hoA,R)
        return out


def step_occupations(h):
    """The occupations of the mean-field loop of h at T=0, which the pair
    basis takes, or None for the step at zero energy. Raises a ValueError
    when the loop left a level partly filled, which a step cannot hold"""
    from ..temperaturetk.occupations import refuse_partial_step
    return refuse_partial_step(h,"The electron-hole pair basis (the TDHF "
        "magnons and the excitons)","Converge a state with a whole "
        "number of electrons in every multiplet (a filling that is a "
        "whole number of states of the mesh), or use the RPA routes "
        "(get_magnon_bands with method='pair' or 'rpa', get_spinchi_full), "
        "which take thermal occupations.")


def occupied(ek,occupations=None):
    """Which states of the energies ek are occupied: below zero, or below
    the Fermi level of the loop when occupations is given (see
    step_occupations)"""
    if occupations is None: return ek<0.
    from ..densitymatrix import nonzero_smearing
    return occupations.energies(ek,nonzero_smearing(0.))<0.


def refuse_thermal_occupations(T,ek,occ,tol=1e-6,
        what="the electron-hole pair basis (the excitons and the TDHF "
        "magnons)",remedy=" The magnons at this temperature come from "
        "get_magnon_bands with method='pair', which takes the occupations "
        "of the loop"):
    """Raise a ValueError when the Fermi-Dirac weights of the energies ek at
    the temperature T of the mean-field loop differ by more than tol from
    the step occupations occ of the routine that what names. The state is
    self-consistent with the thermal weights only, so with the step its
    Goldstone mode leaves zero energy, and the magnon and exciton energies
    move with it"""
    if T is None or not T>0.: return
    from scipy.special import expit
    d = float(np.max(np.abs(expit(-np.asarray(ek)/T)-occ)))
    if d<=tol: return
    raise ValueError(what+" takes the occupations of T=0, and the mean field "
        "of this Hamiltonian was converged at T=%g, where they differ by up "
        "to %.1e. Converge the mean field at a lower temperature."%(T,d)
        +remedy)


def check_window(occkq,vbands):
    """Raise a ValueError when the states at k+Q, with the occupations occkq
    (nk,norb), do not have the bands below the window split occupied and the
    ones above it empty. select_bands has checked the points k; at a Q that
    is not on the mesh the points k+Q are other points, and a pocket there
    would give pairs with an electron in an occupied state"""
    nocc = vbands[-1]+1 # the window sits at the gap
    n = np.sum(occkq,axis=1)
    if np.all(n==nocc): return
    raise ValueError("the number of occupied bands is %d at the points k of "
        "this mesh and %s at the points k+Q, so a band crosses the Fermi "
        "energy (zero) between them, the Hamiltonian has no gap and no "
        "electron-hole pair basis can be defined. BSE needs a gapped "
        "reference state; the TDHF magnons of a metal need metal=True"
        %(nocc,sorted(set(n.tolist()))))


def mesh_eigenstates(hk,kpoints):
    """Return (ek,ck), the energies (nk,norb) and the eigenvectors as rows
    (nk,norb,norb) of the Bloch Hamiltonian generator hk at every k-point,
    from one batched diagonalization (htk/eigenvectors.py's, so it follows
    the thread count and the GPU switch) rather than a Python loop over
    scalar eigh. Every pair basis of this package diagonalizes through
    here, the quantics oracle's single k-points included, so that the
    raw gauge of an eigenvector does not depend on which one built it"""
    from ..htk.eigenvectors import parallel_diagonalization,_on_gpu
    hks = np.array([algebra.todense(hk(k)) for k in kpoints],
            dtype=np.complex128)
    if len(hks)<16 and not _on_gpu(hks):
        # the same LAPACK call without the thread launch, which costs 0.5
        # ms and was 2 s of a quantics run that asks for two k-points at
        # a time; the eigenvectors are bit for bit the same
        ek,ws = _eigh_serial(hks)
    else: ek,ws = parallel_diagonalization(hks)
    # eigenvectors come back as columns, the pair basis wants rows
    ck = np.ascontiguousarray(np.transpose(ws,(0,2,1)),dtype=np.complex128)
    return np.array(ek,dtype=np.float64),ck


@njit(cache=True)
def _eigh_serial(hks):
    """htk/eigenvectors.py's numba kernel, without the prange"""
    nh,n = hks.shape[0],hks.shape[1]
    es = np.zeros((nh,n),dtype=np.float64)
    ws = np.zeros((nh,n,n),dtype=np.complex128)
    for i in range(nh):
        e,w = np.linalg.eigh(hks[i])
        es[i,:] = e
        ws[i,:,:] = w
    return es,ws


def select_bands(ek,nv=None,nc=None,occupations=None):
    """Return the valence and conduction band indices to include.

    Bands are split at the Fermi energy, which pyqula fixes at zero (the
    same convention chitk/chiAB.py's occupations use), so valence means
    e<0 and conduction e>0. The split must be the same at every k-point --
    a metal, or a filling that puts a band across zero somewhere in the
    mesh, has no well-defined electron-hole pair basis and is rejected
    here rather than silently producing pairs of ill-defined character.

    Note the check is made on the points k of the mesh (check_window makes
    it at k+Q), not on the continuum band structure: a semimetal whose
    nodes happen to fall between mesh points (graphene on a mesh that
    misses K, say) looks gapped here and will be accepted. That is the
    honest thing to do -- the BSE really is being solved on this mesh and on
    no other -- but it does mean a small apparent binding energy from such a
    calculation is a statement about the mesh rather than about the material.

    nv/nc restrict the window to the nv highest valence and nc lowest
    conduction bands; None means take all of them. occupations, see
    PairBasis."""
    nocc = np.sum(occupied(ek,occupations),axis=1) # occupied bands at each k
    if len(np.unique(nocc))!=1:
        raise ValueError("the number of occupied bands is not the same at "
            "every k-point (found %s), so this Hamiltonian has no gap at "
            "the Fermi energy (zero) on this mesh and no electron-hole "
            "pair basis can be defined. BSE needs a gapped reference "
            "state; converge the mean field into an insulating solution, "
            "or use a denser/coarser mesh that does not straddle a band "
            "crossing"%(sorted(set(nocc.tolist())),))
    nocc = int(nocc[0])
    norb = ek.shape[1]
    if nocc==0 or nocc==norb:
        raise ValueError("no occupied (or no empty) bands at the Fermi "
            "energy, so there are no electron-hole pairs to build")
    gap = np.min(ek[:,nocc]) - np.max(ek[:,nocc-1]) # indirect gap
    if gap<=1e-10*np.max(np.abs(ek)): # closed, up to rounding
        raise ValueError("the reference Hamiltonian is not gapped on this "
            "mesh (indirect gap %g), and the electron-hole pairs need a gap"
            %gap)
    vb = list(range(nocc)) # all valence bands
    cb = list(range(nocc,norb)) # all conduction bands
    if any(n is not None and n<1 for n in (nv,nc)):
        raise ValueError("empty band window (nv=%s, nc=%s)"%(nv,nc))
    if nv is not None: vb = vb[-nv:] # nv highest valence bands
    if nc is not None: cb = cb[:nc] # nc lowest conduction bands
    _warn_degenerate_window(ek,vb,cb)
    return vb,cb


def _warn_degenerate_window(ek,vb,cb,tol=1e-6):
    """Warn if the nv/nc window cuts through a degenerate multiplet.

    Splitting a degenerate subspace keeps an arbitrary linear combination
    of its states -- whichever one the diagonalization happened to return
    -- so the pair basis is no longer determined by the physics, and the
    resulting exciton energies are not either. It is easy to hit without
    noticing: every band of a spinful Hamiltonian with no spin-orbit
    coupling and no magnetic order is two-fold degenerate, so nv=1/nc=1
    always cuts a multiplet there. The symptom is subtle rather than
    catastrophic -- E(Q) stops being even in Q on a time-reversal
    symmetric model, by ~0.1 in a measured case that is exact to 1e-15
    with the full multiplet included -- so it is warned about here rather
    than left to be discovered downstream."""
    import warnings
    cut = [] # window boundaries that fall inside a multiplet
    if vb[0]>0 and np.min(np.abs(ek[:,vb[0]]-ek[:,vb[0]-1]))<tol:
        cut.append("valence bands %d,%d"%(vb[0]-1,vb[0]))
    if cb[-1]<ek.shape[1]-1 and np.min(np.abs(ek[:,cb[-1]]-ek[:,cb[-1]+1]))<tol:
        cut.append("conduction bands %d,%d"%(cb[-1],cb[-1]+1))
    if len(cut)==0: return
    warnings.warn("the nv/nc band window splits a degenerate multiplet (%s "
        "are degenerate at some k-point, with only part of the multiplet "
        "inside the window). Which states are kept is then an arbitrary "
        "choice within the degenerate subspace, and the exciton energies "
        "inherit that arbitrariness. Widen nv/nc to take the whole "
        "multiplet -- a spinful Hamiltonian with no spin-orbit coupling "
        "and no magnetic order is two-fold degenerate throughout, so it "
        "needs an even nv/nc."%(" and ".join(cut),)
        ,stacklevel=3)
