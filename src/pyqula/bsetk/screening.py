"""Static RPA screened interaction W = eps^-1 v, built from the bands of a
mean-field Hamiltonian.

The BSE kernel binds an electron-hole pair with an interaction. Using the
*bare* one (the default, i.e. h.V) makes the whole thing time-dependent
Hartree-Fock, which is internally consistent but overestimates the
attraction badly in anything but a very small system: what actually binds
an exciton is the interaction screened by the polarizability of the very
bands the mean field just produced. Xatu (arXiv:2307.01572), the code this
BSE implementation follows, does not compute that -- it substitutes a
phenomenological Rytova-Keldysh form. Since the mean-field step already
hands us {e_n(k), C^n(k)} on a k-mesh, computing the RPA W instead of
postulating it is a small amount of extra work.

Everything here stays in the same point-like-orbital convention and cell
gauge the rest of bsetk/ uses (see interaction.interaction_at_q for why no
intracell-position phases appear), so the density form factor of a
transition is diagonal in the orbital index,

    rho^{nm}_a(k,q) = conj(C^{n,k}_a) C^{m,k+q}_a

-- the very object kernel.exchange_block already consumes as
conj(pb.el)*pb.ho. The static Adler-Wiser polarizability is then a sum of
outer products of those length-norb vectors,

    chi0_ab(q) = (1/N) sum_k sum_{n,m} (f_nk - f_{m,k+q})
                     * rho^{nm}_a(k,q) conj(rho^{nm}_b(k,q))
                     / (e_nk - e_{m,k+q})

and per q

    eps_ab(q) = delta_ab - sum_c v_ac(q) chi0_cb(q)
    W(q)      = eps^-1(q) v(q)

The reference for a screened interaction evaluated in a localized basis
(and for the constrained-RPA variant) is Miyake and Aryasetiawan,
arXiv:0710.4013.

TWO THINGS THAT ARE EASY TO GET WRONG
-------------------------------------

**Both orderings of (n,m) must be summed.** The familiar "twice one
ordering" shortcut -- sum only over (n occupied, m empty) and multiply by
two -- is valid only with time-reversal symmetry, and this codebase's SCF
routinely converges to magnetic mean fields where it is false. The
unrestricted double sum with the (f_n - f_m) factor above is what is
implemented: the occupation difference kills the same-occupancy terms by
itself, so both orderings survive and nothing is double counted.

That is not pedantry, because it is what keeps kernel.build_blocks valid.
That function builds the antiresonant exchange block from
WmQ = np.conj(WQ), which holds for a real-space interaction with real
entries. A numerically tabulated W(q) has no such guarantee a priori --
but with both orderings summed, chi0(q) is Hermitian and satisfies
chi0_ab(q) = chi0_ba(-q), i.e. chi0(-q) = conj(chi0(q)), and carrying that
through the inversion with a Hermitian v gives W(-q) = conj(W(q)) again.
tests/bse/test_bse_screening.py asserts this on a *magnetic* model, which
is the case that separates it from the time-reversal-symmetric one.

**A fitted Hubbard U must not be screened.** A U chosen to reproduce a
material is already an effective, screened interaction; running it through
this module screens it a second time and gives a badly underbound exciton.
This is for a genuinely *bare* interaction -- a long-range Coulomb tail
entered through interaction.density_interaction(Vr=...), or bare model
V1/V2/V3 shells. The dangerous case is exactly the default one, V=h.V from
a Hubbard SCF.

**Where the dielectric matrix is built matters, and the default is the
standard GW choice.** Screening is a property of the CHARGE channel: what
polarizes the medium is the total density, and what the medium's induced
charge acts back on is again the total density. So `channel="charge"`
(the default) builds eps on SITE indices and adds the resulting
correction, which is spin independent, to the bare interaction:

    W_{(i,s)(j,s')} = v_{(i,s)(j,s')} + [v^c chi v^c]_ij

See charge_channel for the definitions of v^c and chi^c. This preserves
spin-rotation invariance exactly, because the same-spin minus
opposite-spin part of W -- the Ising Sz-Sz coupling that would break
SU(2) -- is left as the bare interaction had it.

The alternative, `channel="orbital"`, dresses the full spin-orbital
matrix as W = eps^-1 v. It is simpler and it is what a first reading of
the RPA suggests, but it screens the charge and spin channels with a
single density-density kernel and so DOES break SU(2): on a non-magnetic
reference chi0 is spin-diagonal and the bare interaction's spin structure
spans the commutative algebra {1, sigma_x}, so eps and W stay inside it,
but with the same-spin and opposite-spin entries no longer equal.
Measured on the gapped honeycomb, an exciton multiplet four-fold
degenerate to 1e-14 with the bare interaction splits by 4.3e-3 in the
orbital channel and stays degenerate to 8.2e-15 in the charge one. It is
kept because it is the honest full-matrix RPA and is useful for
quantifying that error; it is not the default.

The two coincide exactly for a spinless Hamiltonian, where there is no
spin to sum over and v^c = v, chi^c = chi0.

The charge channel also cures a second problem for free. A
self-interaction-free density-density matrix is traceless, hence
necessarily indefinite, so the spin-orbital eps drops below one in some
channel and the interaction comes out *enhanced* rather than screened --
the same Stoner enhancement chitk/rpa.py reports as a magnetic
instability. v^c picks up a positive diagonal from the Hubbard term
(v^c_ii = U/2), which restores ordinary screening whenever the model has
a realistic onsite U. With U = 0 the two channels still coincide in that
respect, because then v^c is traceless too.

Note also that bubbles inside W and ladders in the BSE are different
diagram classes, so a full-RPA W with a BSE ladder is the standard
GW-BSE construction and is NOT double counting. The constrained variant
(screening="crpa") excludes the transitions inside the BSE band window
from chi0, which is the right choice when that window is being treated as
a downfolded model solved exactly afterwards.
"""

import numpy as np
from numba import jit,prange
from .. import algebra
from .. import parallel
from .. import gpu
from .. import keywords
from ..check import require_hermitian
from .interaction import (single_frame_interaction,interaction_at_q,qkey,
        bloch_phases,regular_mesh)
from .pairbasis import exciton_nk,refuse_thermal_occupations,select_bands


# screening= of screened_interaction: "rpa" lets every transition
# polarize, "crpa" leaves out those of a band window
_screenings = ("rpa","crpa")
# channel=, where the dielectric matrix is built (see screened_interaction)
_channels = ("charge","orbital")


def get_screening_names():
    """Every value screening= accepts as a string"""
    return sorted(_screenings)


def get_channel_names():
    """Every value channel= of the screening accepts"""
    return sorted(_channels)


def _names(names):
    return ", ".join(repr(n) for n in sorted(names))


def check_screening(screening):
    """Refuse an unknown screening= and return its canonical spelling,
    in any case"""
    screening = keywords.canonical(screening,_screenings)
    if screening not in _screenings:
        raise ValueError("screening must be one of %s, got %r"
                %(_names(_screenings),screening))
    return screening


def check_channel(channel):
    """Refuse an unknown channel= of the screening and return its
    canonical spelling, in any case"""
    channel = keywords.canonical(channel,_channels)
    if channel not in _channels:
        raise ValueError("channel must be one of %s, got %r"
                %(_names(_channels),channel))
    return channel


def _chi_prec(chi_prec):
    """Resolve the precision of the Brillouin zone sum; polarizability_jit
    is complex128 only, which is the case gpu.resolve_prec covers"""
    return gpu.resolve_prec(chi_prec,"chi_prec",
            "bsetk.screening.polarizability_jit")


class ScreenedInteraction():
    """A screened interaction tabulated at the q-points of a k-mesh.

    Unlike the real-space dictionaries the rest of bsetk/ passes around,
    this object exists only ON the mesh: W(q) is the result of a matrix
    inversion at each q, not the Fourier transform of anything short
    ranged. That is exactly what the BSE direct term needs (see .at), and
    is a hard error for anything else (see the note there).

    Attributes:
      qs      (nq,3) the mesh q-points W is tabulated at
      Wq      (nq,norb,norb) the screened interaction at each of them
      chi0    (nq,norb,norb) the polarizability it was built from
      bare    the bare interaction dictionary, for reference
      epsmin  smallest real part of any eigenvalue of eps(q) over the
              mesh -- how close the RPA came to diverging
    """
    def __init__(self,qs,Wq,geometry,nkmesh,chi0=None,bare=None,
            epsmin=None,screening="rpa",channel="charge"):
        self.qs = np.array(qs,dtype=np.float64)
        self.Wq = np.array(Wq,dtype=np.complex128)
        self.geometry = geometry
        self.nkmesh = np.array(nkmesh,dtype=np.int64)
        self.chi0 = chi0
        self.bare = bare
        self.epsmin = epsmin
        self.screening = screening
        self.channel = channel
        self._index = {qkey(q): i for i,q in enumerate(self.qs)}
    def at(self,q):
        """Return W at a q-point of the mesh.

        Raises on any other q rather than snapping to the nearest mesh
        point. That is not defensiveness for its own sake -- the BSE
        direct term only ever needs W at differences of mesh k-points,
        which are mesh points themselves (kernel.qdifference_map), so on
        the intended path this never fires. What does hit it is handing
        this object back in as a plain V=, because the *exchange* term
        needs W at the center-of-mass momentum Q, and get_exciton_bands
        scans Q along a continuous path. Use the screening= argument
        instead (which keeps the exchange term bare, as it should be), or
        get_dict() for something evaluable at arbitrary q."""
        key = qkey(q)
        if key not in self._index:
            raise ValueError("this screened interaction is tabulated only "
                "on the %s k-mesh it was built from, and q = %s is not a "
                "point of it. A screened W(q) is the inverse of a matrix "
                "evaluated at each mesh q, not the Fourier transform of a "
                "short-ranged real-space interaction, so it cannot simply "
                "be evaluated somewhere else. If this came from passing a "
                "ScreenedInteraction as V= to the BSE, use "
                "screening='rpa' instead: that screens the direct term "
                "(which only ever needs mesh q-points) and correctly "
                "leaves the exchange term bare. If you genuinely need W "
                "off the mesh, use .get_dict() and accept its truncation "
                "error"%(list(self.nkmesh),np.array(q)))
        return self.Wq[self._index[key]]
    def get_dict(self,tol=1e-8):
        """Inverse Fourier transform back to a real-space interaction
        dictionary {(n1,n2,n3): matrix}, in the same convention
        interaction.bare_interaction returns.

        This is the escape hatch from the mesh: the result can be
        evaluated at any q, passed as V= to the BSE at a Q off the mesh
        (on an even mesh too, checked against time reversal and against
        screening="rpa" for the direct kernel, bug_audit_6.md), or simply
        inspected/plotted to see how far the screened interaction
        reaches. The mean field takes no V=: a screened-exchange mean
        field needs the bare interaction in its Hartree term and W in its
        Fock term, which is not built (future_development/bse_excitons.md).

        It is not free, though. W(q) on an nk-point mesh determines W(d)
        on exactly nk lattice vectors, so the tail beyond the mesh
        supercell is aliased back in. On an even mesh the lattice vector
        -nk/2 of the zone boundary is the same mesh vector as +nk/2, and
        its weight is split in half between the two (see
        _boundary_images), so that W(d) = W(-d)^dagger holds for every
        vector and W(q) is Hermitian at every q, not only on the mesh.
        Entries whose largest element is below tol are dropped."""
        nq = len(self.qs)
        dim = self.geometry.dimensionality
        ds = _mesh_vectors(self.nkmesh,dim)
        # every lattice vector at once, as one matrix product over q
        ph = np.conj(bloch_phases(self.geometry,self.qs,ds)) # (nq,nd)
        Wq = np.asarray(self.Wq,dtype=np.complex128)
        ms = (ph.T@Wq.reshape(nq,-1)).reshape((len(ds),)+Wq.shape[1:])/nq
        out = dict()
        for d,m in zip(ds,ms):
            images = _boundary_images(d,self.nkmesh,dim)
            for di in images: # split the weight of a zone-boundary vector
                out[di] = out.get(di,0.) + m/len(images)
        return {d:m for d,m in out.items() if np.max(np.abs(m))>tol}
    def __str__(self):
        return ("ScreenedInteraction(%s, %s channel, %d q-points, "
                "min eig eps = %s)"%(self.screening,self.channel,
                    len(self.qs),self.epsmin))


def _mesh_vectors(nkmesh,dim):
    """Lattice vectors dual to a k-mesh, centered around the origin: the
    nk_i values -nk_i//2 ... nk_i-nk_i//2-1 along each periodic direction,
    and 0 along the rest. Centering matters -- the aliased tail of the
    inverse transform is then split symmetrically around the cell instead
    of being dumped entirely on one side. For an even nk_i the range holds
    -nk_i/2 but not +nk_i/2; _boundary_images restores the symmetry."""
    rngs = []
    for i in range(3):
        if i<dim:
            n = int(nkmesh[i])
            rngs.append(list(range(-(n//2),n-(n//2))))
        else: rngs.append([0])
    out = []
    for d0 in rngs[0]:
        for d1 in rngs[1]:
            for d2 in rngs[2]: out.append((d0,d1,d2))
    return out


def _boundary_images(d,nkmesh,dim):
    """The lattice vectors that share the weight of the mesh vector d.

    Along a periodic direction with an even nk_i, the component -nk_i/2
    and the component +nk_i/2 give the same phase at every mesh q, so the
    inverse transform cannot tell them apart. Both are returned, and the
    caller gives each 1/len of the weight (1/2^k for k such directions).
    Any other d is returned alone."""
    from itertools import product
    choices = []
    for i in range(3):
        n = int(nkmesh[i]) if i<dim else 1
        if i<dim and n%2==0 and d[i]==-(n//2): choices.append((d[i],-d[i]))
        else: choices.append((d[i],))
    return list(product(*choices))


@jit(nopython=True,parallel=True,cache=True)
def polarizability_jit(ck,ek,occ,ikq,allowed):
    """Static polarizability chi0_ab(q), see the module docstring.

      ck       (nk,nb,norb) Bloch coefficients, ck[ik,n] = C^{n,k}
      ek       (nk,nb) band energies
      occ      (nk,nb) occupations (1 below the Fermi energy, 0 above)
      ikq      (nk,nq) index of the mesh point k_ik + q_iq
      allowed  (nb,nb) False for transitions excluded from the
               polarization (this is what makes cRPA cRPA)

    The (n,m) double sum is unrestricted; the (f_n - f_m) factor kills the
    same-occupancy terms, so both orderings enter exactly once each. See
    the module docstring for why summing only one of them and doubling is
    wrong on a magnetic mean field."""
    nk,nb,norb = ck.shape
    nq = ikq.shape[1]
    out = np.zeros((nq,norb,norb),dtype=np.complex128)
    for iq in prange(nq): # loop over q-points, in parallel
        acc = np.zeros((norb,norb),dtype=np.complex128)
        rho = np.zeros(norb,dtype=np.complex128)
        for ik in range(nk): # Brillouin zone sum
            jk = ikq[ik,iq] # the mesh point k+q
            for n in range(nb): # first band
                for m in range(nb): # second band
                    df = occ[ik,n] - occ[jk,m] # occupation difference
                    if df==0.: continue # same occupancy, no contribution
                    if not allowed[n,m]: continue # excluded (cRPA)
                    w = df/(ek[ik,n] - ek[jk,m])
                    for a in range(norb): # density form factor
                        rho[a] = np.conj(ck[ik,n,a])*ck[jk,m,a]
                    for a in range(norb): # accumulate the outer product
                        ra = w*rho[a]
                        if ra!=0.:
                            for b in range(norb):
                                acc[a,b] += ra*np.conj(rho[b])
        out[iq] = acc/nk # 1/N, N the number of unit cells
    return out


def mesh_sum_index(kpoints,qs):
    """Return ikq[ik,iq], the index of the mesh point kpoints[ik]+qs[iq].

    geometry.get_kmesh returns a Gamma-centered uniform mesh in fractional
    coordinates, so a mesh k-point plus a mesh q-point is again a mesh
    k-point (modulo a reciprocal lattice vector) and the whole
    polarizability needs only ONE diagonalization per mesh point rather
    than one per (k,q) pair."""
    mesh = regular_mesh(kpoints)
    if mesh is not None and np.allclose(np.asarray(kpoints)[0],0.):
        # integer arithmetic on the multi-indices of the mesh, instead of
        # nk*nq dictionary lookups (5.7 s at 1296 points)
        dim = len(mesh)
        n = np.array(mesh) # points per direction
        qs = np.asarray(qs,dtype=np.float64)
        # q in units of the mesh spacing, and an integer beyond dim
        qn = np.concatenate([qs[:,:dim]*n[None,:],qs[:,dim:]],axis=1)
        iqn = np.rint(qn)
        if np.max(np.abs(qn-iqn))<1e-6:
            idx = np.array(np.unravel_index(np.arange(len(kpoints)),
                mesh)) # (dim,nk)
            s = (idx[:,:,None] + iqn.T[:dim,None,:].astype(np.int64)) \
                    %n[:,None,None]
            return np.ravel_multi_index(tuple(s),mesh).astype(np.int64)
    index = {qkey(k): i for i,k in enumerate(kpoints)}
    nk,nq = len(kpoints),len(qs)
    ikq = np.zeros((nk,nq),dtype=np.int64)
    for ik in range(nk):
        for iq in range(nq):
            key = qkey(kpoints[ik]+qs[iq])
            if key not in index:
                raise ValueError("k+q fell off the k-mesh, which should "
                    "not happen on the Gamma-centered uniform mesh "
                    "get_kmesh returns. Was a custom set of k-points "
                    "passed in?")
            ikq[ik,iq] = index[key]
    return ikq


def mesh_eigenstates(h,nk):
    """Diagonalize h on the k-mesh, returning (kpoints,ek,ck) in the same
    layout PairBasis stores them in -- so a BSE that already has them can
    hand them straight to static_polarizability instead of paying for a
    second set of diagonalizations."""
    from . import pairbasis
    h = h.get_multicell().get_dense()
    kpoints = np.array(h.geometry.get_kmesh(nk=nk),dtype=np.float64)
    ek,ck = pairbasis.mesh_eigenstates(h.get_hk_gen(),kpoints) # one batched solve
    return kpoints,ek,ck


def static_polarizability(h,nk=None,exclude=None,kpoints=None,ek=None,ck=None,
        chi_prec=None):
    """Return (qs,chi0), the static RPA polarizability of h on its k-mesh.

    nk is by default the mesh of the mean-field loop of h, and 10 without
    one (pairbasis.exciton_nk). The states are full or empty, so a loop at a
    temperature that is not small against the gap raises a ValueError, as
    in the pair basis of the excitons.

    chi0 has shape (nq,norb,norb) and qs are the mesh points themselves --
    which are exactly the q-points the BSE direct term asks for, since
    kernel.qdifference_map's distinct k-k' differences of a
    Gamma-centered mesh are mesh points.

    exclude, if given, is a (vbands,cbands) pair: transitions between
    those two sets are left out of the polarization, which is the
    constrained RPA of arXiv:0710.4013.

    kpoints/ek/ck let a caller that has already diagonalized on this mesh
    (a PairBasis, say) pass its own eigenstates in rather than repeating
    the work; they must be on the mesh get_kmesh(nk=nk) returns.

    Whether the Brillouin zone sum runs on the CPU (numba,
    polarizability_jit) or on the GPU (jax, bsetk/screeningjax.py) is the
    package-wide switch of pyqula.gpu. chi_prec is the precision of that
    sum, "single" or "double"; it defaults to "single" under
    pyqula.gpu.set_gpu(True), where a consumer card's double precision is
    an order of magnitude slower, and to "double" on the CPU, whose kernel
    has no single precision path. The eigenstates stay in double either
    way, and chi0 comes back complex128 either way."""
    chi_prec = _chi_prec(chi_prec)
    if h.has_eh:
        raise ValueError("the polarizability is not implemented for "
            "Nambu/BdG Hamiltonians (h.has_eh). The eigenstates of a BdG "
            "Hamiltonian are Bogoliubov quasiparticles, whose occupations "
            "are not fermion densities, so the density-density response "
            "built here would be meaningless -- and a gapped BdG spectrum "
            "is particle-hole symmetric about zero, so nothing downstream "
            "would notice. A superconducting screened interaction needs "
            "the Nambu-resolved response, not this one")
    require_hermitian(h,"the static polarizability")
    given = [x is not None for x in (kpoints,ek,ck)]
    if any(given) and not all(given): raise ValueError("kpoints, ek and ck "
            "reuse eigenstates that are already computed and are given "
            "together or not at all, got only %s"%(", ".join(n for n,x in
                zip(("kpoints","ek","ck"),given) if x),))
    if not any(given):
        kpoints,ek,ck = mesh_eigenstates(h,nk=exciton_nk(h,nk))
    select_bands(ek) # validate: this raises if there is no gap at zero
    occ = np.array(ek<0.,dtype=np.float64) # Fermi energy is zero
    refuse_thermal_occupations(getattr(h,"temperature",None),ek,occ,
            what="the static polarizability",remedy="")
    nb = ek.shape[1]
    allowed = np.ones((nb,nb),dtype=np.bool_)
    if exclude is not None: # constrained RPA
        vb,cb = exclude
        for n in vb:
            for m in cb: allowed[n,m] = False ; allowed[m,n] = False
        # Only occupancy-CHANGING pairs ever contribute, so the window
        # can be vacuous while `allowed` still has plenty of True entries
        # (its diagonal, for one). Check the transitions that matter.
        nocc = int(np.sum(occ[0]))
        left = [(n,m) for n in range(nb) for m in range(nb)
                if ((n<nocc)!=(m<nocc)) and allowed[n,m]]
        if len(left)==0:
            raise ValueError("the constrained-RPA window excludes every "
                "transition that could polarize the system, so chi0 is "
                "identically zero and W is just the bare interaction. "
                "This is what happens when the BSE band window is the "
                "whole spectrum, which is the default (nv=nc=None): "
                "there is then nothing 'outside' the window left to do "
                "the screening. Set nv/nc to a genuine subset of the "
                "bands, or use screening='rpa'")
    qs = kpoints # the q-mesh is the k-mesh
    ikq = mesh_sum_index(kpoints,qs)
    if gpu.get_gpu(): # device path, see bsetk/screeningjax.py
        # imported here, never at module scope: screeningjax flips
        # process-global jax configuration at import time, and the CPU
        # path runs under parallel.pcall's fork-based pool
        from .screeningjax import polarizability_gpu
        chi0 = polarizability_gpu(ck,ek,occ,ikq,allowed,chi_prec=chi_prec)
    else:
        parallel.set_num_threads() # honor parallel.py's thread configuration
        chi0 = polarizability_jit(ck,ek,occ,ikq,allowed)
    chi0 = (chi0 + np.conj(np.transpose(chi0,(0,2,1))))/2. # exactly Hermitian
    return qs,chi0


def spin_collapse(m,ns):
    """Sum a spin-orbital matrix over both spin indices of each site,
    m_ij = sum_{s,s'} m_{(i,s)(j,s')}, giving the site-resolved (charge
    channel) matrix. pyqula orders a spinful basis site-major with spin
    innermost, so site i owns rows/columns 2i and 2i+1."""
    m = np.asarray(m)
    m = m.reshape(ns,2,ns,2) # (site,spin,site,spin)
    return m.sum(axis=(1,3))


def spin_expand(m):
    """The inverse layout operation: spread a site-resolved matrix over
    every spin combination of each site pair, out_{(i,s)(j,s')} = m_ij.
    Used for a screening correction that is spin independent by
    construction, which is exactly what keeps it SU(2) safe."""
    return np.kron(np.asarray(m),np.ones((2,2),dtype=np.complex128))


def charge_channel(vq,chi0q,ns,has_spin):
    """Return (eps, delta), the charge-channel dielectric matrix and the
    screening correction it generates, both over SITE indices.

    This is the standard GW construction, and the reason to prefer it over
    dressing the full spin-orbital matrix is spin-rotation invariance --
    see the module docstring. Screening is a property of the CHARGE
    channel: what polarizes the medium is the total density, and what the
    medium's induced charge acts back on is again the total density. So
    both the response and the coupling to it live on site indices.

      chi^c_ij = sum_{s,s'} chi0_{(i,s)(j,s')}
                 the total-density response, i.e. exactly the quantity
                 chitk/chiAB.py computes as <n_i ; n_j>

      v^c_ij   = (1/4) sum_{s,s'} v_{(i,s)(j,s')}
                 the coupling of one spin-orbital to the total density on
                 another site. The Hartree potential an electron at (i,s)
                 feels from a spin-symmetric density fluctuation dn_j is
                 sum_{s'} v_{(i,s)(j,s')} dn_j/2, which is independent of
                 s for a non-magnetic interaction and equals the average
                 above. Off-site this returns V_ij unchanged; ON-site it
                 returns U/2, NOT U, because a Hubbard term couples only
                 opposite spins and so only half of the site's own density
                 acts on a given electron. That factor is the whole
                 convention question in this construction.

    The screened interaction is then

      W_{(i,s)(j,s')} = v_{(i,s)(j,s')} + [v^c chi v^c]_ij,
                        chi = chi^c (1 - v^c chi^c)^-1

    i.e. the bare interaction keeps its full spin structure and picks up a
    spin-INDEPENDENT correction. Two things follow immediately, and both
    are why this form is the right one rather than the naive eps^-1 v:

      - it is Hermitian, because v^c chi v^c is (the naive left
        multiplication eps^-1 v is not, once eps and v live on different
        index spaces)
      - the same-spin minus opposite-spin part of W, which is the Ising
        Sz-Sz coupling that breaks SU(2), is completely UNCHANGED from the
        bare interaction, since the correction is added equally to every
        spin combination

    For a spinless Hamiltonian there is no spin to sum over, v^c = v and
    chi^c = chi0, so this reduces exactly to W = eps^-1 v.
    """
    if not has_spin: # spinless: the orbital basis is already the site one
        vc,chic = vq,chi0q
    else:
        if vq.shape[0]!=2*ns:
            raise ValueError("a spinful Hamiltonian should have two "
                "spin-orbitals per site, but the interaction is %dx%d for "
                "%d sites. The charge channel has to know which orbitals "
                "belong to which site; use channel='orbital' if this basis "
                "is not site-major with spin innermost"
                %(vq.shape[0],vq.shape[1],ns))
        chic = spin_collapse(chi0q,ns)
        vc = spin_collapse(vq,ns)/4.
    iden = np.identity(ns,dtype=np.complex128)
    eps = iden - vc@chic # charge-channel dielectric matrix
    # delta = (eps^-1 - 1) v^c = v^c chi v^c, the screening correction
    delta = (algebra.inv(eps) - iden)@vc
    delta = (delta + delta.conj().T)/2. # Hermitian, symmetrize roundoff
    return eps,delta


def screened_interaction(h,V=None,nk=None,screening="rpa",exclude=None,
        channel="charge",kpoints=None,ek=None,ck=None,tol=1e-6,
        chi_prec=None):
    """Return the static RPA screened interaction of h as a
    ScreenedInteraction.

      V          the BARE interaction to screen, in the same convention
                 interaction.bare_interaction takes (None reads h.V).
                 Read the module docstring before passing a Hubbard U here
      nk         k-mesh for both the Brillouin zone sum and the q-grid W
                 is tabulated on, by default the one the excitons take
                 (pairbasis.exciton_nk), so that W can be handed to them
      screening  "rpa" (all transitions polarize) or "crpa" (transitions
                 inside the band window given by exclude do not)
      exclude    (vbands,cbands) for "crpa"; ignored for "rpa"
      channel    where the dielectric matrix is built:
                 "charge" (default) builds it on site indices, the
                   standard GW construction -- see charge_channel. This
                   preserves spin-rotation invariance exactly and is what
                   you want on any spinful model
                 "orbital" dresses the full spin-orbital matrix,
                   W = eps^-1 v. Simpler, but it screens the charge and
                   spin channels with a single density-density kernel and
                   so generates an Ising Sz-Sz coupling that breaks SU(2)
                 The two coincide for a spinless Hamiltonian

    Raises if the RPA diverges, i.e. if an eigenvalue of eps(q) reaches
    zero at some q -- that is a charge instability of the mean field at
    that wavevector, and the screened interaction there is infinite."""
    channel = check_channel(channel)
    screening = check_screening(screening)
    nk = exciton_nk(h,nk,V=V)
    if screening=="rpa": exclude = None
    elif exclude is None:
        raise ValueError("screening='crpa' needs the band window to "
            "exclude from the polarization, as exclude=(vbands,cbands)")
    v = single_frame_interaction(h,V=V,what="the screening of the "
            "excitons") # bare interaction, real-space dictionary
    qs,chi0 = static_polarizability(h,nk=nk,exclude=exclude,
            kpoints=kpoints,ek=ek,ck=ck,chi_prec=chi_prec)
    norb = chi0.shape[1]
    if norb!=h.intra.shape[0]:
        raise ValueError("the interaction and the Hamiltonian disagree on "
            "the number of orbitals (%d vs %d)"%(norb,h.intra.shape[0]))
    ns = len(h.geometry.r) # number of sites
    iden = np.identity(norb,dtype=np.complex128)
    Wq = np.zeros(chi0.shape,dtype=np.complex128)
    epsmin,absmin,qmin = None,None,None
    for iq,q in enumerate(qs):
        vq = interaction_at_q(v,h.geometry,q) # bare interaction at q
        if channel=="charge": # dielectric matrix on site indices (GW)
            eps,delta = charge_channel(vq,chi0[iq],ns,h.has_spin)
            Wq[iq] = vq + (spin_expand(delta) if h.has_spin else delta)
        else: # dress the full spin-orbital matrix
            eps = iden - vq@chi0[iq] # dielectric matrix
            Wq[iq] = algebra.inv(eps)@vq
        ev = np.linalg.eigvals(eps)
        # Two conditions, because eps is a product of two Hermitian
        # matrices and neither is definite here, so its eigenvalues need
        # not be real. A real eigenvalue crossing zero is the physical
        # instability and shows up in the real part (and stays caught once
        # the system is past it, where the modulus would be large again);
        # a complex pair passing close to the origin is a near-singular
        # eps that the real part alone would miss.
        emin,amin = np.min(ev.real),np.min(np.abs(ev))
        if epsmin is None or emin<epsmin: epsmin,qmin = emin,q
        if absmin is None or amin<absmin: absmin = amin
    if epsmin<=tol or absmin<=tol:
        raise ValueError("the RPA screening diverges: the dielectric "
            "matrix eps(q) = 1 - v(q) chi0(q) has an eigenvalue reaching "
            "zero (smallest real part %g, smallest modulus %g, tolerance "
            "%g; worst at q = %s), so W = eps^-1 v is infinite there. "
            "This is a charge or spin instability of the mean field at "
            "that wavevector (the same 1 - V chi = 0 condition "
            "chitk.rpa.rpa_kernel_poles reports as a collective mode), "
            "not a numerical problem: the reference state this is being "
            "built on is not stable against it. Reduce the interaction, "
            "or converge a mean field that already accounts for that "
            "order"%(epsmin,absmin,tol,list(qmin)))
    # W = v + v chi0 v + ... is Hermitian term by term; symmetrize away
    # the roundoff the inversion leaves behind
    Wq = (Wq + np.conj(np.transpose(Wq,(0,2,1))))/2.
    return ScreenedInteraction(qs,Wq,h.geometry,
            _nkmesh(h.geometry.dimensionality,nk),
            chi0=chi0,bare=v,epsmin=epsmin,screening=screening,
            channel=channel)


def _nkmesh(dim,nk):
    """Number of mesh points along each periodic direction, as get_kmesh
    lays them out: nk (or nk[i]) along the periodic directions, 1 along
    the rest. get_dict needs it to know how many lattice vectors the
    tabulated W(q) determines."""
    from ..kpointstk.kmesh import nk_per_direction
    out = np.ones(3,dtype=np.int64)
    out[:dim] = nk_per_direction(nk,dim)
    return out
