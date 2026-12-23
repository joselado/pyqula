"""The occupations a converged normal-state mean field was solved with.

A loop at a filling between two whole numbers of states (0.3 of the 12
states of a small island, 3.6 electrons) puts its Fermi level inside a
level, which the Fermi-Dirac weight at the temperature of the loop fills
in part. The converged Hamiltonian has its zero of energy at that Fermi
level. A reader that recomputes the occupations from the energies loses
the fraction in two ways: at a temperature smaller than the one of the
loop a step at zero fills the level fully or not at all, and at the
temperature of the loop the rounding of H, about 1e-15, moves the
occupation of the level by 1e-15/T, 1e-8 at T=1e-7.

So the loop stores the filling it held (h.filling) and the mesh it held
it on (h.filling_nk), and loop_occupations rebuilds the occupations of the
loop from them, at the temperature of the reader. A reader takes its
energies from LoopOccupations.energies, which snaps every eigenvalue to
the multiplet of the loop it belongs to and measures it from the Fermi
level that holds the charge, and its kernels then fill each multiplet as
the loop did. A state with every level full or empty gets None, and is
read as before, bit for bit.

A loop that integrates the occupations over the simplices of its mesh
(integration="triangle" or "qtci") has no partly filled level: its charge is
continuous in the Fermi level. The density matrix and the filling of its
state are read with the same simplex weights, see loop_simplex.
"""
import numpy as np

# the tolerances in energy are in units of max(1,max|energy|), as the rounding
# of the eigenvalues grows with the spectrum. The floor of 1 is for a spectrum
# narrower than the onsite energies it was shifted from: its rounding is the
# one of those energies, which the shifted Hamiltonian does not show
SNAP_TOL = 1e-12 # two eigenvalues closer than this are one multiplet
CHECK_WINDOW = 1e-12 # the Fermi level of the loop may sit this far from zero
LEVEL_WINDOW = 1e-10 # the multiplets this close to zero are kept, at least
PARTIAL_TOL = 1e-9 # an occupation further than this from 0 and 1 is partial
CHECK_TOL = 1e-8 # electrons per state the check of the count accepts


def whole_count(N):
    """N, rounded when it is within 1e-9 of a whole number"""
    if abs(N-round(N))<1e-9: return float(round(N))
    return N


class LoopOccupations():
    """The occupations of the loop at the temperature T of a reader.

    levels: the multiplets of the loop near its Fermi level, one energy
    each. e_cut: the level the energies are measured from, the multiplet
    at the cut. mu: the Fermi level that holds the charge at T, measured
    from e_cut. snap: the energy within which an eigenvalue belongs to a
    multiplet. theta: at T=0, the occupation of the multiplet at the cut.
    partial: whether a multiplet is partly filled at T."""
    def __init__(self,levels,e_cut,mu,T,snap,theta=None,partial=True,
            degeneracy=None):
        self.degeneracy = degeneracy # states of the multiplet at the cut
        self.levels = np.asarray(levels,dtype=float)
        self.e_cut = e_cut
        self.mu = mu
        self.T = T
        self.snap = snap
        self.theta = theta
        self.partial = partial
    def _snap(self,es):
        """es, with every value within self.snap of a multiplet of the loop
        set to the energy of that multiplet"""
        es = np.array(es,dtype=float)
        if len(self.levels)==0: return es
        flat = es.reshape(-1)
        L = self.levels
        i = np.clip(np.searchsorted(L,flat),0,len(L)-1) # the level above
        lo,hi = L[np.maximum(i-1,0)],L[i] # and the one below
        near = np.where(np.abs(flat-lo)<=np.abs(flat-hi),lo,hi)
        ok = np.abs(flat-near)<=self.snap
        flat[ok] = near[ok]
        return es
    def energies(self,es,smearing=None):
        """The energies es (any shape) as the kernels of a reader should
        see them: snapped to the multiplets of the loop and measured from
        the Fermi level that holds the charge. A kernel that occupies them
        with 1/(1+exp(e/T)) at the temperature of the reader then fills
        each multiplet as the loop did. At T=0 the multiplet at the cut
        gets smearing*ln(1/theta-1), which a kernel with that smearing (the
        1e-15 of densitymatrix.nonzero_smearing) turns into theta"""
        es = self._snap(es)
        out = (es-self.e_cut)-self.mu # the cut keeps its digits
        if self.T==0. and self.theta is not None:
            from ..densitymatrix import nonzero_smearing
            s = nonzero_smearing(0. if smearing is None else smearing)
            th = min(max(self.theta,1e-300),1.-1e-16)
            out[es==self.e_cut] = s*np.log(1./th-1.)
        return out
    def occupations(self,es):
        """The occupations of the energies es (any shape) at the
        temperature of the reader, for the readers written in Python"""
        from scipy.special import expit
        from ..densitymatrix import nonzero_smearing
        s = nonzero_smearing(self.T)
        return expit(-self.energies(es,smearing=s)/s)


def build_occupations(es,filling,T_loop=0.,T=None):
    """The LoopOccupations of the eigenvalues es of a loop at T_loop that
    held filling, read at T (None is T_loop), or None.

    None when zero energy is not the Fermi level of that charge at T_loop
    (a Hamiltonian changed after its loop), and when nothing would change:
    no multiplet is partly filled at T and the step or Fermi-Dirac weight
    at zero energy already gives the same occupations, to 1e-9"""
    from scipy.special import expit
    from ..densitymatrix import group_degenerate_levels, nonzero_smearing
    from ..spectrum import get_fermi_energy_T
    if T is None: T = T_loop
    T = max(float(T),0.)
    T_loop = max(float(T_loop),0.)
    es = np.sort(np.asarray(es,dtype=float).reshape(-1))
    n = len(es)
    if n==0: return None
    scale = max(1.,np.max(np.abs(es))) # the energy scale of the rounding
    # every multiplet near the Fermi level gets its mean energy, within
    # max(50 T, 1e-10 scale) of zero for both temperatures
    window = max(50.*max(T,T_loop),LEVEL_WINDOW*scale)
    g = group_degenerate_levels(es,0.,window/50.,tol=SNAP_TOL*scale)
    N = whole_count(filling*n) # the charge of the loop
    # the check: zero energy is still the Fermi level of that charge at
    # the temperature of the loop, else h changed after the loop
    s0 = T_loop if T_loop>0. else nonzero_smearing(0.)*scale
    nlo = np.sum(expit(-(g+CHECK_WINDOW*scale)/s0))
    nhi = np.sum(expit(-(g-CHECK_WINDOW*scale)/s0))
    tau = CHECK_TOL*n
    if not (nlo-tau<=N<=nhi+tau): return None
    levels = np.unique(g[np.abs(g)<window]) # the multiplets near zero
    icut = min(int(np.floor(N)),n-1) # the level that holds the fraction
    e_cut = g[icut]
    if T>0.:
        mu = get_fermi_energy_T(g-e_cut,N/n,T=T,fractional=True)
        # the search stops at 1e-10 T in mu, 1e-11 of an electron in a
        # level; Newton steps on the count take it to the rounding
        for i in range(3):
            occ = expit(-((g-e_cut)-mu)/T)
            dn = np.sum(occ*(1.-occ))/T # the slope of the count
            if not dn>0.: break
            mu = mu-(np.sum(occ)-N)/dn
        occ = expit(-((g-e_cut)-mu)/T)
        theta,degeneracy = None,None
    else: # the closed form of the step
        mu = 0.
        incut = g==e_cut
        nbelow = np.sum(g<e_cut)
        degeneracy = int(np.sum(incut))
        theta = min(max((N-nbelow)/degeneracy,0.),1.)
        occ = np.where(g<e_cut,1.,0.)
        occ[incut] = theta
    partial = bool(np.any((occ>PARTIAL_TOL)&(occ<1.-PARTIAL_TOL)))
    if not partial: # the occupations a reader computes alone
        occ0 = expit(-es/nonzero_smearing(T))
        if np.max(np.abs(occ-occ0))<PARTIAL_TOL: return None
    return LoopOccupations(levels,e_cut,mu,T,SNAP_TOL*scale,theta=theta,
            partial=partial,degeneracy=degeneracy)


def loop_occupations(h,T=None):
    """The occupations of the loop that produced h, at the temperature T
    of a reader (None is the temperature of the loop, h.temperature), as a
    LoopOccupations, or None.

    None when h carries no filling (h.filling, set by the normal-state
    mean-field loops at a filling and by set_filling), for a Nambu or a
    non-Hermitian h, when h changed after its loop so that zero energy no
    longer holds the charge, and when no level is partly filled, so that
    the reader computes the same occupations alone. It diagonalizes the
    mesh of the loop once, eigenvalues only"""
    filling = getattr(h,"filling",None) # absent on older pickles
    nk = getattr(h,"filling_nk",None)
    if filling is None or nk is None: return None
    if np.ndim(filling)>0: return None # one filling per site
    if h.has_eh or h.non_hermitian: return None
    from ..filling import eigenvalues
    T_loop = getattr(h,"temperature",0.)
    if T_loop is None: T_loop = 0.
    es = eigenvalues(h,nk=nk)
    return build_occupations(es,filling,T_loop=T_loop,T=T)


def loop_simplex(h,T=None,nk=None):
    """How a readout of h at the temperature T (None is the one of the
    loop) sums the k-mesh nk (None is the one of the loop) with the
    simplex weights of the loop that produced h: (nk,mu,filling), the
    mesh, the Fermi level that holds the filling of the loop at T, and
    that filling as the simplices count it. None when the readout sums the
    k-points instead.

    A loop with integration="triangle" (or "qtci", the same weights on
    interpolated bands) holds its filling in the integral over the
    simplices, and its Fermi level is the one of that integral. In a metal
    the sum over the points of the same mesh gives another charge at this
    level, 0.257 instead of 0.3 for a square-lattice ferromagnet at nk=12
    and T=1e-7. So a readout on the mesh of the loop takes the weights of
    the loop. On another mesh it is a sum over the points, as it is when
    zero energy does not hold the filling on the simplices (a Hamiltonian
    changed after its loop)"""
    integration = getattr(h,"integration",None) # absent on older pickles
    if integration not in ("triangle","qtci"): return None
    filling = getattr(h,"filling",None)
    loop_nk = getattr(h,"filling_nk",None)
    if filling is None or loop_nk is None: return None
    if np.ndim(filling)>0 or np.ndim(loop_nk)>0: return None
    if h.has_eh or h.non_hermitian or h.dimensionality==0: return None
    if getattr(h,"nk",None)!=loop_nk: return None # a supercell or a ribbon
    if nk is None: nk = loop_nk
    if np.ndim(nk)>0 or nk!=loop_nk: return None
    from ..dmtk import simplexdm
    T_loop = max(float(getattr(h,"temperature",0.) or 0.),0.)
    T = T_loop if T is None else max(float(T),0.)
    tol = CHECK_TOL
    if integration=="qtci": # the bands are interpolated again here, so the
        # charge repeats to the error of the interpolation
        tol = max(tol,_qtci_tolerance(h))
        from ..qtcitk.densitymatrix_qtci import mesh_exponent, _energies
        R = mesh_exponent(nk)
        n,es = 2**R,_energies(h,R,_qtci_tolerance(h))[0]
    else: n,es = nk,simplexdm._Mesh(h,nk).energies()
    def count(mu,T): # electrons per state
        return simplexdm.simplex_charge(h.dimensionality,n,es,mu=mu,
                T=T)/es.shape[1]
    if abs(count(0.,T_loop)-filling)>tol: return None
    if T==T_loop: mu = 0.
    else: mu = simplexdm.fermi_from_energies(h.dimensionality,n,es,filling,
            T=T)
    return nk,mu,count(mu,T)


def _qtci_tolerance(h):
    """The tolerance of the interpolations of the "qtci" loop of h"""
    return getattr(h,"integration_tolerance",1e-6)


def loop_simplex_dm(h,ds,T=None,nk=None):
    """The density matrix {d: matrix} of h for the lattice vectors ds with
    the simplex weights of the loop that produced h, or None when the
    readout sums the k-points, see loop_simplex"""
    found = loop_simplex(h,T=T,nk=nk)
    if found is None: return None
    nk,mu,_ = found
    if T is None: T = h.temperature
    if mu!=0.:
        h = h.copy()
        h.shift_fermi(-mu)
    if h.integration=="qtci":
        from ..qtcitk.densitymatrix_qtci import full_dm_qtci
        return full_dm_qtci(h,ds,nk=nk,T=T,tolerance=_qtci_tolerance(h))
    from ..dmtk import simplexdm
    return simplexdm.get_dm(h,ds,nk=nk,T=T)


def fermi_level(es,filling,T=0.):
    """The Fermi level that holds filling of the eigenvalues es at T: the
    Fermi-Dirac level for T>0, and for T=0 the level that is partly
    filled, or the midpoint between the last full and the first empty
    level for a whole count"""
    from ..spectrum import get_fermi_energy_T
    from ..filling import get_fermi_energy
    if T is not None and T>0.:
        return get_fermi_energy_T(es,filling,T=T,fractional=True)
    return get_fermi_energy(es,filling,fractional=True)


def refuse_partial_step(h,what,remedy,ref=None):
    """Raise a ValueError when the occupations of the loop of h at T=0
    fill a level in part, which a routine whose occupations are a step
    cannot hold. what names the routine and remedy the ways out. ref is
    loop_occupations(h,T=0.) when the caller has it already. Returns ref
    otherwise"""
    if ref is None: ref = loop_occupations(h,T=0.)
    if ref is None or not ref.partial: return ref
    raise ValueError(what+" takes step occupations, every level full or "
        +"empty, and the mean-field loop of this Hamiltonian (filling "
        +str(h.filling)+") filled the level at E=%.3e"%ref.e_cut+", "
        +str(ref.degeneracy)+" states on its mesh, only in part, with "
        +"occupation %.6f"%ref.theta+" each at T=0. "+remedy)
