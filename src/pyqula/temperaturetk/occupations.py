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
state are read with the same simplex weights, see loop_simplex. It stores
the filling the simplices count at the end in h.simplex_filling. When it
runs at a given chemical potential (fermi=) it holds no filling, and this
one tells whether the Hamiltonian changed after its loop. simplex_energy is
the band energy with the same weights.

readout_nk gives the k-mesh of a readout that sums the points of a mesh and
is called without nk.
"""
import numpy as np

from ..kpointstk.kmesh import filling_nk, nk_per_direction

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
    mean-field loops at a filling and by set_filling), for a Nambu h (whose
    readouts take them from its electrons, see normal_state) or a
    non-Hermitian one, when h changed after its loop so that zero energy no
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


def normal_state(h):
    """The normal state that a Nambu h without pairing doubles, its electron
    block, with what h carries of the loop, or None for any other h.

    Without a pairing the electrons and the holes do not mix, so h is the
    same state as its electron block, the holes being the electrons that
    are missing. But a level at the Fermi energy meets its own hole there,
    both at zero energy, and the eigenvectors of h are then any mixture of
    the two. So the fraction of a partly filled level cannot be given to
    the states of h, and the readouts take it from the electrons alone"""
    if not h.has_eh or h.non_hermitian: return None
    from ..spectrum import _is_paired
    if _is_paired(h): return None
    h0 = h.copy()
    h0.remove_nambu()
    return h0


def partly_filled_normal_state(h,T=None):
    """The normal_state of h and its loop_occupations at T when a level of it
    is partly filled, and (None,None) otherwise"""
    if getattr(h,"filling",None) is None: return None,None
    h0 = normal_state(h)
    ref = None if h0 is None else loop_occupations(h0,T)
    return (None,None) if ref is None else (h0,ref)


def nambu_density_matrix(dm):
    """The density matrices {d: matrix} of the Nambu doubling of a normal
    state without pairing, from the ones of the normal state. The matrix
    minus one half is odd in H, so it doubles as H does"""
    from ..superconductivity import build_eh
    out = dict()
    for (d,m) in dm.items():
        half = 0. if np.any(d) else 0.5 # the anticommutator, in the cell
        m = np.asarray(m) - half*np.identity(len(m))
        m = np.asarray(build_eh(m,is_sparse=False))
        out[d] = m + half*np.identity(len(m))
    return out


def _same_mesh(h,nk1,nk2):
    """Whether nk1 and nk2 are the same mesh of h, each of them one number
    or one per direction. None is no mesh"""
    if nk1 is None or nk2 is None: return False
    if h.dimensionality==0: return np.array_equal(nk1,nk2)
    from ..kpointstk.kmesh import nk_per_direction
    return nk_per_direction(nk1,h.dimensionality)==nk_per_direction(nk2,
            h.dimensionality)


def _loop_mesh(h):
    """The k-mesh the loop of h was converged on (h.nk), or None without a
    loop and when set_filling moved the Fermi level on another mesh"""
    nk = getattr(h,"nk",None) # absent on older pickles
    filling_nk = getattr(h,"filling_nk",None)
    if filling_nk is not None and not _same_mesh(h,nk,filling_nk):
        return None
    return nk


VEV_NK = 30 # the fewest points per direction of an expectation value


def vev_nk(h):
    """The default k-mesh of an expectation value: the one of a count of
    electrons (kpointstk.kmesh.filling_nk), and at least VEV_NK points per
    direction. The moment of a metal in a field is off by 4 percent with 30
    points in two dimensions, and the bond of a chain by the same"""
    if h.dimensionality==0: return 1
    return [max(VEV_NK,n) for n in filling_nk(h)]


def level_nk(h):
    """The default k-mesh of a search of the Fermi level: the one of the loop
    that produced h, on which its filling has the level at zero, and
    without a loop the one of a count of electrons (kpointstk.kmesh.filling_nk)"""
    return readout_nk(h,None,filling_nk(h),charge=False)


def readout_nk(h,nk,default,charge=True):
    """The k-mesh of a readout of h that sums the points of the mesh: nk if
    given, else the mesh of the loop that produced h (h.nk), else default.
    On another mesh the state holds another charge.

    With charge=True (get_filling and the density matrix) the mesh on which
    set_filling fixed the charge comes before default too. The expectation
    values (charge=False) keep default there: the charge is a sum the Fermi
    level was fitted to, and the moment of a metal is not. At filling 0.27
    of a square lattice in a field of 0.3, 10 points per direction give
    1.5 times the moment, and 30 points 0.9 times.

    The points of the mesh of a loop with integration="triangle" or "qtci"
    hold another charge than its simplices, 0.326 instead of 0.3 for a
    square-lattice ferromagnet at nk=12. A readout that has no simplex
    weights for its state (the Nambu state or a supercell made from it or a
    Hamiltonian changed after the loop) has nothing to gain from this mesh,
    so it takes the finer one of it and default"""
    if nk is not None: return nk
    if getattr(h,"simplex_filling",None) is not None:
        nk = getattr(h,"nk",None)
        if nk is None: return default
        d = max(h.dimensionality,1) # both with one number per direction
        return np.maximum(nk_per_direction(nk,d),
                nk_per_direction(default,d)).tolist()
    nk = _loop_mesh(h)
    if nk is None and charge: nk = getattr(h,"filling_nk",None)
    return default if nk is None else nk


_SIMPLEX = ("triangle","qtci") # the loops that integrate over simplices


def _has_simplices(h,nk):
    """Whether the simplices of the loop of h exist on the mesh nk: the
    quantics grid of "qtci" needs the same points in every direction, which
    a supercell repeated differently in each one does not have"""
    if h.integration!="qtci": return True
    from ..kpointstk.kmesh import nk_per_direction
    return len(set(nk_per_direction(nk,h.dimensionality)))==1


def simplex_energy(h,nk=None,fermi=0.):
    """The band energy of h below fermi on the k-mesh nk (None is the one of
    the loop) integrated over the simplices of the mesh, as in the loop that
    produced h, or None when h does not come from a loop with
    integration="triangle" or "qtci" or nk is not its mesh.

    The energy is the one below fermi whatever charge this is, so a
    Hamiltonian of the same cell whose terms changed after the loop keeps
    the integration. The Nambu state made from a normal state does not
    (superconductivity.turn_nambu ends the record of the loop). A supercell
    along the lattice vectors has the same energy, as long as it keeps the
    mesh of the loop. A tilted one has another mesh, and a "qtci" loop has no
    simplices in a supercell whose mesh is not the same in every direction,
    see _has_simplices. Their energies differ from the one of h by the error
    of the quadrature, unless all of them are summed over the same points"""
    if getattr(h,"integration",None) not in _SIMPLEX: return None
    if h.non_hermitian or h.dimensionality==0: return None
    loop_nk = _loop_mesh(h) if nk is None else h.nk
    if nk is None: nk = loop_nk
    if not _same_mesh(h,nk,loop_nk) or not _has_simplices(h,nk): return None
    if h.integration=="qtci":
        from ..qtcitk.densitymatrix_qtci import band_energy_qtci
        return band_energy_qtci(h,nk=nk,tolerance=_qtci_tolerance(h),
                mu=fermi)
    from ..dmtk import simplexdm
    return simplexdm.band_energy(h,nk=nk,mu=fermi)


def loop_simplex(h,T=None,nk=None):
    """How a readout of h at the temperature T (None is the one of the
    loop) sums the k-mesh nk (None is the one of the loop) with the
    simplex weights of the loop that produced h: (nk,mu,filling), the
    mesh, the Fermi level at T, and the filling as the simplices count it.
    The Fermi level is the one that holds the filling of the loop, and
    zero, the chemical potential of the loop, when it was given one
    (fermi=). None when the readout sums the k-points instead.

    A loop with integration="triangle" (or "qtci", the same weights on
    interpolated bands) holds its filling in the integral over the
    simplices, and its Fermi level is the one of that integral. In a metal
    the sum over the points of the same mesh gives another charge at this
    level, 0.257 instead of 0.3 for a square-lattice ferromagnet at nk=12
    and T=1e-7. So a readout on the mesh of the loop takes the weights of
    the loop. On another mesh it is a sum over the points, as it is when
    zero energy does not hold the filling on the simplices (a Hamiltonian
    changed after its loop). A Nambu state needs none of this: its simplex
    weights are the sum over the points (dmtk.simplexdm)"""
    integration = getattr(h,"integration",None) # absent on older pickles
    if integration not in _SIMPLEX: return None
    filling = getattr(h,"filling",None)
    loop_nk = getattr(h,"filling_nk",None)
    held = filling is not None # the filling, or the chemical potential
    if not held:
        filling = getattr(h,"simplex_filling",None)
        loop_nk = getattr(h,"nk",None)
    if filling is None or loop_nk is None: return None
    if np.ndim(filling)>0: return None # one filling per site
    if h.has_eh or h.non_hermitian or h.dimensionality==0: return None
    if getattr(h,"nk",None) is None: return None # a supercell or a ribbon
    if not _same_mesh(h,h.nk,loop_nk): return None
    if nk is None: nk = loop_nk
    if not _same_mesh(h,nk,loop_nk) or not _has_simplices(h,nk): return None
    from ..dmtk import simplexdm
    from ..topologytk.green import scaled_energy
    T_loop = max(float(getattr(h,"temperature",0.) or 0.),0.)
    T = T_loop if T is None else max(float(T),0.)
    tol = CHECK_TOL
    if integration=="qtci": # the bands are interpolated again here, so the
        # charge repeats to the error of the interpolation
        tol = max(tol,_qtci_tolerance(h))
        from ..qtcitk.densitymatrix_qtci import loop_exponent, _energies
        R = loop_exponent(h,nk)
        n,out = 2**R,_energies(h,R,_qtci_tolerance(h))
        es,corners = out[0],out[4]
    else:
        mesh = simplexdm._Mesh(h,nk)
        n,es,corners = nk,mesh.energies(),mesh.corners
    es = corners.to_corners(es)
    def count(mu,T): # electrons per state
        return simplexdm.simplex_charge(h.dimensionality,n,es,mu=mu,
                T=T,simplex_mesh=corners.simplices)/es.shape[1]
    if abs(count(0.,T_loop)-filling)>tol: return None
    if T==T_loop or not held: mu = 0.
    else: mu = simplexdm.fermi_from_energies(h.dimensionality,n,es,filling,
            T=T,scale=scaled_energy(h,1.),simplex_mesh=corners.simplices)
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


def loop_simplex_states(h,T=None,nk=None):
    """The states of h on the mesh of the loop with the simplex weights of
    that loop, for a readout that is applied to each state at its k-point:
    a generator of (ks,U,w), the k-points of a batch, their eigenvectors
    U[k,:,n] and the weights w[k,n], normalized as in
    dmtk.simplexdm.simplex_weights. None when the readout sums the k-points,
    see loop_simplex. After a "qtci" loop every point of its mesh is
    diagonalized, since the operator is needed at all of them"""
    found = loop_simplex(h,T=T,nk=nk)
    if found is None: return None
    nk,mu,_ = found
    if T is None: T = h.temperature
    if h.integration=="qtci":
        from ..qtcitk.densitymatrix_qtci import loop_exponent
        nk = 2**loop_exponent(h,nk)
    from ..dmtk import simplexdm
    return simplexdm.occupied_states(h,nk=nk,T=T,mu=mu)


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
