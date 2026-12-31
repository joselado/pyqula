import numpy as np
from . import algebra
from . import keywords
from .kpointstk.kmesh import filling_nk
from .temperaturetk.occupations import level_nk




def check_filling(filling):
  """Complain if the filling is not a fraction of the occupied states.

  The convention throughout pyqula is that filling is the fraction of
  *all* the states of the Hamiltonian that are occupied, so it must lie
  in [0,1] (half filling is 0.5, both for spinful and spinless
  Hamiltonians). Values outside that range used to be accepted silently:
  a negative filling wrapped around through negative indexing and
  returned the Fermi energy of filling 1+f. A per-site array of fillings
  is checked element by element, with the same convention per site."""
  if filling is None: return # nothing to check
  f = np.asarray(np.real(filling),dtype=float)
  if not np.all(np.isfinite(f)) or np.any(f<0.0) or np.any(f>1.0):
      raise ValueError("filling must be a fraction of the total number of "
        +"states, i.e. in [0,1] (half filling is 0.5), got "+str(filling)
        +". If you meant electrons per site, divide by the number of "
        +"states per site.")


def get_fermi_energy(es,filling,fermi_shift=0.0,
        e_reg = 1e-5, # energy regularization for fully filled/empty
        fractional=False):
  """Return the Fermi energy of the eigenvalues es at T=0.

  fractional=False rounds the count len(es)*filling to a whole number of
  states and cuts midway between the last full and the first empty one.
  fractional=True keeps a count further than 1e-9 from a whole number:
  the Fermi level is then the level that holds the fraction,
  sorted(es)[floor(count)], which a reader fills in part
  (temperaturetk.occupations). A whole count keeps the midpoint."""
  check_filling(filling) # complain about a meaningless filling
  ne = len(es)
  if fractional:
      N = ne*filling
      if abs(N-round(N))>1e-9 and 0<N<ne: # the level that holds it
          return np.sort(es)[int(np.floor(N))] + fermi_shift
  ifermi = int(round(ne*filling)) # index for fermi
  sorte = np.sort(es) # sorted eigenvalues
  if ifermi>=ne: return sorte[-1] + fermi_shift + e_reg
  elif ifermi==0: return sorte[0] + fermi_shift - e_reg
  else:
      fermi = (sorte[ifermi-1] + sorte[ifermi])/2.+fermi_shift # fermi energy
      return fermi




def eigenvalues(h0,nk=None,notime=True):
    """Return all the eigenvalues of a Hamiltonian. For a non-Hermitian one
    these are the real parts of its complex eigenvalues, the ones a Fermi
    energy cuts (as spectrum.get_fermi4filling and
    densitymatrix.biorthogonal_dm occupy the states). nk=None is the mesh
    of a count of electrons (kpointstk.kmesh.filling_nk)"""
    if nk is None: nk = filling_nk(h0)
    if h0.non_hermitian: # a Hermitian eigensolver would read half of H
        from .densitymatrix import nonhermitian_eigenvalues
        return nonhermitian_eigenvalues(h0.get_dense(),nk=nk).real
    from . import klist
    from .htk.eigenvectors import peigvalsh_bloch
    h = h0.copy() # copy hamiltonian
    h = h.get_dense()
    ks = klist.kmesh(h.dimensionality,nk=nk) # get grid
    hkgen = h.get_hk_gen() # get generator
    es = peigvalsh_bloch(hkgen,ks) # batched eigh
    es = es.reshape(es.shape[0]*es.shape[1])
    return es # return all the eigenvalues


def set_filling(h,filling=0.5,average=True,**kwargs):
    """Function to set the filling.

    A scalar filling is enforced on average (average=True, one shift of
    the Fermi energy) or on every site (average=False, one onsite energy
    per site). An array of fillings, one per site, can only be enforced
    site by site, so it always takes the second route. The keywords of the
    first route (nk, T, extrae, mode, delta, scale) are in
    set_average_filling, and those of the second (nk, T) in
    set_individual_filling."""
    if np.ndim(filling)>0: # per-site fillings
        n = len(h.geometry.r) # number of sites
        if len(filling)!=n:
            raise ValueError("a per-site filling needs one value per site, "
                    +"got "+str(len(filling))+" values for "+str(n)+" sites")
        return set_individual_filling(h,filling=np.asarray(filling),
                **kwargs)
    if average:
        return set_average_filling(h,filling=filling,**kwargs)
    else:
        return set_individual_filling(h,filling=filling,**kwargs)


def _state_temperature(h):
    """The temperature of the loop that produced h, zero for any other"""
    T = getattr(h,"temperature",0.) # absent on older pickles
    return 0. if T is None else T


def set_average_filling(h,filling=0.5,nk=None,extrae=0.,
    mode="ED",T=None,scale=None,delta=None):
    """
    Set the filling of a Hamiltonian
    - nk = None, number of kpoints in each direction. By default it follows
      the size of the cell (kpointstk.kmesh.filling_nk): 300 for a chain or a
      square lattice with one orbital, 150 for a honeycomb lattice, and
      at least 10. After a mean-field loop that sums the points of its
      mesh it is this mesh, so the filling of the loop leaves h as it is.
      mode="KPM" takes 10, which moves the level of a metal with one site by
      up to a few tenths of the hopping
    - filling = 0.5, filling of the lattice
    - extrae = 0.0, number of extra electrons per unit cell
    - mode = "ED", exact diagonalization, or "KPM", Chebyshev expansion,
      which is always taken above the dimension algebra.maxsize
    - T = None, temperature of the occupations, None for the one of h
      (h.temperature, a step for a Hamiltonian that does not come from a
      mean-field loop)
    - delta = None, energy resolution of the Chebyshev expansion, and
      scale = None, its energy scale, estimated when it is not given. Both
      belong to mode="KPM"

    A filling between two whole numbers of states (0.3 of 12 states)
    puts the Fermi level on the level that holds the fraction, at the
    temperature T, and h keeps the filling (h.filling, on the mesh
    h.filling_nk), so that the readouts fill that level in part:
    h.get_filling() then gives 0.3 and not 4/12 (temperaturetk.occupations).
    A whole count keeps the midpoint between the last full and the first
    empty level. With a T that is not the temperature of h no filling is
    kept, and the readouts need the same T: h.get_filling(T=T).

    The KPM route takes the Fermi level of the Chebyshev count
    (kpmtk.densitymatrix_kpm.get_fermi4filling_kpm) and keeps no filling.
    With a pairing the filling is the one of the paired state: the level of
    the normal state is shifted until the electrons of the occupied BdG
    states hold it (spectrum.paired_fermi_energy), which takes several
    diagonalizations of the mesh. Where the charge of a paired state without
    a gap jumps on the mesh, the level fills the state at the jump in part,
    at the smearing of the density matrix. It keeps the k-mesh of the count
    for get_filling (h.filling_nk) but no filling. A Nambu Hamiltonian
    without pairing is its normal state, and gets the Fermi level and the
    filling of it. Both are always done by exact diagonalization
    """
    modes = ("ED","KPM")
    mode = keywords.canonical(mode,modes)
    if mode not in modes:
        raise ValueError("unknown mode "+repr(mode)+"; set_filling accepts "
                +", ".join(repr(m) for m in modes))
    kpm_only = scale is not None or delta is not None
    n = h.intra.shape[0] # dimension
    fill = filling + extrae/(n//2 if h.has_eh else n) # electron orbitals
    check_filling(fill)
    T_state = _state_temperature(h)
    if T is None: T = T_state
    if n>algebra.maxsize and not h.has_eh: # use the KPM method
        mode="KPM"
        print("Using KPM in set_filling")
    if nk is None: nk = 10 if mode=="KPM" else level_nk(h)
    if h.has_eh: # from the Fermi level of the normal state
        if mode=="KPM" or kpm_only:
            raise NotImplementedError("set_filling of a Nambu Hamiltonian is "
                "only implemented by exact diagonalization; use mode='ED', "
                "without delta and scale")
        h0 = h.copy()
        h0.remove_nambu()
        from .spectrum import _is_paired
        paired = _is_paired(h)
        if not paired and not h.non_hermitian: # the one of the normal state
            from .temperaturetk.occupations import fermi_level
            ef = fermi_level(eigenvalues(h0,nk=nk,notime=True),fill,T=T)
        elif T>0.: # the Fermi-Dirac level, which holds a fraction too
            ef = h0.get_fermi4filling(fill,nk=nk,T=T,fractional=True)
        else: # on the level that holds a fraction, as a paired loop starts
            from .spectrum import bdg_start
            ef = bdg_start(h,fill,nk=nk)
        from .spectrum import paired_fermi_energy
        ef = paired_fermi_energy(h,fill,ef,nk=nk,T=T) # with the pairing
        h.filling = h.filling_nk = None
        h.add_onsite(-ef)
        if T==T_state:
            h.filling_nk = nk # the mesh that holds the charge
            h.simplex_filling = None # and not the simplices of a loop
            if not paired and not h.non_hermitian: h.filling = fill
        return
    if mode=="KPM": # use KPM
        # the count of the Chebyshev moments of the whole spectrum, with
        # the occupations of the KPM density matrix (no energy window)
        from .kpmtk.densitymatrix_kpm import get_fermi4filling_kpm
        efermi = get_fermi4filling_kpm(h,fill,nk=nk,T=T,scale=scale,
                delta=delta)
    else: # dense Hamiltonian, use ED
        if kpm_only:
            raise ValueError("delta and scale set the Chebyshev expansion of "
                "set_filling(mode='KPM'); mode='ED' has no resolution to "
                "choose, and T is the temperature of the occupations")
        es = eigenvalues(h,nk=nk,notime=True)
        from .temperaturetk.occupations import fermi_level
        efermi = fermi_level(es,fill,T=T)
    h.filling = h.filling_nk = None
    h.shift_fermi(-efermi) # shift the fermi energy
    if mode=="ED" and T==T_state and not h.non_hermitian:
        h.filling,h.filling_nk = fill,nk # the filling it holds
        h.simplex_filling = None # and on the points of the mesh


# set_individual_filling solves with occupations at least this wide in
# energy, or in units of the largest hopping t when t<1, since a step on a
# k-mesh cannot hold every set of fillings, and accepts an error of the
# filling of a site below the tolerance
_SITE_FILLING_WIDTH = 1e-2
_SITE_FILLING_TOL = 1e-5


def set_individual_filling(h,filling=0.5,nk=None,T=None):
    """Set the fillings of all the sites, with one onsite energy per site.

    `filling` keeps the convention of check_filling -- the fraction of all
    the states that are occupied, in [0,1] -- while get_vev returns an
    occupancy per site, which runs to 2 for a spinful Hamiltonian.
    `filling` is either a scalar, the same on every site, or an array with
    one value per site.

    - nk = None, number of kpoints in each direction, by default those of
      h.get_vev (temperaturetk.occupations.readout_nk)
    - T = None, temperature of the occupations, None for the one of h
      (h.temperature)

    The occupations are Fermi-Dirac ones at T, and at the width of 0.01,
    or 0.01*t for a largest hopping t<1, when T is lower.
    With them the onsite energies are unique, the ones of the minimum of a
    convex function, for fillings between 0 and 1. A site hybridized with
    the others is empty or full only at an infinite onsite energy, so
    fillings of 0 and 1 are aimed at 1e-6 away. The search starts at the
    Fermi level of the average filling. Where the occupations are flat in
    the onsite energies, as with the Fermi level in a gap of the k-mesh,
    it follows the solution from wide occupations down to that width. A set
    of fillings that is not reached raises a ValueError"""
    check_filling(filling) # complain about a meaningless filling
    from scipy.optimize import fsolve
    from .spectrum import normal_fermi4filling
    if T is None: T = _state_temperature(h)
    if nk is None:
        from .temperaturetk.occupations import readout_nk, vev_nk
        nk = readout_nk(h,None,vev_nk(h),charge=False)
    from .multicell import hopping_scale
    t = hopping_scale(h) or 1. # a zero Hamiltonian has no scale of its own
    width = max(T,_SITE_FILLING_WIDTH*min(1.,t))
    # states per site, counting only the electron sector: the occupation
    # get_vev returns for a Nambu Hamiltonian is that of its electron
    # sector (operators.vev_operator)
    nper = 2 if h.has_spin else 1
    h0 = h.copy()
    h0.filling = h0.filling_nk = None # no one filling of the whole system
    def site_fillings(ons,w):
        """Filling of every site, for occupations of width w"""
        hi = h0.copy()
        hi.add_onsite(ons) # add these onsites
        return hi.get_vev(delta=w,nk=nk)/nper
    def error(ons,w): return np.max(np.abs(site_fillings(ons,w)-filling))
    small = _SITE_FILLING_TOL/10. # 1e-6
    target = np.clip(filling,small,1.-small)
    def solve(widths):
        """The onsite energies, following the solution along the widths,
        and their error at the last one"""
        mu = normal_fermi4filling(h0,np.mean(filling),nk=nk,T=widths[0],
                fractional=True)
        x = np.full(len(h.geometry.r),-mu)
        for w in widths:
            if error(x,w)<1e-12: continue # already there
            x = fsolve(lambda ons: site_fillings(ons,w)-target,x,
                    xtol=1e-10,factor=1.,full_output=True)[0]
        return x,error(x,width)
    x,err = solve([width])
    if not err<_SITE_FILLING_TOL: # from the width of the spectrum down
        spread = max(np.ptp(eigenvalues(h0,nk=nk)),width)
        nw = 2 + int(np.ceil(np.log2(spread/width))) # halving it
        x,err = solve(np.geomspace(spread,width,nw))
    if not err<_SITE_FILLING_TOL:
        raise ValueError("no onsite energies were found that give the "
            "fillings "+str(filling)+" on the sites: the filling of one site "
            "is still off by %.1e, with occupations of width %g on a k-mesh "
            "with nk=%s"%(err,width,nk)+". A larger T or a denser mesh makes "
            "the search easier")
    h.filling = h.filling_nk = None
    h.add_onsite(x)
    return h
