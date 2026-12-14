import numpy as np
from . import algebra
from . import parallel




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




def eigenvalues(h0,nk=10,notime=True):
    """Return all the eigenvalues of a Hamiltonian. For a non-Hermitian one
    these are the real parts of its complex eigenvalues, the ones a Fermi
    energy cuts (as spectrum.get_fermi4filling and
    densitymatrix.biorthogonal_dm occupy the states)"""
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
    site by site, so it always takes the second route."""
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


def set_average_filling(h,filling=0.5,nk=10,extrae=0.,
    mode="ED",**kwargs):
    """
    Set the filling of a Hamiltonian
    - nk = 10, number of kpoints in each direction
    - filling = 0.5, filling of the lattice
    - extrae = 0.0, number of extra electrons

    A filling between two whole numbers of states (0.3 of 12 states)
    puts the Fermi level on the level that holds the fraction, at the
    temperature of the loop that produced h (h.temperature, a step for
    any other Hamiltonian), and h keeps the filling (h.filling, on the
    mesh h.filling_nk), so that the readouts fill that level in part:
    h.get_filling() then gives 0.3 and not 4/12 (temperaturetk.occupations).
    A whole count keeps the midpoint between the last full and the first
    empty level. The KPM route takes the Fermi level of the Chebyshev count
    (kpmtk.densitymatrix_kpm.get_fermi4filling_kpm) and keeps no filling
    """
    h.filling = h.filling_nk = None # set below, by the exact route
    if h.has_eh: # the Fermi level of the normal state, as the start of
        # a paired loop (spectrum.bdg_start): on the level that holds a
        # fraction, a Nambu h keeps no filling
        from .spectrum import bdg_start
        T = getattr(h,"temperature",0.)
        T = 0. if T is None else T
        ef = bdg_start(h.get_fermi4filling(filling,nk=nk),h,filling,nk=nk,
                T=T) # fermi energy
        h.add_onsite(-ef)
        return
    fill = filling + extrae/h.intra.shape[0] # filling
    n = h.intra.shape[0]
    use_kpm = False
    if n>algebra.maxsize: # use the KPM method
        mode="KPM"
        print("Using KPM in set_filling")
    if mode=="KPM": # use KPM
        # the count of the Chebyshev moments of the whole spectrum, with
        # the occupations of the KPM density matrix (no energy window)
        from .kpmtk.densitymatrix_kpm import get_fermi4filling_kpm
        T = getattr(h,"temperature",0.)
        # the resolution as in get_dos(mode="KPM"): delta sets the number
        # of polynomials through the Jackson kernel at the scale
        kpmkw = {k:kwargs[k] for k in ("scale",) if k in kwargs}
        if kwargs.get("delta") is not None:
            from .kpmtk.kernels import jackson_npol
            from .kpmtk.densitymatrix_kpm import _estimate_kpm_scale
            from . import klist
            if "scale" not in kpmkw:
                kpmkw["scale"] = _estimate_kpm_scale(h.get_hk_gen(),
                        klist.kmesh(h.dimensionality,nk=nk))
            kpmkw["npol"] = int(jackson_npol(kpmkw["scale"],kwargs["delta"]))
        efermi = get_fermi4filling_kpm(h,fill,nk=nk,
                T=0. if T is None else T,**kpmkw)
    elif mode=="ED": # dense Hamiltonian, use ED
        es = eigenvalues(h,nk=nk,notime=True)
        # at the temperature of the loop, a step for any other h
        from .temperaturetk.occupations import fermi_level
        T = getattr(h,"temperature",0.)
        efermi = fermi_level(es,fill,T=0. if T is None else T)
    else:
        raise ValueError("unknown mode; set_average_filling accepts 'KPM' and "
                "'ED'")
    h.shift_fermi(-efermi) # shift the fermi energy
    if mode=="ED" and not h.non_hermitian: # the filling it holds
        h.filling,h.filling_nk = fill,nk



def set_individual_filling(h,filling=0.5,**kwargs):
    """Set the fillings of all the sites.

    `filling` keeps the convention of check_filling -- the fraction of all
    the states that are occupied, in [0,1] -- while get_vev returns an
    occupancy per site, which runs to 2 for a spinful Hamiltonian. The two
    used to be compared directly, so the solver aimed at half the
    occupancy it should have on every spinful system. `filling` is either
    a scalar, the same on every site, or an array with one value per
    site."""
    check_filling(filling) # complain about a meaningless filling
    h.filling = h.filling_nk = None # no one filling of the whole system
    # states per site, counting only the electron sector: the occupation
    # get_vev returns for a Nambu Hamiltonian is that of its electron
    # sector (operators.vev_operator)
    nper = 2 if h.has_spin else 1
    target = filling*nper # occupancy per site the solver aims at
    def fmin(ons):
        """Function to solve"""
        hi = h.copy()
        hi.add_onsite(ons) # add these onsites
        out = hi.get_vev(delta=1e-2,**kwargs) # output fillings
        return out - target
    x0 = np.zeros(len(h.geometry.r) ) # initial guess
    from scipy.optimize import fsolve
    x = fsolve(fmin,x0,xtol=1e-5,factor=1.)
    h.add_onsite(x)
    return h









