from __future__ import print_function
from . import filewrite
from . import keywords

# the formalisms of get_ldos and multi_ldos, selected by mode=
_LDOS_MODES = ("green","arpack","diagonalization","KPM")
_MULTI_LDOS_MODES = ("diagonalization","KPM")
import scipy.sparse.linalg as slg
import scipy.linalg as lg
from scipy.sparse import csc_matrix as csc
from scipy.sparse import csc_matrix 
from scipy.sparse import bmat
import os
from numba import jit
import numpy as np
from . import klist
from . import operators
from . import timing
from . import parallel
from . import algebra
from .increase_hilbert import full2profile as spatial_dos
from . import filesystem as fs
from .algebra import dagger

def ldos0d(h,e=0.0,delta=0.01,write=None):
  """Calculates the local density of states of a Hamiltonian and
     writes it in file"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality==0:  # only for 0d
    iden = np.identity(h.intra.shape[0],dtype=np.complex128) # create identity
    g = algebra.inv( (e+1j*delta)*iden -h.intra ) # calculate green function
  else:
    raise NotImplementedError("ldos0d is only for 0d Hamiltonians")
  d = [ -(g[i,i]).imag/np.pi for i in range(len(g))] # get imaginary part
  d = spatial_dos(h,d) # convert to spatial resolved DOS
  g = h.geometry  # store geometry
  if write: write_ldos(g.x,g.y,d,z=g.z) # write in file
  return d



def dos_site_kpm(h,energies=np.linspace(-1.,1.,1000),
        delta=0.01,scale = 10.0,i=0,nk=5,sector=None):
    """Local DOS at site i from a Chebyshev expansion seeded with the site
    vector, summed over the spin and Nambu components of the site and
    averaged over an nk k-mesh.

    delta: energy resolution, the half width at half maximum of the peak a
    single level gives, as the Lorentzian of the exact-diagonalization modes
    (see kpmtk.kernels.jackson_npol). It sets the number of polynomials,
    about 1.85 scale/delta, and the width narrows as sqrt(1-(E/scale)^2)
    away from E=0. The Jackson kernel makes each peak nearly a Gaussian,
    about 1.5 times taller than the Lorentzian of the same half width.
    scale: the whole spectrum must lie inside [-scale,scale]
    sector: None for the whole Nambu site, "electron" for its electron part"""
    h = h.copy()
    h.turn_sparse()
    from .kpmtk.kernels import jackson_npol
    npol = jackson_npol(scale,delta) # number of polynomials
    if h.has_spin and h.has_eh: # spin with electron-hole
        if sector is None: orbitals = [4*i,4*i+1,4*i+2,4*i+3]
        elif sector=="electron": orbitals = [4*i,4*i+1]
        else:
          raise ValueError("unknown sector for a Nambu Hamiltonian; the "
                  "accepted ones are None and 'electron'")
    elif h.has_spin and not h.has_eh: orbitals = [2*i,2*i+1] # spinful
    elif not h.has_spin and not h.has_eh: orbitals = [i] # spinless
    from . import kpm
    from .kpmtk.scaleguard import check_scale
    from .kpmtk.momenttoprofile import generate_profile
    # the profile is linear in the moments: average the moments over k and
    # sum them over the orbitals of the site, then build a single profile
    ks = klist.kmesh(h.dimensionality,nk=nk)
    hk = h.get_hk_gen() # get generator
    mus = 0.
    for k in ks:
        m = hk(k)/scale # spectrum inside [-1,1]
        for j in orbitals:
            mj = kpm.moments_local_dos(m,i=j,n=npol)
            check_scale(mj,scale) # each set of moments on its own
            mus = mus + mj
    mus = mus/len(ks)
    # the series at the energies asked for, zero outside [-scale,scale]
    energies = np.array(energies,dtype=float)
    es = np.atleast_1d(energies) # a single energy too
    ds = generate_profile(mus,es/scale).real/scale
    return energies,ds.reshape(energies.shape)





def dos_site_ed(h,i=0,energies=np.linspace(-1.,1.,500),**kwargs):
    """DOS in a particular site, by exact diagonalization"""
    if h.dimensionality!=0: # only for 0d
      raise ValueError("the exact-diagonalization site DOS is only "
              "implemented for 0d Hamiltonians")
    out = []
    for e in energies:
        d = ldos0d(h,e=e,write=False,**kwargs)
        out.append(d[i]) # store
    return (energies,np.array(out)) # return result


# the methods of dos_site, by the name its mode= selects
dos_site_modes = {"ED": dos_site_ed, "KPM": dos_site_kpm}


def dos_site(h,i=0,mode="ED",energies=np.linspace(-1.,1.,500),**kwargs):
    """DOS in a particular site for different energies"""
    mode = keywords.canonical(mode,dos_site_modes)
    if mode not in dos_site_modes:
        raise ValueError("unknown mode %r of dos_site; the accepted modes "
                "are %s"%(mode,", ".join(repr(m) for m in dos_site_modes)))
    return dos_site_modes[mode](h,energies=energies,i=i,**kwargs)






def ldos0d_wf(h,e=0.0,delta=0.01,num_wf = 10,robust=False,write=None):
  """Calculates the local density of states of a hamiltonian and
     writes it in file, using arpack"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality==0:  # only for 0d
    intra = csc_matrix(h.intra) # matrix
  else:
    raise NotImplementedError("ldos0d_wf is only for 0d Hamiltonians")
  if robust: # go to the imaginary axis for stability
    from .algebratk import krylov
    eig,eigvec = krylov.eigs(intra,int(num_wf),sigma=e+1j*delta)
    eig = eig.real # real part only
  else: # Hermitic Hamiltonian, orthonormal in degenerate levels
    eig,eigvec = algebra.partial_eigh(intra,int(num_wf),sigma=e)
  d = np.array([0.0 for i in range(intra.shape[0])]) # initialize
  for (v,ie) in zip(eigvec.transpose(),eig): # loop over wavefunctions
    v2 = (np.conjugate(v)*v).real # square of wavefunction
    fac = delta/((e-ie)**2 + delta**2) # factor to create a delta
    d += fac*v2 # add contribution
#  d /= num_wf # normalize
  d /= np.pi # normalize
  d = spatial_dos(h,d) # resum if necessary
  g = h.geometry  # store geometry
  if write: write_ldos(g.x,g.y,d,z=g.z) # write in file
  return g.x,g.y,d




def ldos_arpack(intra,num_wf=10,robust=False,e=0.0,delta=0.01):
  """Use arpack to calculate hte local density of states at a certain energy"""
  if robust: # go to the imaginary axis for stability
    from .algebratk import krylov
    eig,eigvec = krylov.eigs(intra,int(num_wf),sigma=e+1j*delta)
    eig = eig.real # real part only
  else: # Hermitic Hamiltonian, orthonormal in degenerate levels
    eig,eigvec = algebra.partial_eigh(intra,int(num_wf),sigma=e)
  d = np.array([0.0 for i in range(intra.shape[0])]) # initialize
  for (v,ie) in zip(eigvec.transpose(),eig): # loop over wavefunctions
    v2 = (np.conjugate(v)*v).real # square of wavefunction
    fac = delta/((e-ie)**2 + delta**2) # factor to create a delta
    d += fac*v2 # add contribution
#  d /= num_wf # normalize
  d /= np.pi # normalize
  return d




from .ldostk.ldoswaves import ldos_diagonalization
from .ldostk.ldoswaves import ldos_waves




def ldosmap(h,energies=np.linspace(-1.0,1.0,40),delta=None,
        nk=40,operator=None,integration="grid",tolerance=1e-6,**kwargs):
  """Write a map of the ldos using full diagonalization

  integration: one of get_integration_names(). "grid" averages the
  Lorentzian-broadened eigenstates over nk random k-points, with delta
  the energy spacing by default. "triangle" and "qtci" use instead the
  uniform nk^d mesh and the simplex integration of get_ldos, with
  delta=0 (the exact limit) by default."""
  if integration!="grid":
    if kwargs:
      raise TypeError("ldosmap with integration='"+str(integration)+"' got "
              "the unexpected arguments "+", ".join(sorted(kwargs)))
    ds,mesh = simplex_ldos(h,energies,integration=integration,nk=nk,
            delta=0. if delta is None else delta,operator=operator,
            tolerance=tolerance)
    return energies,ds
  from .ldostk.ldoswaves import check_state_options
  non_hermitian = h.non_hermitian or kwargs.get("non_hermitian",False)
  kwargs["non_hermitian"] = non_hermitian
  check_state_options(kwargs,non_hermitian,"ldosmap")
  if h.dimensionality == 0: nk = 1
  if delta is None:
    delta = (np.max(energies)-np.min(energies))/len(energies) # delta
  hkgen = h.get_hk_gen() # get generator
  dstot = np.zeros((len(energies),h.intra.shape[0])) # initialize
  operator = h.get_operator(operator)
  def getd(k): # get LDOS
    hk = hkgen(k) # get Hamiltonian
    # LDOS for this kpoint
    ds = ldos_waves(hk,k=k,es=energies,delta=delta,operator=operator,**kwargs) 
    return ds
  ks = [np.random.random(3) for ik in range(nk)] # kpoints
  if kwargs.get("num_bands") is None and not non_hermitian:
      # batched, numba-parallel path -- no interprocess dispatch
      from .htk.eigenvectors import peigh_bloch
      from .ldostk.ldoswaves import ldos_waves_from_eigsystem
      delta_discard = kwargs.get("delta_discard")
      ds = []
      batch_size = 64
      for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
          kbatch = ks[i0:i0+batch_size]
          es_batch,vs_batch = peigh_bloch(hkgen,kbatch) # diagonalize the batch in parallel
          for ii,k in enumerate(kbatch):
              eigvec = vs_batch[ii].T # rows are eigenvectors
              ds.append(ldos_waves_from_eigsystem(es_batch[ii],eigvec,energies,
                      delta,operator=operator,k=k,delta_discard=delta_discard))
  else:
      ds = parallel.pcall(getd,ks) # get densities
  dstot = np.mean(ds,axis=0) # average over first axis
  print("LDOS finished")
  dstot = [spatial_dos(h,d) for d in dstot] # convert to spatial resolved DOS
  return energies,np.array(dstot)



def spatial_energy_profile(h,write=None,**kwargs):
  """Computes the DOS for each site of an slab, only for 2d"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality==0:
      pos = h.geometry.r[:,0]
  elif h.dimensionality==1: pos = h.geometry.r[:,1]
  elif h.dimensionality==2: pos = h.geometry.r[:,2]
  else:
    raise ValueError("the spatial energy profile is only implemented for "
            "Hamiltonians up to 2d")
  es,ds = ldosmap(h,**kwargs)
  if len(ds[0])!=len(pos): 
    raise ValueError("the LDOS map has "+str(len(ds[0]))+" entries and the "
            "list of positions has "+str(len(pos)))
  if write:
    f = open("DOSMAP.OUT","w")
    f.write("# energy, index, DOS, position\n")
    for ie in range(len(es)):
      for ip in range(len(pos)):
        f.write(str(es[ie])+"  ")
        f.write(str(ip)+"  ")
        f.write(str(ds[ie,ip])+"   ")
        f.write(str(pos[ip])+"\n")
    f.close()
  return es,np.transpose(ds) # retunr LDOS 



slabldos = spatial_energy_profile # redefine





def ldos1d(h,e=0.0,delta=0.001,nrep=3,write=None):
  """ Calculate DOS for a 1d system"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  from . import green
  if h.dimensionality!=1: # only for 1d
    raise ValueError("ldos1d is only for 1d Hamiltonians")
  if h.is_multicell: h = h.get_no_multicell() # the decimation needs h.inter
  gb,gs = green.green_renormalization(h.intra,h.inter,energy=e,delta=delta)
  d = [ -(gb[i,i]).imag/np.pi for i in range(len(gb))] # get imaginary part
  d = spatial_dos(h,d) # convert to spatial resolved DOS
  g = h.geometry  # store geometry
  x,y = g.x,g.y # get the coordinates
  go = h.geometry.copy() # copy geometry
  go = go.supercell(nrep) # create supercell
  if write: write_ldos(go.x,go.y,d.tolist()*nrep) # write in file
  return d


def ldos_projector(h,e=0.0,**kwargs):
    """Return an operator to project onto that region"""
    # nrep=1 is essential: the profile returned by get_ldos_tb is written
    # on an nrep-replicated supercell grid (nrep defaults to 5), and the
    # operator has to live in the Hilbert space of the unit cell instead
    (x,y,d) = ldos(h,e=e,mode="arpack",verbose=False,write=False,nrep=1,
            **kwargs)
    d = d/np.sum(d) # normalize
    return operators.Operator(operators._site_diagonal(h,d))

def ldos_density(h,**kwargs):
    """Return a normalized profile with the DOS"""
    # nrep=1 for the same reason as in ldos_projector: this is one value
    # per site of the unit cell, not of an nrep-replicated supercell
    (x,y,d) = ldos(h,mode="arpack",verbose=False,write=False,nrep=1,**kwargs)
    d = d/np.sum(d) # normalize
    return d


def ldos_potential(h,**kwargs):
    """Return a function that evaluates an LDOS profile"""
    raise NotImplementedError("ldos_potential is not implemented; use "
            "ldos_density for a normalized LDOS profile, or "
            "ldos_projector for an operator projecting onto it")


def get_ldos(h,**kwargs):
    """Master method for LDOS"""
    from .utilities import rename_kwarg
    # `energy` is how the Green's function, embedding and transport
    # routines spell it, so accept it here as well instead of dropping it
    kwargs = rename_kwarg(kwargs,"energy","e")
    if not h.non_hermitian: # Hermitian case
        return get_ldos_general(h,**kwargs)
    else:
        if kwargs.get("projection")=="atomic":
            from .check import require_hermitian
            require_hermitian(h,"the LDOS with projection='atomic'")
        from .nonhermitiantk.nhmethods import get_ldos as get_ldos_NH
        return get_ldos_NH(h,**kwargs)


def get_ldos_general(h,projection="TB",**kwargs):
    """ Calculate LDOS with different methods"""
    if projection=="TB": return get_ldos_tb(h,**kwargs)
    elif projection=="TBRS": return get_ldos_tb(h,interpolate=True,**kwargs)
    elif projection=="atomic": 
        from .ldostk import atomicmultildos
        return atomicmultildos.get_ldos(h,**kwargs)
    else:
      raise ValueError("unknown projection; get_ldos accepts 'TB', 'TBRS' and "
              "'atomic'")


def green2ldos(g,op=None):
    """Local density of states read off a Green's function, optionally
    resolved with an operator A as -Im(diag(G A + A G))/(2 pi).

    Only the trace of diag(G A) does not depend on the ordering: site by
    site, diag(G A) and diag(A G) are complex conjugates of one another,
    so each carries a spurious piece that the other cancels -- large
    enough to give, for instance, a nonzero sy-resolved map on a real
    Hamiltonian, which has no sy at all. The Hermitian combination keeps
    only the Lorentzian-weighted Re<psi|A|psi>_i, which is the local
    spectral weight, and still sums over sites to the operator-resolved
    DOS that green.green_operator returns. Without an operator this is
    the ordinary -Im(diag(G))/pi.

    This is the same which-matrix-goes-first question that spectrum.ev
    and vev.get_dm_vev had to settle (fbee7c9, 7087ee6)."""
    g = np.array(g)
    if op is None: return -np.diag(g).imag/np.pi
    return -np.diag(g@op + op@g).imag/(2.*np.pi)


def _ldos_triangle(h,energies,nk=None,delta=0.,operator=None,
        tolerance=None):
    from .dostk.simplexdos import ldos_triangle_counted
    out = ldos_triangle_counted(h,energies,nk=100 if nk is None else nk,
            delta=delta,operator=operator)
    return out[1],out[3]


def _ldos_qtci(h,energies,nk=None,delta=0.,operator=None,tolerance=1e-6):
    from .dostk.simplexdos import ldos_qtci_counted
    out = ldos_qtci_counted(h,energies,nk=128 if nk is None else nk,
            delta=delta,operator=operator,tolerance=tolerance)
    return out[1],out[3]


_integrations = {"grid":None, # the Lorentzian sum over a k-mesh of each mode
        "triangle":_ldos_triangle,
        "qtci":_ldos_qtci,
        }


def get_integration_names():
    """Accepted values of integration= in get_ldos, multi_ldos and
    ldosmap"""
    return list(_integrations)


def check_integration(integration):
    """Refuse an unknown integration=, and return its canonical spelling"""
    integration = keywords.canonical(integration,_integrations) # any case
    if integration not in _integrations:
        raise ValueError("unknown integration '"+str(integration)+"' for "
                "the LDOS; it must be one of "+str(get_integration_names()))
    return integration


def simplex_ldos(h,energies,integration="triangle",nk=None,delta=0.,
        operator=None,tolerance=1e-6):
    """The LDOS of every site at every energy from a simplex integration
    (not "grid"), as a (len(energies),nsites) array, and the band mesh
    that gives the DOS with no new diagonalization"""
    integration = check_integration(integration)
    if integration=="grid":
        raise ValueError("simplex_ldos takes a simplex integration, one of "
                +str([n for n in get_integration_names() if n!="grid"]))
    if operator is not None:
        operator = h.get_operator(operator)
        if operator.get_matrix(required=False) is None:
            raise NotImplementedError("integration='"+str(integration)+"' "
                    "weights the bands at the vertices of the mesh with the "
                    "matrix of the operator, so it cannot take a "
                    "k-dependent operator; use integration='grid'")
    return _integrations[integration](h,np.asarray(energies,dtype=float),
            nk=nk,delta=delta,operator=operator,tolerance=tolerance)


@keywords.renamed_keywords(silent=keywords.silent_alias)
def get_ldos_tb(h,e=0.0,delta=None,nrep=5,nk=None,ks=None,mode="arpack",
             random=False,verbose=False,interpolate=False,
             operator=None,return_rd = False,
             write=None,integration="grid",tolerance=1e-6,**kwargs):
    """ Calculate LDOS in a tight binding basis

    mode: "arpack" (or "diagonalization") broadens the eigenstates of H(k)
        with a Lorentzian of half width delta (0.001 by default), "green"
        reads the Green's function integrated over the Brillouin zone, in 3d
        with the tetrahedra of the nk^3 mesh (nk=100 by default), which
        only has to resolve the bands and not delta, and "KPM" expands
        the LDOS of every orbital in Chebyshev polynomials with the Jackson
        kernel, in a time linear in the number of sites (see
        kpmtk/ldosmap.py), which is the mode for a large sparse
        Hamiltonian. There delta is the half width at half maximum of the
        peak a level gives, or npol=, the number of polynomials, sets it
        (200 when neither is given), and kpm_radius=, scale= and kpm_prec=
        are those of the KPM mean field: the map is exact for
        kpm_radius=None, and a smaller radius in hops keeps a finite
        cluster around each site. Its k-mesh is nk=10 per direction for a
        cell of up to 4 sites, and the same density of k-points per site
        for a larger cell (dos.default_kpm_nk with base 10).

    operator: None, or an operator spec (a name, a matrix, an Operator).
        The LDOS is then resolved with that operator instead of being the
        plain charge one. Every mode and every integration weights a state
        psi with the local matrix element Re<psi|P_i A|psi>, the sum over
        the orbitals of site i of Re[conj(psi(a)) (A psi)(a)], which for
        a Hermitian A is -Im diag(G A + A G)/(2 pi) on the site (the two
        differ for an A that is not Hermitian). It is the local spin
        density for a spin operator, it sums over a degenerate multiplet
        to a trace that does not depend on the basis, and the map summed
        over the sites is the operator-resolved DOS. An operator that is
        not linear in the state is evaluated state by state and cannot be
        basis independent in a degenerate multiplet. A k-dependent
        operator is only available in mode="arpack" with
        integration="grid", since mode="green" has already integrated over
        the Brillouin zone.

    integration: how mode="arpack" (or "diagonalization") integrates over
        k, one of get_integration_names(). "grid" averages over the
        uniform nk mesh (nk=10 by default), and the mesh must resolve
        delta. "triangle" interpolates the bands and the weight of each
        band on each site linearly inside each segment, triangle or
        tetrahedron of the uniform nk^d mesh (nk=100 by default) and
        integrates the resolvent exactly, so the mesh only has to resolve
        the bands, and delta=0 (the default for this integration) is the
        exact limit; the site weights sum to the triangle DOS of
        h.get_dos(integration="triangle"). "qtci" is the same in 2D on a
        2^R mesh whose fields come from a quantics tensor cross
        interpolation with the given tolerance (nk=128 by default). Both
        take an operator with a matrix, and neither takes ks or random.
    """
    silent = not verbose # print the progress if verbose
    if interpolate: # the keywords of the interpolation are its own
        if return_rd:
            raise NotImplementedError("return_rd gives the positions of the "
                    "sites, and the atomic interpolation has none, only a "
                    "grid in the plane")
        from .interpolation import atomic_interpolation, interpolation_options
        grid = {key:kwargs.pop(key) for key in interpolation_options
                if key in kwargs}
    mode = keywords.canonical(mode,_LDOS_MODES) # any case
    write = filewrite.resolve(write,True) # the call, else the global switch
    integration = check_integration(integration)
    from .utilities import check_delta
    if integration=="grid":
        if delta is None and mode!="KPM": delta = 0.001 # Lorentzian
        if delta is not None: check_delta(delta)
        if ks is not None and mode=="green":
            raise ValueError("an explicit k-point list (ks) is incompatible "
              +"with mode='green', which integrates over the Brillouin zone")
    else: # the simplex integrations of the diagonalization mode
        if mode not in ("arpack","diagonalization"):
            raise ValueError("integration='"+str(integration)+"' applies "
                    "to mode='arpack' and mode='diagonalization', got "
                    "mode="+repr(mode))
        if kwargs:
            raise TypeError("get_ldos with integration='"+str(integration)
                    +"' got the unexpected arguments "
                    +", ".join(sorted(kwargs)))
        if ks is not None or random:
            raise ValueError("ks and random only apply to integration='grid'"
                    ", got integration='"+str(integration)+"'")
        if delta is None: delta = 0. # the exact limit
    if operator is not None: operator = h.get_operator(operator)
    if integration!="grid": # one value per site already, spin summed
      ds,mesh = simplex_ldos(h,[e],integration=integration,nk=nk,
              delta=delta,operator=operator,tolerance=tolerance)
      d = ds[0]
    elif mode=="green":
      from . import green
      if kwargs:
        raise TypeError("get_ldos with mode='green' got the unexpected "
                "arguments "+", ".join(sorted(kwargs))+"; it takes delta, "
                "nk and operator")
      h = h.get_dense()
      op = None # no operator
      if operator is not None:
          op = operator.get_matrix(required=False) # matrix of the operator
          if op is None: # momentum dependent operator
              raise NotImplementedError("mode='green' integrates over the "
                +"Brillouin zone before the operator is applied, so it "
                +"cannot take a k-dependent operator; use mode='arpack'")
          op = algebra.todense(op)
      if h.dimensionality==0: gb = h.get_gf(energy=e,delta=delta) # no k
      elif h.dimensionality==3: # the tetrahedra, on an nk^3 mesh
        gb,gs = green.bloch_selfenergy(h,energy=e,delta=delta,
                mode="triangle",nk=100 if nk is None else nk)
      elif nk is not None:
        print("LDOS using normal integration with nkpoints",nk)
        gb,gs = green.bloch_selfenergy(h,energy=e,delta=delta,mode="full",nk=nk)
      else:
        print("LDOS using renormalization adaptative Green function")
        gb,gs = green.bloch_selfenergy(h,energy=e,delta=delta,mode="adaptive")
      d = green2ldos(gb,op=op) # local density of states
    elif mode=="arpack" or mode=="diagonalization": # arpack diagonalization
      from . import klist
      from .ldostk.ldoswaves import check_state_options
      check_state_options(kwargs,h.non_hermitian,"get_ldos with mode="
              +repr(mode))
      if nk is None: nk = 10
      hkgen = h.get_hk_gen() # get generator
      ds = [] # empty list
      if ks is None:
        ks = klist.kmesh(h.dimensionality,nk=nk)
        if random: ks = [np.random.random(3) for k in ks] # random mesh
      # one energy with every state needs no eigenvectors, only G(e); any
      # other option goes to the diagonalization, which knows it or refuses it
      from .ldostk.ldoswaves import ldos_green
      inversion = not h.non_hermitian and \
              all(v is None for v in kwargs.values())
      if operator is not None: # see ldos_green
          inversion = inversion and (operator.linear and operator.columns
                  and not operator.energy_dependent)
      ts = timing.Testimator(title="LDOS",maxiter=len(ks),silent=silent)
      for k in ks: # loop over kpoints
        ts.iterate()
        hk = hkgen(k) # get Hamiltonian
        if inversion: d = ldos_green(hk,e=e,delta=delta,operator=operator,k=k)
        else: d = ldos_diagonalization(hk,e=e,delta=delta,operator=operator,
                                       k=k,**kwargs)
        ds.append(d)
      d = np.mean(ds,axis=0) # average
    elif mode=="KPM": # Chebyshev expansion, linear in the number of sites
      from . import klist
      from .kpmtk.ldosmap import ldos_map
      if ks is None:
        from .dos import default_kpm_nk # 10 up to 4 sites, then per site
        if nk is None: nk = default_kpm_nk(h,base=10)
        ks = klist.kmesh(h.dimensionality,nk=nk)
        if random: ks = [np.random.random(3) for k in ks] # random mesh
      kpm = {key:kwargs.pop(key) for key in ["npol","scale","kpm_radius",
          "kpm_prec"] if key in kwargs} # the options of the expansion
      if kwargs:
        raise TypeError("get_ldos with mode='KPM' got the unexpected "
                "arguments "+", ".join(sorted(kwargs))+"; it takes delta or "
                "npol, kpm_radius, scale and kpm_prec")
      d = ldos_map(h,[e],ks,delta=delta,operator=operator,**kpm)[0][0]
    else: # not recognized
      raise ValueError("unknown mode %r; the LDOS accepts " % (mode,)
              +", ".join(repr(m) for m in _LDOS_MODES))
    # write result
    if integration=="grid": d = spatial_dos(h,d) # spatially resolved DOS
    g = h.geometry  # store geometry
    x,y,z,r = g.x,g.y,g.z,g.r # get the coordinates
    if nrep>1:
        go = h.geometry.copy() # copy geometry
        go = go.get_supercell(nrep) # create supercell
        from .geometry import replicate_array
        do = replicate_array(g,d,nrep=nrep) # replicate
#        do = d.tolist()*(nrep**g.dimensionality) # replicate
        xo = go.x
        yo = go.y
        zo = go.z
        ro = go.r
    else: xo,yo,zo,ro,do = x,y,z,r,d
    if interpolate: xo,yo,do = atomic_interpolation(xo,yo,do,**grid)
    if write: write_ldos(xo,yo,do) # write in file
    xo = np.array(xo)
    yo = np.array(yo)
    zo = np.array(zo)
    ro = np.array(ro)
    do = np.array(do)
    if return_rd: # return positions and DOS
        return (ro,do) # return LDOS
    else: # return x,y and DOS
        return (xo,yo,do) # return LDOS


ldos = get_ldos # for backcompatibility

def multi_ldos(h,projection="TB",**kwargs):
    """Compute the LDOS at different energies, and save everything in a file"""
    from .utilities import rename_kwarg
    # multi_ldos_tb used to spell the operator `op`, which is how the
    # examples call it; the rest of the library spells it `operator`
    kwargs = rename_kwarg(kwargs,"op","operator")
    if projection=="TB": return multi_ldos_tb(h,**kwargs)
    elif projection=="atomic": 
        from .ldostk import atomicmultildos
        return atomicmultildos.multi_ldos(h,**kwargs)
    else:
      raise ValueError("unknown projection; multi_ldos accepts 'TB' and "
              "'atomic'")


def multi_ldos_tb(h,energies=np.linspace(-1.0,1.0,100),delta=None,
        nrep=3,nk=None,num_bands=None,
        random=False,operator=None,write=None,mode="diagonalization",
        integration="grid",tolerance=1e-6,verbose=True,**kwargs):
  """Calculate many LDOS, by diagonalizing the Hamiltonian or from a
  Chebyshev expansion

  mode: "diagonalization" broadens the eigenstates with a Lorentzian of
      half width delta (0.01 by default), and "KPM" expands the LDOS of
      every orbital in Chebyshev polynomials, all the energies from one
      recursion, in a time linear in the number of sites, with the
      options of get_ldos in that mode (delta or npol, kpm_radius, scale,
      kpm_prec).
  nk: k-points per direction. None is 100, and for mode="KPM" 100 for a
      cell of up to 4 sites and the same density of k-points per site for
      a larger cell (dos.default_kpm_nk).
  operator: None, or an operator spec (a name, a matrix, an Operator).
      In every mode and integration the map is the local matrix element
      Re<psi|P_i A|psi> of each eigenstate on site i, Re(A rho)_ii summed
      over the orbitals of the site, the convention of get_ldos in all its
      modes, so the map written for a given energy is what get_ldos
      returns at that energy, and its sum over the sites is the
      operator-resolved DOS. An operator that is not linear in the state
      is evaluated state by state and cannot be basis independent in a
      degenerate multiplet.
  num_bands: for mode="diagonalization", None computes every state. With a
      number and a sparse Hamiltonian, only about that many states nearest
      to the middle of the energies are computed at each k-point, for a very
      large system. The tails of the states farther than 10 delta from the
      energies can then be missing, up to 6% of the LDOS for a flat density
      of states and more where few states are near the energy (a gap, a
      Dirac point).
  integration: for mode="diagonalization", one of get_integration_names().
      "triangle" and "qtci" are the simplex integrations of get_ldos on the
      uniform nk^d mesh, with delta=0 (the exact limit) by default: one
      diagonalization of the mesh gives the map at every energy, and the
      DOS written beside the maps comes from the same band energies.
      num_bands does not apply to them.
  verbose: print the progress of the diagonalization and of the files
      written (True, the default); False prints nothing.
  """
  mode = keywords.canonical(mode,_MULTI_LDOS_MODES) # any case
  write = filewrite.resolve(write,True) # the call, else the global switch
  if nk is None: # 100, and for KPM the same density of k-points per site
      from .dos import default_kpm_nk
      nk = default_kpm_nk(h) if mode=="KPM" else 100
  from .check import require_hermitian
  require_hermitian(h,"the LDOS at many energies")
  integration = check_integration(integration)
  if operator is not None: operator = h.get_operator(operator) # resolve name
  if integration!="grid":
    if mode!="diagonalization":
      raise ValueError("integration='"+str(integration)+"' applies to "
              "mode='diagonalization', got mode="+repr(mode))
    if kwargs:
      raise TypeError("multi_ldos with integration='"+str(integration)+"' "
              "got the unexpected arguments "+", ".join(sorted(kwargs)))
    if random:
      raise ValueError("random only applies to integration='grid', got "
              "integration='"+str(integration)+"'")
    if delta is None: delta = 0. # the exact limit
    ds,mesh = simplex_ldos(h,energies,integration=integration,nk=nk,
            delta=delta,operator=operator,tolerance=tolerance)
    outs = list(ds) # one map per energy, one value per site
    from .dostk.simplexdos import dos_from_band_mesh
    es2 = np.linspace(min(energies),max(energies),len(energies)*10)
    ys = dos_from_band_mesh(mesh,es2,delta) # the DOS of the same mesh
  elif mode=="KPM":
    (outs,es2,ys) = _multi_ldos_kpm(h,energies,delta=delta,nk=nk,
            random=random,operator=operator,**kwargs)
  elif mode=="diagonalization":
    if kwargs:
      raise TypeError("multi_ldos with mode='diagonalization' got the "
              "unexpected arguments "+", ".join(sorted(kwargs)))
    if delta is None: delta = 0.01 # Lorentzian broadening
    (outs,es2,ys) = _multi_ldos_diagonalization(h,energies,delta=delta,
            nk=nk,num_bands=num_bands,random=random,operator=operator,
            verbose=verbose)
  else:
    raise ValueError("unknown mode %r; multi_ldos accepts " % (mode,)
            +", ".join(repr(m) for m in _MULTI_LDOS_MODES))
  out = (h.geometry.x,h.geometry.y,np.array(energies),np.array(outs))
  if not write: return out
  _write_multi_ldos(h,energies,outs,es2,ys,nrep,verbose=verbose)
  return out


def _multi_ldos_kpm(h,energies,delta=None,nk=100,random=False,
        operator=None,**kwargs):
  """The maps of multi_ldos_tb from the Chebyshev expansion
  (kpmtk/ldosmap.py), one per energy, and the DOS they add up to, on a
  grid ten times finer"""
  from .kpmtk.ldosmap import ldos_map, kpm_ldos_basis
  unknown = set(kwargs) - {"npol","scale","kpm_radius","kpm_prec"}
  if unknown:
    raise TypeError("multi_ldos with mode='KPM' got the unexpected "
            "arguments "+", ".join(sorted(unknown))+"; it takes delta or "
            "npol, kpm_radius, scale and kpm_prec")
  ks = klist.kmesh(h.dimensionality,nk=nk) # get grid
  if random: ks = [np.random.random(3) for k in ks] # random vectors
  (ds,mus,scale) = ldos_map(h,energies,ks,delta=delta,operator=operator,
          **kwargs)
  outs = [spatial_dos(h,d) for d in ds] # resum if necessary
  es2 = np.linspace(min(energies),max(energies),len(energies)*10)
  # the trace of the maps, the moments averaged over the orbitals
  ys = (mus*h.intra.shape[0])@kpm_ldos_basis(es2,scale,len(mus))
  return outs,es2,ys


def _multi_ldos_diagonalization(h,energies,delta=0.01,nk=100,num_bands=None,
        random=False,operator=None,verbose=True):
  """The maps of multi_ldos_tb from the eigenstates, one per energy, and
  the DOS they add up to, on a grid ten times finer"""
  if verbose: print("Calculating eigenvectors in LDOS")
  energies = np.array(energies)
  ks = klist.kmesh(h.dimensionality,nk=nk) # get grid
  if random:
      ks = [np.random.random(3) for k in ks] # random vectors
      if verbose: print("RANDOM vectors in LDOS")
  hk = h.get_hk_gen() # get generator
  evals = [] # eigenvalues of the whole mesh
  outs = np.zeros((len(energies),h.intra.shape[0])) # map at each energy
  def add_states(es,vs,k):
      """Add to the maps the states of a k-point, the columns of vs, each
      with its weight on every orbital: |v(a)|^2, or with an operator the
      local matrix element Re[conj(v(a)) (O v)(a)]"""
      if operator is None: ds = (np.conjugate(vs)*vs).real.T # plain charge
      else: ds = np.array([np.real(np.conjugate(v)
              *np.asarray(operator(v,k=k)).reshape(-1)) for v in vs.T])
      w = delta/((energies[:,None]-es[None,:])**2 + delta**2)
      outs[:] += w@ds
      evals.append(es)
  if h.is_sparse and num_bands is not None: # a few states per k-point
    e0 = (np.min(energies)+np.max(energies))/2. # middle of the window
    reach = (np.max(energies)-np.min(energies))/2. + 10*delta
    for k in ks: # loop
      if verbose: print("Diagonalizing in LDOS, SPARSE mode")
      es,vs = algebra.window_eigh(hk(k),num_bands,e0,reach)
      add_states(es,vs,k)
  else:
    if verbose: print("Diagonalizing in LDOS, DENSE mode")
    # the k-points are diagonalized in batches with the same numba-parallel
    # routine dos.py and ldosmap use, instead of one LAPACK call per k-point
    from .htk.eigenvectors import peigh_bloch
    n = h.intra.shape[0] # dimension of H(k)
    # the eigenvectors of one batch are at most about 1e7 complex numbers
    batch_size = max(1,min(64,int(1e7)//(n*n)))
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
      kb = ks[i0:i0+batch_size] # kpoints in this batch
      es,vs = peigh_bloch(hk,kb) # diagonalize
      for (ii,k) in enumerate(kb): add_states(es[ii],vs[ii],k)
  evals = np.concatenate(evals) # eigenvalues of the whole mesh
  nkp = len(ks) # number of kpoints in the mesh
  # 1/pi is the normalization of the Lorentzian and 1/nkp the average
  # over the Brillouin zone, the same two factors get_ldos applies
  outs = [spatial_dos(h,o) for o in outs/(np.pi*nkp)] # resum if necessary
  # the same DOS the maps integrate to
  from .dos import calculate_dos
  es2 = np.linspace(min(energies),max(energies),len(energies)*10)
  # same normalization as the maps above, and as dos.dos_kmesh
  ys = calculate_dos(evals,es2,delta,w=None)/(np.pi*nkp) # compute DOS
  return outs,es2,ys


def _write_multi_ldos(h,energies,outs,es2,ys,nrep,verbose=True):
  """Write the maps of multi_ldos_tb in MULTILDOS, one file per energy,
  their list, DOSMAP.OUT and the DOS"""
  fs.rmdir("MULTILDOS") # remove folder
  fs.mkdir("MULTILDOS") # create folder
  go = h.geometry.copy() # copy geometry
  go = go.supercell(nrep) # create supercell
  fo = open("MULTILDOS/MULTILDOS.TXT","w") # files with the names
  ie = 0
  for e in energies: # loop over energies
    if verbose: print("MULTILDOS for energy",e)
    oute = outs[ie] ; ie += 1 # get and increase
    name0 = "LDOS_"+str(e)+"_.OUT" # name of the output
    name = "MULTILDOS/" + name0
    from .geometry import replicate_array
    write_ldos(go.x,go.y,replicate_array(h.geometry,oute,nrep=nrep),
                  output_file=name) # write in file
    fo.write(name0+"\n") # name of the file
    fo.flush() # flush
  fo.close() # close file
  fmap = open("DOSMAP.OUT","w")
  for ii in range(len(h.geometry.x)):
      for ie in range(len(energies)):
          fmap.write(str(ii)+"  ")
          fmap.write(str(energies[ie])+"  ")
          fmap.write(str(outs[ie][ii])+"\n")
  fmap.close()
  from .dos import write_dos
  write_dos(es2,ys,output_file="MULTILDOS/DOS.OUT")





def write_ldos(x,y,dos,output_file="LDOS.OUT",z=None):
  """ Write LDOS in a file"""
  fd = open(output_file,"w")   # open file
  fd.write("# x,  y, local density of states\n")
  ii = 0
  for (ix,iy,idos) in zip(x,y,dos): # write everything
    fd.write(str(ix) +"   "+ str(iy) + "   "+ str(idos))
    if z is not None: fd.write("   "+str(z[ii]))
    fd.write("\n")
    ii += 1
  fd.close() # close file




def ldos_finite(h,e=0.0,n=10,nwf=4,delta=0.0001,write=None):
  """Calculate the density of states for a finite system"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=1: # if it is not one dimensional
    raise ValueError("ldos_finite is only for 1d Hamiltonians")
  intra = csc(h.intra) # convert to sparse
  inter = csc(h.inter) # convert to sparse
  interH = dagger(inter) # hermitian
  m = [[None for i in range(n)] for j in range(n)] # full matrix
  for i in range(n): # add intracell
    m[i][i] = intra
  for i in range(n-1): # add intercell
    m[i][i+1] = inter
    m[i+1][i] = interH
  m = bmat(m) # convert to matrix
  # the states nearest to the energy asked for: they used to be the ones
  # nearest to zero, weighted at e, so away from zero the LDOS was the
  # tail of states that are not at that energy
  (ene,wfs) = algebra.partial_eigh(m,nwf,sigma=e) # diagonalize
  wfs = wfs.transpose() # transpose wavefunctions
  dos = (wfs[0].real)*0.0 # calculate dos
  for (ie,f) in zip(ene,wfs): # loop over waves
    c = 1./(1.+((ie-e)/delta)**2) # calculate coefficient
    dos += (np.abs(f)**2)*c # add contribution, the weight is |psi|^2
  # the profile has the orbitals of n cells, so it is resummed without the
  # size check against the single cell h; the resummation only reads the
  # spin and Nambu structure of h, which the n cells share
  odos = spatial_dos(h,dos,check=False) # get the spatial distribution
  go = h.geometry.supercell(n) # get the supercell
  if write: write_ldos(go.x,go.y,odos) # write in a file
  return odos # return the dos per site





def ldos_defect(h,v,e=0.0,delta=0.001,n=1):
  """Calculates the LDOS of a cell with a defect, writting the n
  neighring cells"""
  raise NotImplementedError("ldos_defect is not implemented; use the "
          "Embedding class for a defect in an infinite system")
  from . import green
  # number of repetitions
  rep = 2*n +1
  # calculate pristine green function
  g,selfe = green.supercell_selfenergy(h,e=e,delta=delta,nk=100,nsuper=rep)
  # now calculate defective green function 
  ez = e + 1j*delta # complex energy
  emat = np.array(np.identity(len(g)))*ez  # E +i\delta
  from . import supercell
  pintra = supercell.intra_super2d(h,n=rep) # pristine
  vintra = supercell.intra_super2d(h,n=rep,central=v) # defective
  selfe = emat - pintra - algebra.inv(g) # dyson euqation, get selfenergy
  gv = algebra.inv(emat - vintra -selfe)   # Green function of a vacancy, with selfener
  return



from .ldostk.ldosr import ldosr_generator


