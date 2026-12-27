from __future__ import print_function,division
from . import filewrite
from . import keywords

# the formalisms of kdos_bands, selected by mode=
_KDOS_MODES = ("ED","green","KPM")
import numpy as np
from . import green
from . import dos
from . import klist
from . import kpm
from . import timing
from . import multicell
from . import kpm
from . import sculpt
from . import parallel
from . import algebra
from . import operators
from .algebra import dagger
from .topologytk.green import scaled_energy
from .kpmtk.bandwidth import default_scale, spectrum_bound

def write_kdos(k=0.,es=[],ds=[],new=True):
  """ Write KDOS in a file"""
  if new: f = open("KDOS.OUT","w") # open new file
  else: f = open("KDOS.OUT","a") # continue writting
  for (e,d) in zip(es,ds): # loop over e and dos
    f.write(str(k)+"     ")
    f.write(str(e)+"     ")
    f.write(str(d)+"\n")
  f.close()





@keywords.renamed_keywords(info='verbose')
def kdos1d_sites(h,sites=[0],scale=None,nk=100,npol=100,kshift=0.,
                  ewindow=None,verbose=False,write=None):
  """Calculate the k-resolved density of states of a 1d system for certain
  orbitals.
  scale is the half width of the window of the Chebyshev expansion, by
  default kpmtk.bandwidth.default_scale, and the peak of a level has the
  width of kpmtk.kernels.jackson_hwhm(scale,npol)"""
  if scale is None: scale = default_scale(h)
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=1: # only for 1d
    raise ValueError("kdos1d_sites is only implemented for 1d Hamiltonians")
  ks = np.linspace(0.,1.,nk) # number of kpoints
  if not h.is_sparse: # KPM is always sparse, on a copy: the Hamiltonian
      h = h.copy() ; h.turn_sparse() # of the caller is left as it was
  hkgen = h.get_hk_gen() # get generator
  if ewindow is None:  xs = np.linspace(-0.9,0.9,nk) # x points
  else:  xs = np.linspace(-ewindow/scale,ewindow/scale,nk) # x points
  if write: write_kdos() # initialize file
  out = [] # (k, energies, kdos) of every kpoint
  for k in ks: # loop over kpoints
    mus = np.array([0.0j for i in range(2*npol)]) # initialize polynomials
    hk = hkgen(k+kshift) # hamiltonian
    for isite in sites:
      mus += kpm.moments_local_dos(hk/scale,i=isite,n=npol)
    kpm.check_scale(mus,scale,bound=len(sites)) # a sum of unit-vector moments
    ys = kpm.generate_profile(mus,xs) # generate the profile
    if write: write_kdos(k,xs*scale,ys/scale,new=False) # per unit energy, appended
    out.append((k,xs*scale,ys/scale))
    if info: print("Done",k)
  return out

#
#def surface(h,energies=None,klist=None,delta=0.01):
#  """Return bulk and surface DOS"""
#  bout = [] # empty list, bulk
#  sout = [] # empty list, surface
#  for k in klist:
#    for energy in energies:
#      gs,sf = green.green_kchain(h,k=k,energy=energy,delta=delta,only_bulk=False) 
#      bout.append(gs.trace()[0,0].imag) # bulk
#      sout.append(sf.trace()[0,0].imag) # surface
#  bout = np.array(bout).reshape((len(energies),len(klist))) # convert to array
#  sout = np.array(sout).reshape((len(energies),len(klist))) # convert to array
#  return (bout.transpose(),sout.transpose())
#
#
#






def write_surface(h,energies=np.linspace(-.5,.5,300),
        klist=None,delta=None,operator=None,hs=None,**kwargs):
  if delta is None: delta = (np.max(energies)-np.min(energies))/len(energies)
  if h.dimensionality==1:
    write_surface_1d(h,energies=energies,delta=delta,
                         operator=operator)
  elif h.dimensionality==2:
    write_surface_2d(h,energies=energies,klist=klist,delta=delta,
                         operator=operator,hs=hs,**kwargs)
  elif h.dimensionality==3:
    write_surface_3d(h,energies=energies,klist=klist,delta=delta)
  else:
    raise ValueError("write_surface needs a Hamiltonian of dimensionality 1, "
            "2 or 3")



def get_surface_operator(h,operator):
  """Return the matrix a surface/bulk DOS is projected onto.

  This used to be inlined in write_surface_1d/2d as

      if operator is None: op = np.identity(...)
      elif callable(operator): op = callable(op)
      else: op = operator

  whose middle branch referenced an unbound `op` -- and an Operator, which
  is what h.get_operator("sz") returns, is callable, so every named
  operator raised UnboundLocalError before any physics happened."""
  if operator is None: return np.identity(h.intra.shape[0],dtype=np.complex128)
  op = h.get_operator(operator) # resolve names, matrices and Operators alike
  m = op.get_matrix(required=False) # the matrix it acts with
  if m is None:
      raise NotImplementedError("the surface spectral function applies the "
              "operator as a single matrix, the same at every kpoint, so it "
              "cannot take an operator that is defined only by its action on "
              "a wavefunction (a k-dependent one such as \"unfold\", for "
              "instance); use h.get_kdos_bands(mode=\"ED\") instead")
  from scipy.sparse import issparse
  if issparse(m): m = m.todense()
  return np.array(m)


def write_surface_1d(h,energies=None,delta=None,
        operator=None):
  if energies is None: energies = np.linspace(-.5,.5,200)
  if delta is None: delta = (max(energies)-min(energies))/len(energies)
  h = h.get_no_multicell()
  op = get_surface_operator(h,operator) # projection matrix, once
  fo  = open("SURFACE_DOS.OUT","w") # open file
  for energy in energies:
      gs,sf = green.green_renormalization(h.intra,h.inter,
              energy=energy,delta=delta) # surface green function 
      # gs and sf are plain ndarrays, so `*` here was an elementwise
      # product: the trace picked up only sum_i g[i,i]*op[i,i] and any
      # off-diagonal operator (sx, sy, a current) came out identically zero
      db = -algebra.trace(gs@op).imag # bulk
      ds = -algebra.trace(sf@op).imag # surface
      fo.write(str(energy)+"   "+str(ds)+"   "+str(db)+"\n")
      fo.flush()
  fo.close()





def write_surface_2d(h,energies=None,klist=None,delta=None,
                         operator=None,hs=None,nk=50):
  if delta is None: delta = scaled_energy(h,0.01)
  bout = [] # empty list, bulk
  sout = [] # empty list, surface
  if klist is None: 
      klist = [[i,0.,0.] for i in np.linspace(-.5,.5,nk)]
  if energies is None: energies = np.linspace(-.5,.5,50)
  op = get_surface_operator(h,operator) # projection matrix, once
  fo  = open("KDOS.OUT","w") # open file
  from .htk.kchain import prepare_kchain
  prepared = prepare_kchain(h) # once for every k-point and energy
  for k in klist:
    print("Doing k-point",k)
    for energy in energies:
      gs,sf = green.green_kchain(h,k=k,energy=energy,delta=delta,
                       only_bulk=False,hs=hs,prepared=prepared) # surface green function 
      # see write_surface_1d: `*` was an elementwise product here too
      db = -algebra.trace(gs@op).imag # bulk
      ds = -algebra.trace(sf@op).imag # surface
      fo.write(str(k[0])+"   "+str(energy)+"   "+str(ds)+"   "+str(db)+"\n")
      fo.flush()
  fo.close()


def write_surface_3d(h,energies=None,klist=None,delta=0.01):
  raise NotImplementedError("write_surface_3d is not implemented")
  if h.dimensionality != 3: # only for 3d
    raise ValueError("write_surface_3d is only for 3d Hamiltonians")
  ho = h.copy() # copy Hamiltonian
  ho = ho.turn_multicell() # multicell Hamiltonian
  bout = [] # empty list, bulk
  sout = [] # empty list, surface
  if klist is None:
    raise ValueError("write_surface_3d needs an explicit k-path, pass it as "
            "klist")
  if energies is None: energies = np.linspace(-.5,.5,50)
  fo  = open("KDOS.OUT","w") # open file
  for k in klist:
    for energy in energies:
      gs,sf = green.green_kchain(h,k=k,energy=energy,delta=delta,only_bulk=False) 
      db = -algebra.trace(gs).imag # bulk
      ds = -algebra.trace(sf).imag # surface
      fo.write(str(k)+"   "+str(energy)+"   "+str(ds)+"   "+str(db)+"\n")



@keywords.renamed_keywords(use_kpm=keywords.use_kpm_alias)
def kdos_bands(h,use_kpm=False,kpath=None,scale=None,frand=None,
                 P = None,
                 ewindow=None,delta=None,ntries=None,nk=100,
                 operator=None,energies=np.linspace(-3.0,3.0,200),
                 mode="ED",biorthogonal=False,write=None,**kwargs):
    """Calculate the KDOS bands using the KPM.

    Every mode returns the trace -Im Tr[O G(k,E)]/pi, the spectral weight
    summed over the orbitals (weighted by the operator O, if any), so that
    they can be compared: "ED" from the eigenstates, "green" from the
    Green's function, and "KPM" from a Chebyshev expansion, stochastic
    for a matrix O and exact for an O given by a factor, as the unfolding
    one is.

    An operator that depends on the energy, the Berry curvature ones, is
    evaluated at the energy of each eigenstate, so mode="green" gives the
    weights of "ED".

    frand is the KPM random-vector generator (the one kpm.pdos and
    kpm.tdos take): it is what makes the KDOS a projected one, by drawing
    the random vectors from a subspace instead of the whole Hilbert
    space. It used to be accepted here and never forwarded, so the output
    was the unprojected one and was byte-identical with and without it.
    With frand or P the KPM result is an average over the vectors drawn,
    not a trace.

    delta is the broadening, by default 0.01 times the largest hopping.

    scale and ntries, only for mode="KPM", are the half width of the
    window of the Chebyshev expansion, which has to hold the whole spectrum,
    and the number of random vectors, 10 by default. The default scale is 10
    times the largest hopping, or a bound of the spectrum when that is larger
    (kpmtk.bandwidth.default_scale).

    biorthogonal: which spectral function of a non-Hermitian Hamiltonian,
    where the two definitions in use differ. False (the default, mode="ED"
    only) weighs each eigenstate by its right eigenvector,
    <R_n|O|R_n>/<R_n|R_n>, with a Lorentzian of width delta at Re E_n.
    True is the Green's function one, -Im Tr[O G]/pi with
    G = (w + i delta - H)^-1, which is sum_n <L_n|O|R_n>/<L_n|R_n> over
    poles at the complex E_n, so that a state with Im E_n < 0 is broadened
    by its lifetime (Kozii and Fu, arXiv:1708.05841, Eq. 24); it is what
    mode="green" computes, and mode="ED" gives the same numbers from the
    left and right eigenvectors. A Hermitian Hamiltonian has one spectral
    function and ignores the keyword.

    write=False returns the three columns (position along the path,
    energy, kdos) without writing KDOS_BANDS.OUT, or the k-path files
    BANDLINES.OUT and KPOINTS_BANDS.OUT, to the working directory."""
    mode = keywords.canonical(mode,_KDOS_MODES) # any case
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.non_hermitian: # two spectral functions, and no Chebyshev one
        if mode=="KPM" or use_kpm:
            raise NotImplementedError("the KPM kdos expands in Chebyshev "
                    "polynomials of a Hermitian matrix and cannot take a "
                    "non-Hermitian Hamiltonian; use mode='ED' or "
                    "mode='green'")
        if mode=="green" and not biorthogonal:
            raise ValueError("the Green's function of a non-Hermitian "
                    "Hamiltonian gives the biorthogonal spectral function, "
                    "sum_n <L_n|O|R_n> over its complex poles; pass "
                    "biorthogonal=True to ask for it, or use mode='ED' for "
                    "the one weighted by the right eigenvectors")
    if use_kpm: mode ="KPM" # conventional method
    if frand is not None and mode!="KPM": # nothing to do with it here
        raise ValueError("frand is the KPM random-vector generator, and is "
                "only used by mode='KPM'; pass mode='KPM' "
                "to have it honoured (this call asked for mode='"+str(mode)
                +"', which diagonalizes instead of sampling)")
    if P is not None and mode!="KPM": # it would be the unprojected KDOS
        raise ValueError("P is the projector of the KPM random vectors, and "
                "is only used by mode='KPM'; pass operator=P for the "
                "spectral weight on it in the other modes (this call asked "
                "for mode='"+str(mode)+"')")
    if mode!="KPM": # the exact modes have neither random vectors nor moments
        unused = [name for (name,v) in [("scale",scale),("ntries",ntries)]
                if v is not None]
        if unused: raise ValueError(" and ".join(unused)+" set the "
                "Chebyshev expansion, and are only used by mode='KPM' (this "
                "call asked for mode='"+str(mode)+"')")
    if ewindow is not None and (energies is not None or mode!="KPM"):
        raise ValueError("ewindow sets the energy grid of mode='KPM' when "
                "energies=None; the spectral weight is given at the "
                "energies, so pass energies instead")
    given = delta is not None # the resolution of the caller
    if delta is None: delta = scaled_energy(h,0.01)
    if ewindow is None: ewindow = 4.
    # normalize the kpath up front: the ED branch below needs the actual
    # kpoints (it indexes get_bands's output by k-index), and get_kpath
    # also expands a list of high-symmetry-point labels into vectors
    kpath = h.geometry.get_kpath(kpath,nk=nk,write=write) # generate kpath
    # resolve names ("unfold", "sz", ...) into an Operator once, for every
    # mode: only the ED branch used to do it, by way of get_bands, so a
    # string reached green.GtimesO and operators.Operator unresolved and
    # died inside them. Resolving an Operator again is a no-op.
    operator = h.get_operator(operator)
    if mode=="green":
        keywords.refuse_unknown(kwargs,["mode","kpath","nk","energies",
              "delta","operator","biorthogonal","write"],
              "get_kdos_bands(mode=\"green\")")
        # O(k,e), as the Berry curvature operator, has a meaning only at the
        # energy of a state: close to it, at a distance of the order of its own
        # broadening, it is very large. The O of the trace is then the one with
        # the value O(k,E_n) on each state, and the trace is the sum over the
        # poles
        if getattr(operator,"energy_dependent",False): mode = "ED"
    if mode=="ED":
        # batched path: diagonalize the whole kpath at once via get_bands
        # (already numba-parallel, see bandstructure.get_bands_nd) instead
        # of dispatching one h.get_dos call per kpoint through an outer
        # process pool -- that wrapped many cheap single-kpoint
        # diagonalizations in pcall, exactly the overhead-dominates-work
        # failure mode the rest of this codebase's pcall->prange migration
        # was built to avoid.
        from .dostk.eigtodos import calculate_dos
        if biorthogonal and h.non_hermitian: # -Im Tr[O G]/pi, pole by pole
            return kdos_biorthogonal(h,kpath,operator,energies,delta,
                    write=write,**kwargs)
        bout = h.get_bands(kpath=kpath,operator=operator,write=False,**kwargs)
        kidx = np.real(bout[0]).astype(int) # k-index per row
        es_col = bout[1] # energy per row
        w_col = bout[2] if len(bout)>2 else None # operator weight per row, if any
        out = [] # (energies,dos) pair per kpoint, matching the old pfun contract
        for ik in range(len(kpath)):
            mask = kidx==ik
            w_k = w_col[mask] if w_col is not None else None
            ys = calculate_dos(es_col[mask],energies,delta,w=w_k)
            ys *= 1./np.pi # normalization of the Lorentzian, as in dos.dos_kmesh
            out.append((energies,ys))
    elif mode=="green":
      # a sparse h gives a lazy Operator in get_gk_gen, and the trace
      # below needs the matrix
      from .topologytk.green import dense_hamiltonian
      hg = dense_hamiltonian(h,"mode='green' of kdos_bands (use mode='ED' "
              "or mode='KPM' for a large cell)")
      f = hg.get_gk_gen(delta=delta) # Green generator
      def pfun(k): # do it for this k-point
          def gfun(e):
              m = f(k=k,e=e) # Green's function
              m = green.GtimesO(m,operator,k=k)
              return -algebra.trace(m).imag/np.pi # return DOS, same normalization as mode="ED"
          return energies,np.array([gfun(e) for e in energies])
      out = parallel.pcall(pfun,kpath) # compute all
    elif mode=="KPM": # KPM method
      from .kpmtk.kpmnumba import check_keywords
      check_keywords(kwargs,"get_kdos_bands(mode=\"KPM\")",["mode","kpath",
              "nk","energies","delta","operator","scale","ntries","frand",
              "P","kernel","write"])
      # an operator given as O(k) = U(k) U(k)^dagger, as the unfolding one
      # is, has its weight taken exactly from the columns of U, one
      # Chebyshev expansion each, with no random vectors (see
      # kpm.factored_dos)
      factor = getattr(operator,"factor",None)
      if factor is not None:
          if P is not None or frand is not None or ntries is not None:
              raise ValueError("the KPM kdos takes the weight of this "
                      "operator exactly, from its factor, with no random "
                      "vectors, so it cannot also take P, frand or ntries, "
                      "which choose the random vectors")
      elif operator is not None:
          # a matrix is the only form kpm.pdos takes; asking for one raises
          # rather than returning None, which used to leave operator=None
          # here and quietly produce an unweighted KDOS
          m = operator.get_matrix(required=False)
          if m is None:
              raise NotImplementedError("the KPM kdos samples the operator "
                      "as a matrix, so it cannot take an operator that is "
                      "defined only by its action on a wavefunction and "
                      "has no factor; use mode=\"ED\" instead")
          operator = m
      h = h.copy()
      h.turn_sparse()
      hkgen = h.get_hk_gen() # get generator
      if ntries is None: ntries = 10 # random vectors
      from .kpmtk.kernels import jackson_npol, warn_long_expansion
      if scale is None: scale = default_scale(h) # it holds the spectrum
      npol = jackson_npol(scale,delta) # peaks of half width delta, as in mode="ED"
      if not given: warn_long_expansion(npol,scale,delta)
      def pfun(k): # do it for this k-point
        hk = hkgen(k) # get Hamiltonian
        if factor is not None: # exact, from the factor
            return kpm.factored_dos(hk,factor(k),scale=scale,npol=npol,
                    ne=npol*4,ewindow=ewindow,x=energies,**kwargs)
        (x,y) = kpm.pdos(hk,scale=scale,npol=npol,ne=npol*4,P=P,
                     operator=operator,frand=frand,
                     ewindow=ewindow,ntries=ntries,x=energies,
                     **kwargs) # compute
        # pdos averages over unit random vectors, which is the trace over
        # the N orbitals divided by N, while mode="ED" and mode="green"
        # return the trace itself; this used to come out N times smaller
        # than them. With P or frand the vectors are drawn from a subspace
        # of the caller's choosing and the result stays an average over it
        if P is None and frand is None: y = y*hk.shape[0]
        return (x,y)
      out = parallel.pcall(pfun,kpath) # compute all
    return write_kdos_bands(kpath,out,write=write)


def write_kdos_bands(kpath,out,write=None):
    """Write the (energies,kdos) pair of every kpoint to KDOS_BANDS.OUT,
    and return its three columns: position along the path, energy, kdos.
    write=False only returns them"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if not write:
        cols = [(np.full(len(x),ik/len(kpath)),np.real(x),np.real(y))
                for (ik,(x,y)) in enumerate(out)]
        return np.array([np.concatenate(c) for c in zip(*cols)])
    ik = 0
    fo = open("KDOS_BANDS.OUT","w") # open file
    for k in kpath: # loop over kpoints
      (x,y) = out[ik] # get this one
      for (ix,iy) in zip(x,y): # loop
        fo.write(str(ik/len(kpath))+"   ")
        fo.write(str(ix)+"   ")
        fo.write(str(iy)+"\n")
      fo.flush()
      ik += 1
    fo.close()
    return np.genfromtxt("KDOS_BANDS.OUT").T


def kdos_biorthogonal(h,kpath,operator,energies,delta,write=None,**kwargs):
    """The biorthogonal spectral function of a non-Hermitian Hamiltonian,
    -Im Tr[O G]/pi with G = (w + i delta - H)^-1, from its eigenstates:
    sum_n w_n/(w + i delta - E_n) with w_n = <L_n|O|R_n>/<L_n|R_n> (one
    without an operator) and E_n complex, which is mode="green" pole by
    pole (see kdos_bands)"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if kwargs.get("eigmode","complex")!="complex":
        raise ValueError("the biorthogonal spectral function needs the "
                "complex eigenvalues, whose imaginary part broadens each "
                "state, so it takes no eigmode='"+str(kwargs["eigmode"])+"'")
    bout = h.get_bands(kpath=kpath,operator=operator,write=False,
            biorthogonal=True,**kwargs)
    kidx = np.real(bout[0]).astype(int) # k-index per row
    energies = np.array(energies,dtype=float)
    out = [] # (energies,kdos) per kpoint
    for ik in range(len(kpath)):
        mask = kidx==ik
        es = bout[1][mask] # complex eigenvalues
        ws = bout[2][mask] if len(bout)>2 else np.ones(len(es)) # weights
        g = ws[None,:]/(energies[:,None] + 1j*delta - es[None,:]) # poles
        out.append((energies,-np.sum(g,axis=1).imag/np.pi))
    return write_kdos_bands(kpath,out,write=write)









def write_surface_kpm(h,ne=400,klist=None,scale=None,npol=200,w=20,ntries=20):
  """Write the DOS at the edge and in the bulk against the momentum k along
  the edge, from the KPM, to KDOS.OUT, with the columns k, energy, edge and
  bulk. Both are the local DOS summed over the orbitals of a region, in states
  per unit energy, so each integrates to the number of orbitals of its
  region. For a 2D Hamiltonian the regions are the first cell and the middle
  one of a ribbon of w cells. A 1D one is already a ribbon, with its sites in
  the order of the geometry, and the regions are a tenth of its sites, at
  least one: the first ones, and the ones after four tenths of them. For a
  ribbon of ten cells this is one cell, as in 2D. The spectrum must lie inside
  [-scale,scale]. By default scale is 4 times the largest hopping, or the
  bound of the spectrum when that is larger (kpmtk.bandwidth.spectrum_bound)"""
  if scale is None: scale = max(scaled_energy(h,4.),spectrum_bound(h))
  if h.dimensionality==1 and h.is_multicell:
    h = h.get_no_multicell() # the hopping to the next cell is h.inter
  if klist is None: klist = np.linspace(-.5,.5,50)
  fo  = open("KDOS.OUT","w") # open file
  for k in klist:
    print("Doing kpoint",k)
    if h.dimensionality==2: 
      (intra,inter) = h.kchain(k) # k hamiltonian
      (es,ds,dsb) = kpm.edge_dos(intra,inter,scale=scale,w=w,npol=npol,
                            ne=ne,bulk=True)
    # if the Hamiltonian is 1d from the beginning
    elif h.dimensionality==1: 
      intra,inter = h.intra,h.inter # 1d hamiltonian
      dd = h.intra.shape[0] # dimension
      ns = len(h.geometry.r) # number of sites
      nr = max(ns//10,1)*(dd//ns) # orbitals of each region, whole sites
      inde = np.zeros(dd) # array with zeros
      indb = np.zeros(dd) # array with zeros
      inde[0:nr] = 1. # the first sites
      ib = (4*ns//10)*(dd//ns) # first orbital of the bulk region
      indb[ib:ib+nr] = 1.
      def gedge(): return (np.random.random(len(inde))-0.5)*inde
      def gbulk(): return (np.random.random(len(indb))-0.5)*(indb)
      # hamiltonian
      h0 = intra + inter*np.exp(1j*np.pi*2.*k) + dagger(inter*np.exp(1j*np.pi*2.*k))
      xs = np.linspace(-0.9,0.9,4*npol) # x points
      es = xs*scale
      # the random vectors have norm one, so each profile is the mean over
      # the orbitals of the region
      # calculate the bulk
      mus = kpm.random_trace(h0/scale,ntries=ntries,n=npol,fun=gbulk)
      kpm.check_scale(mus,scale)
      dsb = nr*kpm.generate_profile(mus,xs).real/scale # per unit energy
      # calculate the edge
      mus = kpm.random_trace(h0/scale,ntries=ntries,n=npol,fun=gedge)
      kpm.check_scale(mus,scale)
      ds = nr*kpm.generate_profile(mus,xs).real/scale # per unit energy
    else:
      raise ValueError("write_surface_kpm needs a 1d or 2d Hamiltonian")
    for (e,d1,d2) in zip(es,ds,dsb):
      fo.write(str(k)+"   "+str(e)+"   "+str(d1)+"    "+str(d2)+"\n")
  fo.close()




def interface(h1,h2,energies=np.linspace(-1.,1.,100),operator=None,
                    write=None,
                    delta=None,kpath=None,dh1=None,dh2=None,nk=50):
    """Spectral functions of h1 and h2 in contact, one row per k-point and
    energy: k, energy, bulk and surface of h1, bulk and surface of h2, and the
    two cells at the contact.

    operator weights the trace of the Green's functions: a name, which each
    side resolves for itself, a matrix, or an Operator that acts as one
    matrix at every k"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    from scipy.linalg import block_diag
    if delta is None:
        delta = 1*(max(energies) - min(energies))/len(energies)
    if kpath is None: 
      if h1.dimensionality==1:
        kpath = [[0.,0.,0.]]
      elif h1.dimensionality==3:
        g2d = h1.geometry.copy() # copy Hamiltonian
        g2d = sculpt.set_xy_plane(g2d)
        kpath = klist.default(g2d,nk=nk,write=write)
      elif h1.dimensionality==2:
        kpath = [[k,0.,0.] for k in np.linspace(0.,1.,nk)]
      else:
        raise ValueError("the interface k-path is only defined for "
                "Hamiltonians of dimensionality 2 or 3")
  #  tr = timing.Testimator("KDOS") # generate object
  #  tr.remaining(ik,len(kpath)) # generate object
    ik = 0
    h1 = h1.get_multicell() # multicell Hamiltonian
    h2 = h2.get_multicell() # multicell Hamiltonian
    op1 = get_surface_operator(h1,operator) # matrix on each side
    op2 = get_surface_operator(h2,operator)
    op12 = block_diag(op1,op2) # and on the interface cell
    ops = [op1,op1,op2,op2,op12] # bulk 1, surface 1, bulk 2, surface 2, both
    def computek(ik):
      k = kpath[ik] # get this one
  #    for energy in energies:
  #  (b1,s1,b2,s2,b12) = green.interface(h1,h2,k=k,energy=energy,delta=delta)
  #      out = green.interface(h1,h2,k=k,energy=energy,delta=delta)
      outs = green.interface_multienergy(h1,h2,k=k,energies=energies,
              delta=delta,dh1=dh1,dh2=dh2)
      outstr = ""
      for (energy,out) in zip(energies,outs):
        # write everything
        outstr += str(ik)+"   "+str(energy)+"   "
        for (g,op) in zip(out,ops): # loop
          d = -algebra.trace(g@op).imag
          outstr += str(d)+"   "
        outstr += "\n"
      return outstr
    out = parallel.pcall(computek,range(len(kpath))) # compute all
    if write:
        fo = open("KDOS_INTERFACE.OUT","w")
        fo.write("# k, E, Bulk1, Surf1, Bulk2, Surf2, interface\n")
        for o in out: fo.write(o)
        fo.close()
    # parsed from the same text the file gets: with write=False this used
    # to read back a KDOS_INTERFACE.OUT it had not written, a stale one or
    # none at all
    from io import StringIO
    return np.genfromtxt(StringIO("".join(out))) # return data







@keywords.renamed_keywords(info='verbose')
def surface_kdos(h1,energies=np.linspace(-1.,1.,100),operator=None,
                    delta=None,kpath=None,hs=None,nsuper=None,
                    verbose=False,
                    write=None,nk=None,**kwargs):
    """Spectral function at the surface and in the bulk of a semi-infinite
    h1, as the arrays (k, energy, surface, bulk).

    operator weights the trace of the Green's function: a name, a matrix or
    an Operator that acts as one matrix at every k, or a function f(g,k=k)
    that returns the number to store. nsuper repeats the cell first. delta is
    the broadening, by default 0.01 times the largest hopping"""
    if delta is None: delta = scaled_energy(h1,0.01)
    info = verbose # print the progress
    write = filewrite.resolve(write,True) # the call, else the global switch
    if nk is None: nk = len(energies)
    from .htk.supercell import uncut_supercell
    h1 = uncut_supercell(h1,nsuper)
    if kpath is None: 
        if h1.dimensionality==3:
          g2d = h1.geometry.copy() # copy Hamiltonian
          g2d = sculpt.set_xy_plane(g2d)
          kpath = klist.default(g2d,nk=nk,write=write)
        elif h1.dimensionality==2:
          kpath = [[k,0.,0.] for k in np.linspace(0.,1.,nk)]
        elif h1.dimensionality==1: kpath = [[0.,0.,0.0]] # one dummy point
        else:
          raise ValueError("the surface k-path is only defined for "
                  "Hamiltonians of dimensionality 1, 2 or 3")
    if write: fo = open("KDOS.OUT","w")
    if write: fo.write("# k, E, Surface, Bulk\n")
    if info: tr = timing.Testimator("KDOS") # generate object
    ik = 0
    h1 = h1.get_multicell() # multicell Hamiltonian
    # a function of the user acts on the Green's function with the momentum,
    # and anything else is resolved to a matrix
    fun = callable(operator) and not isinstance(operator,operators.Operator)
    if operator is not None and not fun:
        op = get_surface_operator(h1,operator)
    kout = [] # storage
    eout = [] # storage
    dsout = [] # storage
    dbout = [] # storage
    for k in kpath:
      if info: tr.remaining(ik,len(kpath)) # generate object
      # the momentum along the edge of a 2d crystal, or the position along
      # the k-path of the surface of a 3d one, as in get_kdos_bands
      kl = ik/len(kpath) if h1.dimensionality==3 else k[0]
      ik += 1
      outs = green.surface_multienergy(h1,k=k,energies=energies,
                           delta=delta,hs=hs,**kwargs)
      for (energy,out) in zip(energies,outs):
        # write everything
        kout.append(kl) # add to the output
        eout.append(energy) # add to the output
        if write:
          if h1.dimensionality==1: fo.write(str(energy)+"   ")
          else: fo.write(str(ik)+"   "+str(energy)+"   ")
        do = []
        for g in out: # loop
          if operator is None: d = -algebra.trace(g).imag # only the trace
          elif fun: d = operator(g,k=k)
          else: d = -algebra.trace(g@op).imag
          if write: fo.write(str(d)+"   ") # write in a file
          do.append(d) # store
        dsout.append(do[0]) # add to the output
        dbout.append(do[1]) # add to the output
        if write:
          fo.write("\n") # next line
          fo.flush() # flush
    if write: fo.close()
    return np.array(kout),np.array(eout),np.array(dsout),np.array(dbout)



surface = surface_kdos
