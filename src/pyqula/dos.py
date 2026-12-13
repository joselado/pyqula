from __future__ import print_function
from . import keywords
from . import filewrite
import numpy as np
import scipy.linalg as lg
from .algebra import smalleig # arpack diagonalization
import time
from . import timing
from . import kpm
from . import checkclass
from . import green
from . import algebra
from . import parallel
from numba import jit
from .klist import kmesh

from .dostk.eigtodos import calculate_dos



def dos_surface(h,output_file="DOS.OUT",
                 energies=np.linspace(-1.,1.,20),delta=0.001,write=None):
  """Calculates the DOS of a surface and of the bulk. Returns the
  energies, the surface DOS and the bulk DOS, and writes them to
  output_file unless write=False"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=1: # only for 1d
    raise ValueError("the surface DOS is only implemented for 1d Hamiltonians")
  if h.is_multicell: h = h.get_no_multicell() # the decimation needs h.inter
  dss,dsb = [],[] # surface and bulk DOS
  for e in energies: # loop over energies
    print("Done",e)
    gb,gs = green.green_renormalization(h.intra,h.inter,energy=e,delta=delta)
    dsb.append(-np.trace(gb).imag)
    dss.append(-np.trace(gs).imag)
  if write:
    fo = open(output_file,"w")
    fo.write("# energy, DOS surface, DOS bulk\n")
    for (e,gs,gb) in zip(energies,dss,dsb):
      fo.write(str(e)+"     "+str(gs)+"    "+str(gb)+"\n")
    fo.close()
  return np.array(energies),np.array(dss),np.array(dsb)




def dos0d(h,energies=np.linspace(-4,4,500),delta=0.01,write=None):
  """Calculate density of states of a 0d system"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  hkgen = h.get_hk_gen() # get generator
  return calculate_dos_hkgen(hkgen,[0],write=write,
            delta=delta,energies=energies) # conventiona algorithm



def dos0d_kpm(h,use_kpm=True,scale=10,npol=100,ntries=100,fun=None,write=None):
  """ Calculate density of states of a 1d system"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=0: # only for 0d
    raise ValueError("dos0d_kpm is only for 0d Hamiltonians")
  if not use_kpm: # only using KPM
    raise ValueError("dos0d_kpm only implements the KPM, so use_kpm cannot be "
            "switched off")
  if not h.is_sparse: # KPM is always sparse, on a copy: the Hamiltonian
      h = h.copy() ; h.turn_sparse() # of the caller is left as it was
  mus = np.array([0.0j for i in range(2*npol)]) # initialize polynomials
  mus = kpm.random_trace(h.intra/scale,ntries=ntries,n=npol,fun=fun)
  kpm.check_scale(mus,scale)
  xs = np.linspace(-0.9,0.9,4*npol) # x points
  ys = kpm.generate_profile(mus,xs) # generate the profile
  if write: write_dos(xs*scale,ys/scale) # a density per unit energy, not per unit x
  return xs*scale,ys/scale


def dos0d_sites(h,sites=[0],scale=10.,npol=500,ewindow=None,refine_e=1.0,write=None):
  """ Calculate density of states of a 1d system for a certain orbitals"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=0: # only for 1d
    raise ValueError("dos0d_sites is only for 0d Hamiltonians")
  if not h.is_sparse: # KPM is always sparse, on a copy: the Hamiltonian
      h = h.copy() ; h.turn_sparse() # of the caller is left as it was
  mus = np.array([0.0j for i in range(2*npol)]) # initialize polynomials
  hk = h.intra # hamiltonian
  for isite in sites:
    mus += kpm.moments_local_dos(hk/scale,i=isite,n=npol)
  kpm.check_scale(mus,scale,bound=len(sites)) # a sum of unit-vector moments
  if ewindow is None:  xs = np.linspace(-0.9,0.9,int(npol*refine_e)) # x points
  else:  xs = np.linspace(-ewindow/scale,ewindow/scale,npol) # x points
  ys = kpm.generate_profile(mus,xs) # generate the profile
  if write: write_dos(xs*scale,ys/scale) # a density per unit energy, not per unit x
  return xs*scale,ys/scale











def write_dos(es,ds,output_file="DOS.OUT"):
  """ Write DOS in a file"""
  f = open(output_file,"w")
  for (e,d) in zip(es,ds):
    f.write(str(e)+"     ")
    f.write(str(d.real)+"\n")
  f.close()





@keywords.renamed_keywords(info='verbose')
def dos1d_sites(h,sites=[0],scale=10.,nk=100,npol=100,verbose=False,ewindow=None,write=None):
  """ Calculate density of states of a 1d system for a certain orbitals"""
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=1: # only for 1d
    raise ValueError("dos1d_sites is only for 1d Hamiltonians")
  ks = np.linspace(0.,1.,nk,endpoint=False) # number of kpoints
  if not h.is_sparse: # KPM is always sparse, on a copy: the Hamiltonian
      h = h.copy() ; h.turn_sparse() # of the caller is left as it was
  hkgen = h.get_hk_gen() # get generator
  mus = np.array([0.0j for i in range(2*npol)]) # initialize polynomials
  for k in ks: # loop over kpoints
    hk = hkgen(k) # hamiltonian
    for isite in sites:
      mus += kpm.moments_local_dos(hk/scale,i=isite,n=npol)
    if info: print("Done",k)
  mus /= nk # normalize by the number of kpoints
  kpm.check_scale(mus,scale,bound=len(sites)) # a sum of unit-vector moments
  if ewindow is None:  xs = np.linspace(-0.9,0.9,npol) # x points
  else:  xs = np.linspace(-ewindow/scale,ewindow/scale,npol) # x points
  ys = kpm.generate_profile(mus,xs) # generate the profile
  if write: write_dos(xs*scale,ys/scale) # a density per unit energy, not per unit x
  return xs*scale,ys/scale


def calculate_dos_hkgen(hkgen,ks,ndos=100,delta=None,
         is_sparse=False,numw=10,window=None,energies=None,write=None):
  """Calculate density of states using the ks given on input"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if not is_sparse: # if not is sparse
      m = hkgen([0,0,0]) # get the matrix
      if algebra.issparse(m): 
          print("Hamiltonian is sparse, selecting sparse mode in DOS")
          is_sparse = True
  es = np.zeros((len(ks),hkgen(ks[0]).shape[0])) # empty list
  tr = timing.Testimator("DOS",maxiter=len(ks))
  if delta is None: delta = 5./len(ks) # automatic delta
  from . import parallel
  if is_sparse: # sparse Hamiltonian, per-k ARPACK call (not numba-batchable)
    def fun(k): # function to execute
      if parallel.cores==1: tr.iterate() # print the info
      hk = hkgen(k) # Hamiltonian
      return algebra.smalleig(hk,numw=numw) # eigenvalues
    out = parallel.pcall(fun,ks) # launch all the processes
    es = [] # empty list
    for o in out:
        es = np.concatenate([es,o]) # concatenate
    es = np.array(es) # convert to array
  else: # dense Hamiltonian: batch all k-points into one numba eigh call
    from .htk.eigenvectors import peigvalsh_bloch
    es = peigvalsh_bloch(hkgen,ks) # batched eigh, shape (len(ks),n)
    es = es.reshape(es.shape[0]*es.shape[1]) # 1d array
  nk = len(ks) # number of kpoints
  if energies is not None: # energies given on input
    xs = energies
  else:
    if window is None:
      xs = np.linspace(np.min(es)-.5,np.max(es)+.5,ndos) # create x
    else:
      xs = np.linspace(-window,window,ndos) # create x
  ys = calculate_dos(es,xs,delta)
  ys /= nk # normalize by the number of k-points
  ys *= 1./np.pi # normalization of the Lorentzian
  if write: write_dos(xs,ys) # write in file
  print("\nDOS finished")
  return (xs,ys) # return result



def dos_kmesh(h,nk=100,delta=None,random=False,ks=None,
        write=None,integration="grid",tolerance=1e-6,
        energies=np.linspace(-1,1,200),**kwargs):
    """Compute the DOS in a k-mesh by using the bandstructure function.

    integration: how the k-integral is done, one of
    get_integration_names(). "grid" sums Lorentzians of width delta over
    the mesh (delta defaults to 5/nk). "triangle" interpolates the bands
    linearly inside each segment, triangle or tetrahedron of the uniform
    nk mesh and integrates the resolvent over each one exactly, so the
    mesh only has to resolve the bands, not delta, and delta=0 (the
    default for this integration) is the exact limit. "qtci" is the
    triangle integration in 2D (tetrahedron in 3D) on a 2^R mesh whose
    band energies come from a quantics tensor cross interpolation, with the given tolerance. Both
    take an operator= with a matrix, whose expectation value weights each
    state; ks and random are for "grid" only."""
    write = filewrite.resolve(write,True) # the call, else the global switch
    integration = keywords.canonical(integration,_integrations) # any case
    if integration not in _integrations:
        raise ValueError("unknown integration '"+str(integration)+"' for "
                "the DOS; it must be one of "+str(get_integration_names()))
    if integration!="grid":
        if ks is not None or random:
            raise ValueError("ks and random only apply to "
                    "integration='grid', got integration='"
                    +str(integration)+"'")
        if delta is None: delta = 0. # the exact limit
        es,ys = _integrations[integration](h,energies,nk=nk,delta=delta,
                tolerance=tolerance,**kwargs)
        if write: write_dos(es,ys) # write in file
        return (es,ys)
    if ks is None:  ks = kmesh(h.dimensionality,nk=nk)
    if delta is None: delta = 5./nk # not provided
    if random: ks = [np.random.random(3) for k in ks]
    # compute band structure
    out = h.get_bands(kpath=ks,write=False,**kwargs) 
    if len(out)==2: w = None # use no weight
    else: w = out[2] # use weight of the bands
    ys = calculate_dos(out[1],energies,delta,w=w)/len(ks)
    ys *= 1./np.pi # normalization of the Lorentzian
    if write: write_dos(energies,ys) # write in file
    return (energies,ys) # return result


def _dos_triangle(h,energies,nk=100,delta=0.,operator=None,tolerance=None):
    from .dostk.simplexdos import dos_triangle
    return dos_triangle(h,energies,nk=nk,delta=delta,operator=operator)


def _dos_qtci(h,energies,nk=128,delta=0.,operator=None,tolerance=1e-6):
    from .dostk.simplexdos import dos_qtci
    return dos_qtci(h,energies,nk=nk,delta=delta,operator=operator,
            tolerance=tolerance)


_integrations = {"grid":None, # the Lorentzian sum of dos_kmesh itself
        "triangle":_dos_triangle,
        "qtci":_dos_qtci,
        }


def get_integration_names():
    """Accepted values of integration= in dos_kmesh and h.get_dos()"""
    return list(_integrations)









def dos3d(h,scale=10.,nk=20,delta=None,ndos=100,
        random=False,energies=None,write=None):
    """ Calculate density of states of a 2d system"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.dimensionality!=3: # only for 2d
      raise ValueError("dos3d is only for 3d Hamiltonians")
    ks = [np.random.random(3) for i in range(nk)] # number of kpoints
    hkgen = h.get_hk_gen() # get generator
    if delta is None: delta = 10./ndos # smoothing
    return calculate_dos_hkgen(hkgen,ks,ndos=ndos,delta=delta,energies=energies,
            write=write)











@keywords.renamed_keywords(info='verbose')
def dos2d_ewindow(h,energies=np.linspace(-1.,1.,30),delta=None,verbose=False,
                    use_green=True,nk=300,mode="adaptive",write=None):
  """Calculate the density of states in certain eenrgy window"""
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  ys = [] # density of states
  if delta is None: # pick a good delta value
    delta = 0.1*(max(energies) - min(energies))/len(energies)
  if use_green:
    from .green import bloch_selfenergy
    for energy in energies:
      (g,selfe) = bloch_selfenergy(h,nk=nk,energy=energy, delta=delta,
                   mode=mode)
      # bloch_selfenergy returns a plain array, so np.trace already gives
      # the scalar trace; the [0,0] that used to follow it indexed that
      # scalar and raised IndexError before any DOS was written
      ys.append(-np.trace(g).imag/np.pi) # DOS, same normalization as ED
      if info: print("Done",energy)
    if write: write_dos(energies,ys) # write in file
    return np.array(energies),np.array(ys)
  else: # do not use green function
    # a periodic mesh: with the endpoint, k=0 and k=1 (the same point)
    # were both counted, an O(1/nk) bias in the zone average
    kxs = np.linspace(0.,1.,nk,endpoint=False)
    kys = np.linspace(0.,1.,nk,endpoint=False)
    hkgen= h.get_hk_gen() # get hamiltonian generator
    weight = 1./(nk*nk)
    from .htk.eigenvectors import peigvalsh_bloch
    ks = np.array([[ix,iy,0.] for ix in kxs for iy in kys]) # all kpoints
    es_batch = peigvalsh_bloch(hkgen,ks) # batched eigh, shape (nk*nk,n)
    es = es_batch.reshape(es_batch.shape[0]*es_batch.shape[1]) # flatten
    ys = weight*calculate_dos(es,energies,delta) # add all contributions
    ys *= 1./np.pi # normalization of the Lorentzian
    if info: print("Done")
    if write: write_dos(energies,ys) # write in file
    return np.array(energies),np.array(ys)






@keywords.renamed_keywords(info='verbose')
def dos1d_ewindow(h,energies=np.linspace(-1.,1.,30),delta=None,verbose=False,
                    use_green=True,nk=300,mode="adaptive",write=None):
  """Calculate the density of states in certain energy window"""
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  ys = [] # density of states
  if delta is None: # pick a good delta value
    delta = 0.1*(max(energies) - min(energies))/len(energies)
  if use_green: # this branch used to be shadowed by an `if True:`, so
    # use_green was declared and dead here while the 2d sibling honoured it
    from .green import bloch_selfenergy
    for energy in energies:
      (g,selfe) = bloch_selfenergy(h,nk=nk,energy=energy, delta=delta,
                   mode=mode)
      ys.append(-np.trace(g).imag/np.pi) # DOS, same normalization as ED
      if info: print("Done",energy)
    if write: write_dos(energies,ys) # write in file
    return np.array(energies),np.array(ys)
  else: # do not use green function
    kxs = np.linspace(0.,1.,nk,endpoint=False) # periodic, k=1 is k=0
    hkgen= h.get_hk_gen() # get hamiltonian generator
    weight = 1./(nk)
    from .htk.eigenvectors import peigvalsh_bloch
    es_batch = peigvalsh_bloch(hkgen,[[ix,0.,0.] for ix in kxs]) # batched eigh, (nk,n)
    es = es_batch.reshape(es_batch.shape[0]*es_batch.shape[1]) # flatten
    ys = weight*calculate_dos(es,energies,delta) # add all contributions
    ys *= 1./np.pi # normalization of the Lorentzian
    if info: print("Done")
    if write: write_dos(energies,ys) # write in file
    return np.array(energies),np.array(ys)











@keywords.renamed_keywords(info='verbose')
def dos_ewindow(h,energies=np.linspace(-1.,1.,30),delta=None,verbose=False,
                    use_green=True,nk=300,write=None):
  """ Calculate density of states in an energy window"""
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality==2: # two dimensional
    return dos2d_ewindow(h,energies=energies,delta=delta,verbose=info,
                    use_green=use_green,nk=nk,write=write)
  elif h.dimensionality==1: # one dimensional
    return dos1d_ewindow(h,energies=energies,delta=delta,verbose=info,
                    use_green=use_green,nk=nk,write=write)
  else:
    raise NotImplementedError("the energy-window DOS is only implemented for "
            "1d and 2d Hamiltonians")






def convolve(x,y,delta=None):
  """Add a broadening to a DOS"""
  if delta is None: return y # do nothing
  delta = np.abs(delta) # absolute value
  xnew = np.linspace(-1.,1.,len(y)) # array
  # xnew spans 2 where x spans max(x)-min(x), so delta is rescaled by the
  # ratio of the two spans
  d2 = 2.*delta/(np.max(x) - np.min(x)) # effective broadening
  fconv = d2/(xnew**2 + d2**2) # convolving function
  yout = np.convolve(y,fconv,mode="same") # same size
  # ensure the normaliation is the same
  ratio = np.sum(np.abs(y))/np.sum(np.abs(yout))
  yout *= ratio
  return yout # return new array





@keywords.renamed_keywords(info='verbose')
def default_kpm_nk(h,base=100):
    """The default k-mesh of a KPM route, points per direction: base for a
    cell of up to 4 sites, and for a larger cell the same density of
    k-points per site, ceil(base (4/N)^(1/d)) for N sites in d dimensions,
    since a supercell of N primitive cells folds N of their k-points onto
    each of its own. With base=100, the KPM DOS, an 1800-site cell in 2D
    gets 5 (25 k-points instead of 10000). A choice of the maintainer,
    5 December 2026, for the KPM DOS and the KPM LDOS"""
    n = len(h.geometry.r) # number of sites
    d = h.dimensionality
    if n<=4 or d==0: return base
    return int(np.ceil(base*(4./n)**(1./d)))


def dos_kpm(h,scale=10.0,ewindow=4.0,ne=10000,
        delta=0.01,nk=None,operator=None,
        random=True,energies=None,verbose=False,write=None,
        **kwargs):
  """Density of states from a stochastic Chebyshev expansion, averaged
  over an nk k-mesh (random k-points if random=True), optionally projected
  onto a projector operator.

  nk: k-points per direction. None is 100 for a cell of up to 4 sites, and
  the same density of k-points per site for a larger cell (default_kpm_nk)

  delta: energy resolution, the half width at half maximum of the peak a
  single level gives, as the Lorentzian of mode="ED" (see
  kpmtk.kernels.jackson_npol). It sets the number of polynomials, about
  1.85 scale/delta, and the width narrows as sqrt(1-(E/scale)^2) away
  from E=0. The Jackson kernel makes each peak nearly a Gaussian, about
  1.5 times taller than the Lorentzian of the same half width. The number
  of polynomials is not an input: it always follows from scale and delta.
  energies: the Chebyshev series is evaluated at exactly these energies,
  so the value at one energy does not depend on which other energies are
  asked. Without them the DOS is returned on ne points over ewindow.
  scale: the whole spectrum must lie inside [-scale,scale]; it is raised to
  twice the largest energy asked for when it is smaller"""
  info = verbose # print the progress
  write = filewrite.resolve(write,True) # the call, else the global switch
  if "npol" in kwargs: # it would reach kpm.pdos a second time
      raise TypeError("get_dos(mode=\"KPM\") sets the number of polynomials "
              "from scale and delta; pass delta for the energy resolution, "
              "not npol="+str(kwargs["npol"]))
  operator = h.get_operator(operator)
  if energies is not None: # energies provided
      energies = np.array(energies,dtype=float).reshape(-1)
      emax = np.max(np.abs(energies)) # largest energy asked for
      if scale<emax: scale = emax*2 # redefine
      ne = len(energies) # one value per energy asked for
  if not h.is_sparse: # KPM is always sparse, a choice of the maintainer:
      # the moments act on a sparse matrix (kpm.random_trace), so the Bloch
      # matrix is built sparse, rather than dense at every k-point and then
      # sparse again. For an 1800-site supercell the dense build was half of
      # a 44 minute default call
      h = h.copy() ; h.turn_sparse()
  hkgen = h.get_hk_gen() # get generator
  if nk is None: nk = default_kpm_nk(h)
  ks = kmesh(h.dimensionality,nk=nk) # klist
  if random: ks = [np.random.random(3) for k in ks]
  from .kpmtk.kernels import jackson_npol
  npol = int(jackson_npol(scale,delta)) # number of polynomials
  # dos_kpm's stochastic trace estimator (kpm.pdos) draws random vectors
  # confined to (and renormalized within) the operator's subspace, so it
  # converges to Tr[P f(H)]/Tr[P], the *per-state* projected DOS averaged
  # over that subspace -- not over the full N-dimensional Hilbert space.
  # Recovering the extensive/total projected DOS Tr[P f(H)] therefore
  # requires rescaling by Tr[P] (the projector's rank), not by the full
  # matrix dimension N=h.intra.shape[0] (which is only correct when no
  # operator/projector is supplied, i.e. P=identity, Tr[P]=N). The
  # projector's matrix (and hence its rank) does not depend on k (see
  # Operator.get_matrix), so it is resolved once, here.
  if operator is None: op = None # no operator
  else:
      op = operator.get_matrix(required=False) # matrix of the operator
      ## the case of projector operators should be implemented explicitly
      if op is None:
        raise NotImplementedError("the KPM DOS needs an operator with a "
                "matrix representation, and only a projector at that")
      # this currently only works for projector operators. In csr every
      # format reduces to a number: np.max on a dia_matrix returned a
      # sparse matrix, and a dia_matrix has no max at all
      from scipy.sparse import issparse,csr_matrix
      def maxabs(m):
          if issparse(m): return abs(csr_matrix(m)).max()
          return np.max(np.abs(m))
      if maxabs(op - op@op)>1e-4:
        raise NotImplementedError("the KPM DOS only accepts projector "
                "operators, and this one is not idempotent")
      if maxabs(op)==0.: # the projector on no state at all
        # Tr[P delta(E-H)] is exactly zero, as mode="ED" gives; the random
        # vectors confined to its subspace would be zero vectors, and the
        # NaN moments they give were reported as a scale failure
        kernel = kwargs.pop("kernel","jackson")
        (x,y) = kpm.moments_to_dos(np.zeros(npol),scale=scale,ne=ne,
                ewindow=ewindow,kernel=kernel,x=energies)
        y = 0.*y
        if write: np.savetxt("DOS.OUT",np.array([x,y]).T) # save in file
        return (x,y)
  # op can be a scipy.sparse matrix (e.g. get_electron/get_hole build it
  # via sparse.bmat) as well as a dense ndarray -- .diagonal().sum() works
  # for both, unlike np.trace which chokes on sparse input
  norm_dim = h.intra.shape[0] if op is None else np.real(op.diagonal().sum())
  kernel = kwargs.pop("kernel","jackson") # damping, used by the profile
  # the density is linear in the Chebyshev moments, so the moments are
  # averaged over k and a single profile is built from them
  def f(k):
    if info: print("Doing",k)
    hk = hkgen(k) # get Hamiltonian
    return kpm.pdos_moments(hk,scale=scale,npol=npol,P=op,**kwargs)
  from . import parallel
  numk = len(ks)
  if parallel.cores==1:
    if info: tr = timing.Testimator("DOS",maxiter=numk) # generate object
    mus = 0.
    for ik in range(len(ks)): # loop over kpoints
      if info: tr.iterate()
      mus = mus + f(ks[ik]) # add contribution
    mus = mus/numk # normalize (numk = len(ks), not nk -- for 2D/3D
    # lattices numk = nk**(dimensionality), so normalizing by nk alone
    # under-divides by a factor of nk per extra dimension)
  else: # parallel calculation
    mus = np.mean(parallel.pcall(f,ks),axis=0) # average moments
  (x,ytot) = kpm.moments_to_dos(mus,scale=scale,ne=ne,ewindow=ewindow,
          kernel=kernel,x=energies)
  # with energies given, x is already those energies: moments_to_dos
  # evaluates the series there. It used to return ne=len(energies) points spread over
  # max|E| and interpolate from them, so one energy gave exactly zero and a
  # few energies gave a DOS several times too small
  ytot = ytot*norm_dim # by the (projected) dimension
  if write: np.savetxt("DOS.OUT",np.array([x,ytot]).T) # save in file
  return (x,ytot)



def get_dos(self,**kwargs):
    """General method to compute the density of states"""
    if self.non_hermitian: # non-Hermitian hamiltonian
        from .nonhermitiantk.nhmethods import get_dos as get_dos_NH
        return get_dos_NH(self,**kwargs)
    else: # Hermitian Hamiltonian
        return get_dos_general(self,**kwargs)



@keywords.renamed_keywords(use_kpm=keywords.use_kpm_alias)
def get_dos_general(h,energies=np.linspace(-4.0,4.0,400),
            use_kpm=False,mode="ED",write=None,**kwargs):
  """Calculate the density of states.

  mode: the formalism, one of get_dos_modes(). "ED" diagonalizes a
  k-mesh and takes integration="grid", "triangle" or "qtci" (see
  dos_kmesh).

  write: whether DOS.OUT is written, in every mode. It is this function's
  own argument, handed to each mode explicitly: left in **kwargs it
  reached routines that do not take it, so mode="Green" raised TypeError,
  mode="adaptive" raised it inside get_bands (which it gets twice there),
  and mode="KPM" dropped it and wrote DOS.OUT whatever was asked"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  # use_kpm=True is mode="KPM", on the energies asked for; it used to go
  # to dos_kpm with a window built from min(energies) twice and without
  # the energies, and so returned the DOS on a grid of its own
  if use_kpm: mode = "KPM"
  mode = keywords.canonical(mode,_dos_modes) # any case
  if mode not in _dos_modes:
    raise ValueError("unknown mode "+str(mode)+"; the DOS accepts "
            +str(get_dos_modes()))
  return _dos_modes[mode](h,energies,write,**kwargs)


def _mode_ed(h,energies,write,**kwargs): # exact diagonalization
  return dos_kmesh(h,energies=energies,write=write,**kwargs)


def _mode_green(h,energies,write,**kwargs): # Green function formalism
  # the whole sweep in one call: gmode="triangle" diagonalizes its mesh once
  ds = green.green_operator_batch(h,energies,**kwargs) # DOS with an operator
  # green_operator returns the raw -Im[Tr G], not yet a DOS value;
  # apply the same 1/pi normalization dos_kmesh (mode="ED") does
  ds = np.array(ds)/np.pi
  if write: np.savetxt("DOS.OUT",np.array([energies,ds]).T)
  return (energies,ds)


def _mode_kpm(h,energies,write,**kwargs):
  return dos_kpm(h,energies=energies,write=write,**kwargs)


def _mode_adaptive(h,energies,write,**kwargs):
  from .dostk.adaptivedos import adaptive_dos
  (es,ds) = adaptive_dos(h,energies=energies,**kwargs)
  if write: write_dos(es,ds) # as the other modes do
  return (es,ds)


_dos_modes = {"ED":_mode_ed,"Green":_mode_green,"RG":_mode_green,
        "KPM":_mode_kpm,"adaptive":_mode_adaptive}


def get_dos_modes():
  """Accepted values of mode= in h.get_dos()"""
  return list(_dos_modes)


dos = get_dos # redefine

def autodos(h,auto=True,write=None,**kwargs):
    """Automatic computation of DOS"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if auto: # automatic integration
        def f(): return dos(h,write=False,**kwargs)[1] # return dos
        x = dos(h,write=False,**kwargs)[0] # energies
        from .integration import random_integrate
        y = random_integrate(f)
        if write: np.savetxt("DOS.OUT",np.array([x,y]).T)
        return (x,y)
    return dos(h,write=write,**kwargs)




def bulkandsurface(h1,energies=np.linspace(-1.,1.,100),operator=None,
                    delta=0.01,hs=None,nk=30,write=None):
  """DOS of the bulk and of the surface, averaged over nk random k-points.
  Returns (energies, bulk DOS, surface DOS), in the same order as the
  columns of DOS_BULK_SURFACE.OUT. operator is None for the trace of the
  Green's function, a matrix A for -Im Tr(G A), or a callable
  operator(g,k=k) returning the value for the Green's function g"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  tr = timing.Testimator("KDOS") # generate object
  ik = 0
  h1 = h1.get_multicell() # multicell Hamiltonian
  kpath = [np.random.random(3) for i in range(nk)] # loop
  dosout = np.zeros((2,len(energies))) # output DOS
  for k in kpath:
    tr.remaining(ik,len(kpath)) # generate object
    ik += 1
    outs = green.surface_multienergy(h1,k=k,energies=energies,delta=delta,hs=hs)
    ie = 0
    for (energy,out) in zip(energies,outs): # loop over energies
      # surface_multienergy gives the surface Green's function first
      (gsurf,gbulk) = out
      for (ig,g) in enumerate([gbulk,gsurf]): # bulk first, then surface
        if operator is None: d = -np.trace(g).imag # only the trace
        elif callable(operator): d = operator(g,k=k) # call the operator
        else: d = -np.trace(g@operator).imag # a matrix, -Im Tr(G A)
        dosout[ig,ie] += d # store
      ie += 1 # increase energy
  # write in file
  dosout/=nk # normalize
  (dosbulk,dossurf) = dosout
  if write:
    np.savetxt("DOS_BULK_SURFACE.OUT",np.array([energies,dosbulk,dossurf]).T)
  return energies,dosbulk,dossurf




def surface2bulk(h,n=50,nk=3000,delta=1e-3,e=0.0,**kwargs):
    """Compute the DOS from the surface to the bulk"""
    if h.dimensionality==2:
      def f(k):
        (ons,hop) = green.get1dhamiltonian(h,[k,0.,0.])
        gf,sf = green.green_renormalization(ons,hop,energy=e,
                delta=delta,**kwargs)
        out = green.green_surface_cells(sf,hop,ons,delta=delta,e=e,n=n)
        return np.array([-algebra.trace(o).imag for o in out]) # DOS
      ks = np.linspace(0.,1.,nk,endpoint=False) # periodic, k=1 is k=0
      out = np.mean([f(k) for k in ks],axis=0)
    else:
      raise NotImplementedError("surface2bulk is only implemented for 2d "
              "Hamiltonians")
    return np.array([range(n),out]) # return array





def surface_dos(h,energies=None,klist=None,delta=0.01,
                         operator=None):
    """Compute the surface DOS, optionally projected onto an operator"""
    bout = [] # empty list, bulk
    sout = [] # empty list, surface
    if klist is None:
        klist = [[i,0.,0.] for i in np.linspace(-.5,.5,50,endpoint=False)]
    if energies is None: energies = np.linspace(-.5,.5,50)
    h = h.get_no_multicell()
    # `operator` used to be declared here and never consumed, so
    # surface_dos(h,operator="sz") gave back the plain charge DOS -- the
    # same defect kdos's surface routines had, and the projection matrix
    # is built with the very same helper they use
    if operator is not None and h.get_operator(operator).matrix is None:
        raise NotImplementedError("the surface DOS needs an operator with a "
                "matrix representation; the momentum-dependent operator "
                +str(operator)+" is not implemented")
    from .kdos import get_surface_operator
    op = get_surface_operator(h,operator) # projection matrix, once
    if h.dimensionality==2:
        from .htk.kchain import prepare_kchain
        prepared = prepare_kchain(h) # once for every k-point and energy
    def sdos(energy):
        if h.dimensionality==1:
            gs,sf = green.green_renormalization(h.intra,h.inter,
                energy=energy,delta=delta) # surface green function
            return -np.trace(sf@op).imag # return result
        elif h.dimensionality==2:
            out = 0.0
            for k in klist: # loop over kpoints
                gs,sf = green.green_kchain(h,k=k,energy=energy,delta=delta,
                         only_bulk=False,prepared=prepared) # surface green function
                out += -np.trace(sf@op).imag
            return out/len(klist)
        else:
          raise NotImplementedError("the surface DOS is only implemented for "
                  "1d and 2d Hamiltonians")
    return energies,np.array([sdos(e) for e in energies])          

