# library to deal with the spectral properties of the hamiltonian
from . import filewrite
from . import keywords

# the k-sampling of total_energy, selected by mode=
_TOTAL_ENERGY_MODES = ("mesh","random","integrate")
import numpy as np
import scipy.linalg as lg
import scipy.sparse.linalg as slg
from scipy.sparse import csr_matrix
import os
from .operators import operator2list
from . import operators
from .check import require_hermitian
from . import parallel
from . import kpm
from . import timing
from . import algebra
from .kpointstk.kmesh import nk_per_direction, filling_nk
from .temperaturetk.defaults import fermi_sea_temperature
from .temperaturetk.occupations import readout_nk, simplex_energy, \
        vev_nk, level_nk
from . import densitymatrix
from . import filesystem as fs

from .fermisurface import multi_fermi_surface
from .fermisurfacetk.singlefs import fermi_surface




from .bandstructure import braket_wAw


def _states_by_side(m,nindex):
  """The eigenpairs of the sparse m nearest to zero, enough of them to
  hold the bands nindex counted from zero on each side (1 is the first one
  above, -1 the first one below). The states nearest to zero do not split
  evenly between the two sides, at a level on zero or in a metal, so the
  request is doubled until each side asked for has its bands"""
  from scipy.sparse import csc_matrix
  m = csc_matrix(m) ; n = m.shape[0]
  nabove = max([i for i in nindex if i>0],default=0)
  nbelow = max([-i for i in nindex if i<0],default=0)
  kk = 2*max(nabove,nbelow,1)
  while True:
      if kk>=n-1: evals,waves = algebra.eigh(m) # every state
      else: evals,waves = algebra.partial_eigh(m,kk,sigma=0.0)
      if kk>=n-1 or (np.sum(evals>0.0)>=nabove
              and np.sum(evals<=0.0)>=nbelow): return evals,waves
      kk = 2*kk


def selected_bands2d(h,output_file="BANDS2D_",nindex=[-1,1],
               nk=50,nsuper=1,reciprocal=True,
               operator=None,k0=[0.,0.],write=None):
  """ Calculate a selected bands in a 2d Hamiltonian. Inside a degenerate
  level the first operator fixes the basis and the next ones split what
  is left, as in get_bands (operatortk.degenerate.resolve).

  nindex counts the bands from zero energy, 1 the first one above it and -1
  the first one below. In a metal a k-point can have no such band, and its
  energy and expectation values are nan there. Returns one array per band,
  with kx, ky, the energy and the operators, on the same k-points"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=2: # continue if two dimensional
      raise ValueError("selected_bands2d is only for 2d Hamiltonians")
  require_hermitian(h,"selected_bands2d")
  nbands = h.intra.shape[0]
  if any(not 0<abs(i)<=nbands for i in nindex):
      raise ValueError("nindex counts the bands from zero energy, from 1 to "
              +str(nbands)+" above it and from -1 to -"+str(nbands)
              +" below it, got "+str(list(nindex)))
  hk_gen = h.get_hk_gen() # gets the function to generate h(k)
  (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
  kxs = np.linspace(-nsuper,nsuper,n1)+k0[0]  # generate kx
  kys = np.linspace(-nsuper,nsuper,n2)+k0[1]  # generate ky
  if reciprocal: R = h.geometry.get_k2K() # get matrix
  else:  R = np.array(np.identity(3)) # get identity
  # setup a reasonable value for delta
  # setup the operator, resolving names as get_bands does: a bare string
  # used to reach op.braket and raise AttributeError
  operator = [h.get_operator(o) for o in operator2list(operator)]
  from .operatortk import degenerate
  from .topologytk.green import scaled_energy
  scale = scaled_energy(h,1.) # of the degenerate levels
  rows = [[] for i in nindex] # kx, ky, energy and operators, per band
  xys = [(x,y) for x in kxs for y in kys] # all kpoint pairs
  ks = np.array([np.array(R)@np.array([x,y,0.]) for (x,y) in xys]) # change of basis
  if not h.is_sparse: # dense: batch every k-point's H(k) into one numba eigh call
    from .htk.eigenvectors import peigh
    hks = np.array([hk_gen(k) for k in ks],dtype=np.complex128) # H(k) batch
    es_batch,ws_batch = peigh(hks) # batched numba eigh
  for ik,(x,y) in enumerate(xys):
      if not h.is_sparse: evals,waves = es_batch[ik],ws_batch[ik] # eigenvalues
      else: evals,waves = _states_by_side(hk_gen(ks[ik]),nindex)
      # a degenerate level in the basis the operators fix, as get_bands
      # does, so that the values do not depend on the basis of eigh
      waves = degenerate.resolve(operator,evals,waves,k=ks[ik],scale=scale)
      waves = waves.transpose() # transpose
      epos,wfpos = [],[] # positive
      eneg,wfneg = [],[] # negative
      for (e,w) in zip(evals,waves): # loop
        if e>0.0: # positive
          epos.append(e)
          wfpos.append(w)
        else: # negative
          eneg.append(e)
          wfneg.append(w)
      # outwards from zero (sort key is the energy only, so degenerate
      # eigenvalues do not fall through to comparing eigenvector arrays)
      above = sorted(zip(epos,wfpos),key=lambda p: p[0])
      below = sorted(zip(eneg,wfneg),key=lambda p: -p[0])
      for (i,rj) in zip(nindex,rows): # loop over desired bands
        side = above if i>0 else below
        if abs(i)>len(side): # no such band at this k-point
          rj.append([x,y]+[np.nan]*(1+len(operator)))
          continue
        (e,w) = side[abs(i)-1]
        # at the k-point of the state, for an operator that depends on
        # it (velocity, valley), as get_bands does
        rj.append([x,y,e]+[op.braket(w,k=ks[ik]).real for op in operator])
  if write:
    fs.rmglob(output_file+"*") # delete previous files
    for (i,rj) in zip(nindex,rows): # one file per band
      fo = open(output_file+"_"+str(i)+".OUT","w")
      for row in rj:
        fo.write(str(row[0])+"     "+str(row[1])+"   ")
        for c in row[2:]: fo.write(str(c)+"  ")
        fo.write("\n")
      fo.close()
  return [np.array(rj) for rj in rows] # kx, ky, energy, operators


get_bands = selected_bands2d




def ev2d(h,nk=50,nsuper=1,reciprocal=False,
               operator=None,k0=[0.,0.],kreverse=False,write=None):
  """ Calculate the expectation value of a certain operator"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if h.dimensionality!=2: # continue if two dimensional
      raise ValueError("ev2d is only for 2d Hamiltonians")
  require_hermitian(h,"ev2d")
  # this sums an operator over EVERY occupied state, which a partial
  # (eigsh) diagonalization cannot provide -- the sparse branch that used
  # to sit in the loop below asked for a fixed number of states around
  # zero, and did so through a name that was never defined here, so it had
  # never run. Densify instead, as spectrum.total_energy does
  h = h.get_dense()
  hk_gen = h.get_hk_gen() # gets the function to generate h(k)
  (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
  kxs = np.linspace(-nsuper,nsuper,n1,endpoint=True)+k0[0]  # generate kx
  kys = np.linspace(-nsuper,nsuper,n2,endpoint=True)+k0[1]  # generate ky
  if kreverse: kxs,kys = -kxs,-kys
  if reciprocal: R = h.geometry.get_k2K() # get matrix
  else:  R = np.array(np.identity(3)) # get identity
  # setup the operator: names resolved as get_vev does, and on a Nambu
  # Hamiltonian the hole-hole block dropped (operators.vev_operator). The
  # sum below runs over every negative-energy BdG state at k, which at
  # zero pairing holds the occupied electrons at k and the holes of the
  # empty states at -k, so a normal observable came out as S(k)+S(-k)
  operator = [operators.vev_operator(h,h.get_operator(o))
          for o in operator2list(operator)]
  rows = [] # kx, ky and the expectation values
  xys = [(x,y) for x in kxs for y in kys] # all kpoint pairs
  ks = np.array([R@np.array([x,y,0.]) for (x,y) in xys]) # change of basis
  from .htk.eigenvectors import peigh
  hks = np.array([hk_gen(k) for k in ks],dtype=np.complex128) # H(k) batch
  es_batch,ws_batch = peigh(hks) # batched numba eigh
  for ik,(x,y) in enumerate(xys):
      print("Doing",x,y)
      evals,waves = es_batch[ik],ws_batch[ik] # eigenvalues
      waves = waves.transpose() # transpose
      eneg,wfneg = [],[] # negative
      for (e,w) in zip(evals,waves): # loop
        if e<0: # negative
          eneg.append(e)
          wfneg.append(w)
      row = [x,y] # k-point
      for op in operator: # loop over operators
          # op.braket, as selected_bands2d does: braket_wAw takes a matrix
          # and turns an operators.Operator into a zero-dimensional array
          row.append(sum([op.braket(w,k=ks[ik])
              for w in wfneg]).real) # expectation value
      rows.append(row)
  if write:
    fo = open("EV2D.OUT","w") # open file
    for row in rows:
      fo.write(str(row[0])+"     "+str(row[1])+"   ") # write k-point
      for c in row[2:]: fo.write(str(c)+"  ") # write in file
      fo.write("\n") # write in file
    fo.close() # close file
  return np.array(rows) # kx, ky and one column per operator





def ev(h,operator=None,nk=None,**kwargs):
  """Calculate the expectation value of a certain number of operators.
  nk is the k-mesh, by default the one of the mean-field loop that
  produced h, and without one, also after set_filling, at least 30
  points per direction and more for a small cell
  (temperaturetk.occupations.vev_nk)"""
  dm = densitymatrix.full_dm(h,nk=nk,default_nk=vev_nk(h),**kwargs)
  if operator is None: # no operator given on input
    operator = [] # empty list
  elif not isinstance(operator,list): # if it is not a list
    operator = [operator] # convert to list
  # densitymatrix.full_dm builds dm[i,j] = sum_occ conj(psi_i) psi_j, the
  # transpose of the usual rho[i,j] = sum_occ psi_i conj(psi_j), so
  # Tr(dm@A) evaluates <A^T> = <A*> rather than <A>. The two agree for
  # every real operator -- the density, sx, sz, a projector -- which is
  # why this went unnoticed, but for a purely imaginary one (sy, and any
  # current/velocity operator i[H,r]) it silently flips the sign.
  # Cross-checked against magnetism.compute_magnetization, an independent
  # implementation that reads the density matrix elements directly.
  dmt = np.transpose(dm) # the standard density matrix
  out = [np.trace(dmt@op) for op in operator]
  out = np.array(out) # return the result
  out = out.reshape(out.shape[0]) # reshape in case there are indexes
  return out # return array



def site_ev(h,operator=None,nk=None,**kwargs):
  """Site-resolved expectation values of a list of operator matrices, one
  array of length nsites per matrix, sharing one density matrix. On site i
  this is <P_i A> = Tr(rho P_i A), with P_i the projector on the
  components of site i, so it is the sum over the components a of site i
  of sum_b A[a,b] dm[a,b], dm being the transpose of rho (see ev). That
  is O(nnz(A)) per operator, instead of one N x N product per site. None
  stands for the identity, the occupation of each site. A Hermitian matrix
  gives a real array and another one, like a pairing amplitude, a complex
  one (operators.vev_values). nk is the k-mesh, with the default of ev"""
  dm = densitymatrix.full_dm(h,nk=nk,default_nk=vev_nk(h),**kwargs)
  if not isinstance(operator,list): operator = [operator]
  out = []
  for A in operator:
    if A is None: rows = np.asarray(dm.diagonal()).ravel() # the identity
    else: rows = np.asarray(csr_matrix(A).multiply(dm).sum(axis=1)).ravel()
    out.append(operators.vev_values(A,h.full2profile(rows))) # sum each site
  return out



def real_space_vev(h,operator=None,nk=1,nrep=3,name="REAL_SPACE_VEV.OUT",
        write=None,**kwargs):
    """Compute the expectation value in real space. It is real for a
    Hermitian operator and complex for another one, like a pairing
    amplitude. The file holds the profile on nrep cells, and the modulus of
    a complex one, which does not depend on the phase of the condensate"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    from .vev import is_real_vev
    if nk>1: # only Gamma point implemented
        raise NotImplementedError("the real-space expectation value is only "
                "implemented at the Gamma point, so nk must be 1")
    dm = densitymatrix.full_dm(h,nk=nk,**kwargs) # Gamma point DM
    if operator is None: operator = np.identity(dm.shape[0],dtype=np.complex128)
    operator = h.get_operator(operator) # convert to operator
    # with the electron-hole degree of freedom the sum runs over the
    # whole particle-hole-redundant set of negative-energy BdG states,
    # and full2profile below then adds the electron and hole entries of
    # each site: every site came out as exactly 2.0 whatever the
    # density was, destroying all the spatial information. Dropping the
    # hole-hole block of the operator is the convention get_vev uses
    operator = operators.vev_operator(h,operator)
    # densitymatrix.full_dm builds dm[i,j] = sum_occ conj(psi_i) psi_j, the
    # transpose of the usual rho, so contracting it untransposed evaluates
    # <A*> instead of <A> -- invisible for a real operator, a sign flip for
    # a purely imaginary one such as the valley operator or sy. The same
    # fix spectrum.ev carries a few lines above.
    rho = operator(np.transpose(dm),k=[0.,0.,0.]) # compute the projected DM
    rho = np.diag(rho) # extract the diagonal
    if is_real_vev(operator,len(rho),h.dimensionality): rho = rho.real
    rho = h.full2profile(rho) # resum if necessary
    if write: h.geometry.write_profile(
            np.abs(rho) if np.iscomplexobj(rho) else rho,nrep=nrep,name=name)
    return rho










def total_energy(h,nk=None,nbands=None,use_kpm=False,
        kp=None,mode="mesh",tol=1e-1,fermi=0.0):
  """Return the total energy per unit cell, the mean over one Brillouin
  zone of the energy of the occupied states: on a k-mesh of nk points per
  direction (mode="mesh"), on nk random k-points (mode="random"), or with
  an adaptive integration to the tolerance tol (mode="integrate"), which
  nests one integral per direction: at least 21^d k-points in d dimensions,
  and many more for a metal, whose integrand has a kink at the Fermi
  surface. A list of k-points kp, in units of the reciprocal lattice vectors,
  replaces the k-points of the mesh and random modes.

  nk=None is the k-mesh of the mean-field loop that produced h
  (temperaturetk.occupations.readout_nk), and for any other Hamiltonian the
  one of a count of electrons (kpointstk.kmesh.filling_nk). It is 10 in
  mode="random" and with use_kpm=True. On the mesh of a loop with integration="triangle"
  or "qtci" the energy below fermi is integrated over the simplices, as
  in the loop (temperaturetk.occupations.simplex_energy). On another
  mesh it is the sum over the k-points. The Nambu state and the supercells
  made from the state of such a loop are not integrated over its simplices,
  so an energy difference with them needs the sum over the same k-points
  in both, which kp=h.geometry.get_kmesh(nk=nk) gives.

  use_kpm=True takes the energy of each k-point from a stochastic Chebyshev
  expansion with 20 random vectors, and up to 20 orbitals from the exact
  trace, on 10 points per direction by default. The expansion covers the spectrum of H(k), between its lowest
  and its highest eigenvalue, with a resolution of about 1% of its width, so
  beyond the noise of the vectors the result depends neither on the unit nor on the zero
  of energy.

  For a non-Hermitian Hamiltonian this is the real part of the sum of the
  complex eigenvalues whose real part lies below fermi, the real part of
  the biorthogonal expectation value of H in the state that
  densitymatrix.biorthogonal_dm describes, on the k-mesh only"""
  mode = keywords.canonical(mode,_TOTAL_ENERGY_MODES) # any case
  if kp is not None and mode=="integrate":
      raise ValueError("a list of k-points kp sets the k-points of "
              "mode='mesh' or mode='random'; mode='integrate' chooses its "
              "own, so give kp=None with it")
  if h.has_eh and fermi!=0.0:
      raise ValueError("a nonzero fermi is not a rigid shift of a BdG "
        "spectrum (the electron and hole blocks shift by -mu and +mu), "
        "got fermi="+str(fermi)+"; shift the Hamiltonian instead with "
        "h.shift_fermi(-mu) and leave fermi=0")
  if mode=="mesh" and kp is None and nbands is None and not use_kpm:
      e = simplex_energy(h,nk,fermi=fermi) # of a loop with simplex weights
      if e is not None: return e
  if mode=="mesh": # as many points as a count of electrons takes
      nk = readout_nk(h,nk,10 if use_kpm else filling_nk(h))
  elif nk is None: nk = 10
  if h.non_hermitian:
      if (h.has_eh or use_kpm or nbands is not None or mode!="mesh"
              or kp is not None):
          raise NotImplementedError("the total energy of a non-Hermitian "
            "Hamiltonian is only implemented for a normal-state "
            "Hamiltonian, by diagonalizing it fully on the k-mesh "
            "(mode='mesh', nbands=None, use_kpm=False, kp=None)")
      from .klist import kmesh
      es = densitymatrix.nonhermitian_eigenvalues(h,nk=nk).real
      return np.sum(es[es<fermi])/len(kmesh(h.dimensionality,nk=nk))
  if nbands is None: h = h.get_dense()
  if h.is_sparse and not use_kpm: 
      if nbands is None:
        print("Sparse Hamiltonian but no bands given, taking 20")
        nbands=20
  f = h.get_hk_gen() # get generator
  etot = 0.0 # initialize
  iv = 0
  # For a BdG (Nambu) Hamiltonian the sum of the occupied eigenvalues is not
  # the electronic energy: H = (1/2) Psi^dag H_BdG Psi + (1/2) Tr h_e, with
  # h_e the electron block, so E = (sum_{E<0} E_BdG + Tr h_e)/2 -- summing
  # the BdG spectrum alone returns 2*E - Tr h_e instead. The correction is
  # applied per kpoint, so every integration mode below gets it, and with no
  # pairing it reproduces the normal-state energy exactly.
  pediag = None # diagonal of the electron projector, only for Nambu
  if h.has_eh:
      if nbands is not None:
          raise NotImplementedError("the total energy of a BdG/Nambu "
            "Hamiltonian needs the full spectrum, because the constant "
            "(1/2)Tr h_e it has to be combined with is a full trace; got "
            "nbands="+str(nbands)+", use nbands=None")
      pediag = np.array(algebra.todense(operators.get_electron(h))).diagonal()
      pediag = pediag.real # the electron projector is diagonal
  def eh_energy(esum,hk):
    """Turn a sum of occupied BdG eigenvalues into the electronic energy"""
    if pediag is None: return esum # normal state, nothing to do
    tre = np.sum(pediag*np.asarray(hk.diagonal()).ravel()).real # Tr h_e(k)
    return (esum + tre)/2.
  def kpm_energy(hk):
    """Energy below fermi from the Chebyshev expansion of hk, about the
    center of its spectrum and scaled to its half width"""
    from .kpmtk.bandwidth import spectral_bounds
    from .kpmtk.kernels import jackson_npol
    lo,hi = spectral_bounds(hk)
    center,half = (hi+lo)/2.,(hi-lo)/2.
    if half<=1e-10*max(abs(lo),abs(hi)): # every level at the same energy
      return hk.shape[0]*center if center<fermi else 0.
    scale = 1.1*half # the whole spectrum is inside
    npol = jackson_npol(scale,0.02*scale) # resolution relative to the scale
    return kpm.total_energy(hk,scale=scale,center=center,ntries=20,npol=npol,
          fermi=fermi) # the states below fermi, as the diagonalization
  def enek(k):
    """Compute energy in this kpoint"""
    hk = f(k)  # kdependent hamiltonian
    if use_kpm: # Kernel polynomial method
      return eh_energy(kpm_energy(hk),hk)
    else: # conventional diagonalization
      if nbands is None: vv = algebra.eigvalsh(hk) # diagonalize k hamiltonian
      else:
          # the nbands states just below the Fermi energy, from the states
          # nearest to it. They used to be the 4*nbands states nearest to
          # zero, which for a Fermi energy away from zero hold too few of
          # the states below it, or none; the request is now around the
          # Fermi energy, and doubled until it holds them
          kk = 4*nbands
          while True:
              if kk>=hk.shape[0]-1: vv = algebra.eigvalsh(hk) # every state
              else: vv = algebra.partial_eigh(hk,kk,sigma=fermi,
                      return_eigenvectors=False)
              vv = -np.sort(-(vv[vv<fermi])) # below, the highest first
              if len(vv)>=nbands or kk>=hk.shape[0]-1: break
              kk = 2*kk
          vv = vv[0:nbands] # the ones closest to the Fermi energy
      return eh_energy(np.sum(vv[vv<fermi]),hk) # sum energies below fermi energy
  # compute energy using different modes
  if mode in ("mesh","random") and kp is None: # the k-points of the mean
    if mode=="mesh":
      from .klist import kmesh
      kp = kmesh(h.dimensionality,nk=nk)
    else: # random
      kp = [np.random.random(3) for i in range(nk)] # random points
  if mode in ("mesh","random") and not use_kpm and nbands is None:
    # dense, plain-diagonalization case: batch all k-points into one
    # numba eigh call instead of pcall-ing algebra.eigvalsh per k-point
    from .htk.eigenvectors import peigvalsh, hk_matrix_batch
    mats = hk_matrix_batch(f,kp) # H(k) batch, densified
    es_batch = peigvalsh(mats) # (nk,n) eigenvalues
    etot = np.mean([eh_energy(np.sum(es[es<fermi]),m)
            for (es,m) in zip(es_batch,mats)]) # compute total energy
  elif mode in ("mesh","random"):
    etot = np.mean(parallel.pcall(enek,kp)) # compute total energy
  elif mode=="integrate":
    # one Brillouin zone, k in [0,1) per direction, whose volume is 1, so
    # the integral is the mean; it used to run over [-1,1], two zones per
    # direction, and the k-point reached the generator as a bare float
    from scipy import integrate
    d = h.dimensionality
    if d==0: etot = enek([0.,0.,0.]) # nothing to integrate
    else: # nquad takes the innermost momentum first, here the last one
        etot = integrate.nquad(lambda *k: enek(list(k[::-1])+[0.]*(3-d)),
                [[0.,1.]]*d,opts=dict(epsabs=tol,epsrel=tol))[0]
  else:
      raise ValueError("unknown mode "+repr(mode)+"; the total energy "
              "accepts "+", ".join(repr(m) for m in _TOTAL_ENERGY_MODES))
  return etot



from .filling import eigenvalues






@keywords.renamed_keywords(verbosity='verbose')
def reciprocal_map(h,f,nk=40,reciprocal=True,nsuper=1,
        filename="MAP.OUT",
        write=None,verbose=0,grid=False):
    """ Calculates the reciprocal map of something"""
    verbosity = verbose # 0 prints nothing
    write = filewrite.resolve(write,True) # the call, else the global switch
    if reciprocal: fR = h.geometry.get_k2K_generator()
    else: fR = lambda x: x
    if write: fo = open(filename,"w") # open file
    (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
    ks = [] # list with kpoints
    from . import parallel
    for x in np.linspace(-nsuper,nsuper,n1,endpoint=False):
      for y in np.linspace(-nsuper,nsuper,n2,endpoint=False):
          ks.append([x,y,0.])
    ks = np.array(ks)
    tr = timing.Testimator(filename.replace(".OUT",""),
                maxiter=len(ks),silent=verbosity==0)
    def fp(ki): # function to compute the quantity
        if parallel.cores == 1: tr.iterate()
        else: print("Doing",ki)
        k = fR(ki)
        return f(k) # call function
    bs = np.array(parallel.pcall(fp,ks)) # compute all values
    if write:
        for (b,k) in zip(bs,ks): # write everything
            fo.write(str(k[0])+"   "+str(k[1])+"     "+str(b.real))
            fo.write("     "+str(b.imag)+"\n")
            fo.flush()
        fo.close() # close file
    if grid: # if it is a grid
        from .interpolation import points2grid
        kx,ky,bs = points2grid(ks[:,0],ks[:,1],bs,n=[n1,n2])
        ks = np.array([kx,ky])
    return ks,bs



_singlet_modes = { # quantities of singlet_map, of the matrix up-down pairing
    "abs": lambda ud: np.sum(np.abs(ud)),
    "det": np.linalg.det,
    "trace": np.trace,
}


def singlet_map(h,nk=40,nsuper=3,mode="abs"):
    """Compute a map with the superconducting singlet pairing"""
    mode = keywords.canonical(mode,_singlet_modes)
    if mode not in _singlet_modes:
        raise ValueError("unknown mode "+repr(mode)+"; the accepted ones are "
                +str(sorted(_singlet_modes)))
    fun = _singlet_modes[mode]
    hk = h.get_hk_gen() # get function
    from .superconductivity import extract_pairing
    def f(k): # define function
      m = hk(k) # call Hamiltonian
      (uu,dd,ud) = extract_pairing(m) # extract the pairing
      return fun(ud)
    reciprocal_map(h,f,nk=nk,nsuper=nsuper,filename="SINGLET_MAP.OUT")



def pairing_map(h,**kwargs):
    """Compute a map with the superconducting singlet pairing"""
    h0 = h.copy()
    h0.remove_nambu()
    h0.setup_nambu_spinor()
    h = h - h0 # get only the pairing
    hk = h.get_hk_gen() # get function
    def f(k): # define function
        m = hk(k) # call Hamiltonian
        es = algebra.eigvalsh(m)
        return np.max(np.abs(es))
    reciprocal_map(h,f,filename="PAIRING_MAP.OUT",**kwargs)



from .filling import set_filling
from .filling import get_fermi_energy



def get_fermi_energy_T(es,filling,T=0.,fractional=False):
    """Fermi energy of a set of eigenvalues at temperature T.

    filling.get_fermi_energy answers this at T=0, by sorting the
    eigenvalues and cutting between the last occupied and the first empty
    one. That cut is the right answer only if the occupations are steps:
    at finite T the states are occupied with the Fermi-Dirac weight
    1/(1+exp((e-mu)/T)) -- the same weight the density matrix is built
    with (dmtk.fulldm) -- and, wherever the density of states is not
    symmetric about mu, the T=0 cut then holds a different number of
    electrons than was asked for.

    The T=0 cut is the starting point and is returned unchanged whenever
    it already puts exactly the requested number of electrons in the
    system at this temperature, which it does whenever T is small compared
    with the level spacing around it (the near-zero-T regime the SCF loops
    default to) -- so this is a refinement of that answer, not a
    replacement for it. Otherwise the electron count is monotonic in mu,
    and the root is bracketed around the T=0 estimate and bisected.

    fractional=False counts round(len(es)*filling) electrons, the whole
    number of states the T=0 cut holds. fractional=True counts
    len(es)*filling itself: between two whole numbers the Fermi level then
    sits in a level, which the Fermi-Dirac weight occupies in part. The
    normal-state mean-field loops ask for it (scftk.densitydensity,
    scftk.spinspin), so that they hold the charge the KPM loop holds.
    Levels degenerate up to the rounding of the energies, about 1e-14,
    then get occupations that differ by that splitting times 1/(4T), 1e-8
    at T=1e-7, unless the caller gives each multiplet its mean energy
    first (densitymatrix.group_degenerate_levels, which
    full_dm_accumulate_sparse_with_fermi does). T=0 always rounds, since a
    step fills a level fully or not at all."""
    mu0 = get_fermi_energy(es,filling) # zero temperature count
    if T is None or T<=0.: return mu0 # zero temperature, nothing to refine
    es = np.array(es)
    # the number of electrons asked for: rounded to the whole states the
    # T=0 cut holds, or with fractional=True not rounded, so that the level
    # at the Fermi energy is partly occupied and the density matrix holds
    # the fractional charge, as the KPM count does
    # (kpmtk.densitymatrix_kpm._moment_count)
    ntarget = len(es)*filling if fractional else int(round(len(es)*filling))
    # Full or empty: no finite mu holds exactly every state (or none) at
    # T>0, and the T=0 cut, 1e-5 above the top state, occupies that state
    # only by 1/(1+exp(-1e-5/T)), about 1/2 once T >> 1e-5. So mu goes 40 T
    # beyond the last state, where each state misses exp(-40) ~ 4e-18 of
    # an electron, below the 1e-9 relative count accepted below
    if ntarget>=len(es): return max(mu0,np.max(es)+40.*T) # full
    if ntarget<=0: return min(mu0,np.min(es)-40.*T) # empty
    from scipy.special import expit
    def nelec(mu): # number of electrons at this chemical potential
        return np.sum(expit(-(es-mu)/T)) # Fermi-Dirac occupations
    if abs(nelec(mu0)-ntarget)<1e-9*ntarget: return mu0 # already exact
    w = max(4.*T,1e-6) # bracket half width
    emax = np.max(es)-np.min(es) # spread of the spectrum
    wmax = 4.*emax + 40.*T + 1e-6 # well outside the spectrum at this T
    while nelec(mu0-w)>ntarget or nelec(mu0+w)<ntarget: # not bracketed yet
        if w>wmax: # the target is outside the whole spectrum
            raise ValueError("no chemical potential holds "+str(ntarget)
              +" electrons at T="+str(T)+" for this spectrum")
        w *= 2.
    from scipy.optimize import brentq
    # inside a level the count rises by a whole state over a few T, so the
    # tolerance in mu scales with T: 1e-12 at T=1e-7 left 1e-6 of an
    # electron, a noise in the mean field that kept the loop from going
    # below 5e-6. The floor is then the rounding of mu itself
    return brentq(lambda mu: nelec(mu)-ntarget,mu0-w,mu0+w,
            xtol=1e-10*T,rtol=4*np.finfo(float).eps)


def normal_fermi4filling(h,filling,nk=None,T=None,fractional=False):
    """The Fermi energy of get_fermi4filling with the pairing of h left out:
    a Nambu h is counted on its electrons alone, without the pairing. The
    mean-field loops of a Nambu h start from it (bdg_start), and
    scftk.superscf.BdGFermiLevel holds the charge of the paired state"""
    T = fermi_sea_temperature(T)
    from .embedding import Embedding
    if isinstance(h,Embedding): return h.get_fermi4filling(filling) # refused
    if h.has_eh:
        h0 = h.copy()
        h0.remove_nambu()
        return normal_fermi4filling(h0,filling,nk=nk,T=T,fractional=fractional)
    if nk is None: nk = filling_nk(h)
    if h.non_hermitian: # the real parts, see biorthogonal_dm
        es = densitymatrix.nonhermitian_eigenvalues(h,nk=nk).real
        return get_fermi_energy_T(es,filling,T=T,fractional=fractional)
    else:
        es = eigenvalues(h,nk=nk,notime=True)
        return get_fermi_energy_T(es,filling,T=T,fractional=fractional)


def get_fermi4filling(h,filling,nk=None,T=None,fractional=False):
    """Return the fermi energy for a certain filling. nk=None is the k-mesh
    of h.set_filling (temperaturetk.occupations.level_nk). T is the temperature
    of the count; None (the default) is temperaturetk.defaults.FERMI_SEA_T,
    T=0, the step. For a non-Hermitian
    Hamiltonian it cuts the real parts of the complex eigenvalues, which
    is how the states are occupied in densitymatrix.biorthogonal_dm.
    fractional, see get_fermi_energy_T. With a pairing it is the level at
    which the paired state holds the filling, see paired_fermi_energy"""
    T = fermi_sea_temperature(T)
    if nk is None: nk = level_nk(h) # one mesh for both steps
    mu = normal_fermi4filling(h,filling,nk=nk,T=T,fractional=fractional)
    if not h.has_eh: return mu
    return paired_fermi_energy(h,filling,mu,nk=nk,T=T)


def _is_paired(h):
    """Whether a Nambu h has a pairing above the rounding of its hoppings"""
    from .scftk.superscf import pairing_amplitude
    from .multicell import hopping_scale
    return pairing_amplitude(h)>1e-12*hopping_scale(h)


def paired_fermi_energy(h,filling,mu,nk=8,T=0.,tol=1e-10):
    """The chemical potential at which the paired state of a Nambu h, at its
    fixed pairing, holds the filling (get_filling_spinful_nambu) on the
    k-mesh nk and at the temperature T. The search starts at mu, the level
    of the normal state, which is returned for an h without pairing and
    where the paired state already holds the filling.

    At T=0 the states are occupied as the density matrix of an h without a
    temperature occupies them (densitymatrix.step_smearing), and
    h.temperature does not enter. The charge is then continuous and never
    decreases with the chemical potential, so the root is bracketed in steps
    that start at the size of the pairing, and refined. In a gapless state
    whose charge jumps on the mesh at this filling the level is within that
    smearing of the state at the jump and fills it in part, by half for a
    nodal state at half filling. A count with a step gives there one of the
    two sides of the jump"""
    from .scftk.superscf import pairing_amplitude
    from .multicell import hopping_scale
    if not _is_paired(h): return mu
    require_hermitian(h,"the Fermi level of a paired state")
    d = pairing_amplitude(h)
    W = max(hopping_scale(h),d)
    if filling in (0.,1.):
        raise ValueError("a paired state has no Fermi level at filling "
                +str(filling)+": the pairing mixes electrons and holes, so "
                "it is empty or full only at an infinite one. Set the "
                "filling before adding the pairing")
    from scipy.optimize import brentq
    h0 = h.get_dense()
    done,widths = dict(),[] # each shift is diagonalized once
    def excess(x): # charge at the chemical potential mu + x
        if x in done: return done[x]
        hx = h0.copy()
        hx.add_onsite(-(mu+x))
        # the smearing of the shifted h, the one its density matrix has
        Tx = T if T is not None and T>0. else densitymatrix.step_smearing(hx)
        widths.append(Tx)
        f = get_filling_spinful_nambu(hx,nk=nk,T=Tx) - filling
        done[x] = 0. if abs(f)<tol else f # held, the search ends here
        return done[x]
    f0 = excess(0.)
    if f0==0.: return mu
    a,b,step = 0.,-np.sign(f0)*d,d
    while excess(b)*f0>0.: # a and b end on the two sides of the filling
        step = 2*step
        a,b = b,b-np.sign(f0)*step
        if step>1e6*W:
            raise ValueError("no Fermi level was found that gives the "
                "filling "+str(filling)+" in the paired state")
    # inside a jump the charge changes over a few T, as in get_fermi_energy_T
    return mu + brentq(excess,a,b,xtol=1e-10*min(widths),rtol=4*np.finfo(float).eps,
            maxiter=500)


def bdg_start(h,filling,nk=8,T=0.):
    """The Fermi level of the normal state from which the one of a
    Bogoliubov-de Gennes h at a filling starts (the start of
    scftk.superscf.BdGFermiLevel, and set_filling of a Nambu h).

    At T>0 it holds the charge of the filling itself, a fraction of a state
    included, as the one of the normal loops. A state whose pairing dies
    then has the Fermi level and the energy of the normal state. A count
    rounded to whole states leaves the rest of the charge to the shell of
    scftk.superscf.ShellFilling, which moves the chemical potential by dmu
    after the band energy was cut at the rounded level. The step band
    energy then misses (N0-N_step)*dmu, 1e-4 for the honeycomb lattice at
    filling 0.45, nk=6 and T=0.02.

    At T=0 a step fills a level fully or not at all, so the count is
    rounded to whole states and the shell fills the rest of the level. The
    rounded level can sit in a gap away from the level that holds the
    fraction, sorted(es)[floor(N)] with N the count on the mesh, out of the
    shell, and the paired state with a dead pairing then keeps the rounded
    charge (4.0 electrons for 3.6 on a 12-state island). So it is clamped
    to within 1e-12 of that level. A whole count is not touched.

    The compressibility of BdGFermiLevel is not a difference of two of
    these levels, but of two rounded ones: a level at 20 T from another one
    reads there as a kappa far too large (on that island at T=1e-7, 6e5 in
    place of 2.3 at filling 0.28)"""
    if (T is not None and T>0.) or h.non_hermitian:
        return normal_fermi4filling(h,filling,nk=nk,T=T,fractional=True)
    h0 = h.copy()
    h0.remove_nambu()
    es = eigenvalues(h0,nk=nk,notime=True)
    return _clamp_to_fraction(get_fermi_energy(es,filling),es,filling)


def _clamp_to_fraction(mu,es,filling):
    """mu, clamped to within 1e-12 of the level that holds the fraction of
    a count len(es)*filling between two whole numbers of states, see
    bdg_start; mu itself for a whole count"""
    N = len(es)*filling
    if abs(N-round(N))<1e-9 or N<=0. or N>=len(es): return mu
    level = np.sort(es)[int(np.floor(N))] # the level that holds it
    return min(max(mu,level-1e-12),level+1e-12)


def _occupations(es,T):
    """Occupations of the energies es at temperature T: a step at zero
    energy when T is None or 0, the Fermi-Dirac weight otherwise. A level
    at zero up to rounding is half full at any T, the limit of T going to
    zero and what the density matrix gives it"""
    es = np.asarray(es)
    if T is None or T<=0.: # the step
        zero = 1e-12*np.max(np.abs(es),initial=0.) # the rounding of es
        return np.where(np.abs(es)<=zero,0.5,(es<0.).astype(float))
    from scipy.special import expit
    return expit(-es/T) # Fermi-Dirac occupations


def _filling_temperature(h,T):
    """The temperature get_filling counts at: the one given, else the T of
    the self-consistent loop that produced h (h.temperature, stored next
    to h.nk), else zero. Its zero of energy is the chemical potential the
    loop found at that T, so states degenerate with the Fermi level sit
    slightly below it and a step would count all of them as occupied (see
    densitymatrix.default_smearing)."""
    if T is None: T = getattr(h,"temperature",0.)
    return T


def get_filling_spinful_nambu(h,nk=None,T=None,**kwargs):
    """Filling of a spinful Nambu (BdG) Hamiltonian.

    Counting eigenvalues below zero, as the normal-state branch does, is
    meaningless in the Nambu basis: the spectrum is particle-hole
    symmetric, so exactly half of it always sits below zero whatever the
    density is. What the filling actually is, is the weight the negative
    energy BdG states put on the *electron* components,
    n = sum_{E_nk<0} <psi_nk|P_e|psi_nk> / N_k, normalized by the number
    of electron states per unit cell (2 per site, up and down), so that a
    half filled system gives 0.5 like everywhere else in the library.

    At T=0 a paired state is counted with the smearing of its density
    matrix (densitymatrix.step_smearing), as get_vev and set_filling do: a
    level at zero energy, which a gapless state can have, is then filled in
    part, and a gapped state does not see it.

    Without a pairing the electrons are the ones of the normal state, so
    they are counted as get_filling counts it"""
    from .temperaturetk.occupations import normal_state
    h0 = normal_state(h)
    if h0 is not None: return get_filling(h0,nk=nk,T=T,**kwargs)
    from . import operators
    pe = operators.get_electron(h) # electron projector, sparse
    nk = readout_nk(h,nk,filling_nk(h)) # the mesh of the loop, if any
    (es,ws) = h.get_eigenvectors(nk=nk,**kwargs) # eigenvalues and vectors
    ws = np.array(ws) # one state per row
    fac = h.intra.shape[0]/len(es) # one over the number of kpoints in hand
    T = _filling_temperature(h,T)
    if (T is None or T<=0.) and not h.non_hermitian: # paired, from above
        T = densitymatrix.step_smearing(h)
    occ = _occupations(es,T) # occupations
    we = np.real(np.sum(np.conjugate(ws)*(pe@ws.T).T,axis=1)) # electron weights
    ne = np.sum(occ*we) # number of electrons per unit cell
    nstates = h.intra.shape[0]//2 # electron states per unit cell
    return ne*fac/nstates # return the filling


def get_filling(h,T=None,nk=None,**kwargs):
    """Get the filling of a Hamiltonian at this energy.

    nk is the k-mesh of the count. By default it is the one of the
    mean-field loop or of the set_filling that produced h, where h holds
    its filling, and for any other Hamiltonian the default of
    set_filling (kpointstk.kmesh.filling_nk).

    T is the temperature of the count; None takes the one a
    self-consistent h was converged at (h.temperature), and a Hamiltonian
    not produced by a self-consistent loop is counted with a step at zero
    energy. A level the loop filled in part keeps the occupation the loop
    gave it, at any T (temperaturetk.occupations), so a state converged
    at filling 0.3 gives 0.3 also at T=0. This holds on the k-mesh of the
    loop. A loop with integration="triangle" or "qtci" is counted there
    with its own simplex weights (temperaturetk.occupations.loop_simplex)"""
    if h.check_mode("spinful_nambu"): # Nambu
        return get_filling_spinful_nambu(h,nk=nk,T=T,**kwargs)
    else:
        T = _filling_temperature(h,T)
        from .temperaturetk.occupations import loop_occupations, loop_simplex
        if len(kwargs)==0: # the simplex weights of the loop, if any
            found = loop_simplex(h,T=T,nk=nk)
            if found is not None: return float(found[2])
        nk = readout_nk(h,nk,filling_nk(h))
        es = np.array(eigenvalues(h,nk=nk,**kwargs)) # eigenvalues
        ref = loop_occupations(h,T) # the occupations of the loop, if any
        if ref is not None: occ = ref.occupations(es)
        else: occ = _occupations(es,T) # occupations
        return float(np.sum(occ))/len(es) # return filling





def eigenvalues_kmesh(h,nk=20):
    """Get the eigenvalues in a kmesh"""
    if h.dimensionality!=2: # only for 2d
        raise ValueError("eigenvalues_kmesh is only for 2d Hamiltonians")
    from .check import require_hermitian
    require_hermitian(h,"the map of the bands over the Brillouin zone")
    ne = h.intra.shape[0] # number of energies per k-point
    hkgen = h.get_hk_gen() # get the generator
    (n1,n2) = nk_per_direction(nk,2)
    kx = np.linspace(0.,1.,n1,endpoint=False)
    ky = np.linspace(0.,1.,n2,endpoint=False)
    from .htk.eigenvectors import peigvalsh_bloch
    # batched eigh over the mesh, ik outer and jk inner, shape (n1*n2,ne)
    es_batch = peigvalsh_bloch(hkgen,[[ik,jk] for ik in kx for jk in ky])
    es = es_batch.reshape(n1,n2,ne) # reshape to match original layout
    return es # return all the energies




def lowest_energies(h,n=4,k=None,**kwargs):
    """Return the n energies closest to zero at the k-point k, in increasing
    order, or all of them when H(k) has fewer than n"""
    if k is None:
        raise ValueError("lowest_energies needs the k-point to evaluate, pass "
                "it as k")
    numw = min(2*n,h.intra.shape[0]) # not more than the size of H(k)
    es,ws = h.get_eigenvectors(kpoints=False,k=k,numw=numw,**kwargs)
    es = [y for (x,y) in sorted(zip(np.abs(es),es))][0:n]
    es = np.sort(es)
    return es



def get_bandwidth(self,**kwargs):
    """Return the bandwidth of the Hamiltonian"""
    from .gap import optimize_energy 
    self = self.get_dense() # dense matrix
    emin = optimize_energy(self,mode="bottom",**kwargs)
    emax = optimize_energy(self,mode="top",**kwargs)
    return (emin,emax)



