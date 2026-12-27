# library to perform embedding calculations
from __future__ import print_function
from . import filewrite
from . import keywords

from . import green
from . import parallel
from . import algebra
from . import timing
import numpy as np
import scipy.linalg as lg
import os
from .increase_hilbert import full2profile
from . import filesystem as fs
from .hamiltonians import Hamiltonian
from .multihopping import MultiHopping


def _require_same_bonds(hd,h):
    """Raise when the Hamiltonian hd with a defect has other hoppings between
    its cells than the crystal h. The Green's functions take only the matrix
    of its cell, the rest is the crystal, so a bond changed there would be
    left out. A finite hd is the cell alone"""
    if hd.dimensionality==0: return
    a,b = [{d:m for (d,m) in x.get_multihopping().get_dict().items()
            if tuple(d)!=(0,0,0)} for x in (hd,h)]
    a,b = MultiHopping(a),MultiHopping(b)
    if (a-b).norm()>1e-8*max(a.norm(),b.norm()):
        raise ValueError("the Hamiltonian m with the defect has other "
                "hoppings between its cells than the crystal h, and "
                "Embedding changes only one cell, so they would be left out. "
                "Take a larger cell that has the changed bonds inside, with "
                "Embedding(h,m=...,nsuper=...), or pass m.intra to embed the "
                "matrix of the cell alone")


class Embedding():
    """Define an embedding object

    gf_mode: the bulk Green's function, an attribute to set after
        construction. "renormalization" in 1d (the exact decimation),
        "adaptive" in 2d (the decimation along the second lattice vector
        and an adaptive integral along the first), "triangle" in 3d (the
        tetrahedra on an nk^3 mesh). In 2d, "renormalization" takes a
        mesh of nk points along the first lattice vector instead, by
        default tied to delta (resolve_nk); nk is read only there and with
        "full". The density matrix of the default 2d mode, a contour
        integral at complex energies, takes a mesh tied to the distance of
        each point to the real axis (ContourGreen)."""
    def __init__(self,h,m=None,nsuper=None,selfenergy=None):
        """selfenergy: None, or the retarded selfenergy -1j*selfenergy on
        the edge sites of h, a number or a callable of the energy
        (embeddingtk.boundaryembedding). For a periodic h the system is one
        cell of it, and the edge sites are the ones with a bond to another
        cell. For a finite h they are the ones with fewer first neighbors
        than the site with the most, so for a lattice whose sites have
        different numbers of neighbors, as the Lieb lattice, give the
        periodic supercell. A callable that names delta is called as
        selfenergy(z, delta=delta) and has to return its value at
        z + i delta, and any other callable is called as
        selfenergy(z + i delta)."""
        self.H = h.copy() # Pristine Hamiltonian
        self.geometry = self.H.geometry # of the embedded cell
        if selfenergy is not None and self.H.dimensionality>0:
            # the system is one cell alone, with no pair to another cell
            self.geometry = self.geometry.copy()
            self.geometry.set_finite()
        self.dimensionality = self.H.dimensionality
        from .embeddingtk.boundaryembedding import boundary_selfenergy
        self.selfenergy = boundary_selfenergy(selfenergy) # read once
        self.has_gf_generator = False
        self.has_spin = self.H.has_spin
        self.has_eh = self.H.has_eh
        # the per-object store that Hamiltonian has too: the mean-field
        # loop of scftk/densitydensity.py copies it on every iteration
        self.data = dict()
        self.non_hermitian = False # the pristine crystal is Hermitian
        # mode for Green's functions: in 1d the decimation is exact; in 2d
        # the k-integral along the first lattice vector is adaptive, since
        # the fixed mesh of "renormalization" has to resolve delta and the
        # nk=100 it had by default was 11% off at delta=1e-2 and 59% at
        # 1e-3 on a square metal (bug_audit_9.md #78); a 3d crystal takes
        # the tetrahedra, whose error with nk does not grow as delta drops
        if self.dimensionality==3: self.gf_mode = "triangle"
        elif self.dimensionality==2: self.gf_mode = "adaptive"
        else: self.gf_mode = "renormalization"
        self.boundary_embedding_generator = None
        self.mode = "bulk" # mode
        self.nsuper = None # supercell between original Hamiltonian
        if m is not None and selfenergy is not None:
            # the boundary embedding of selfenergy= is built from h alone,
            # so a defect passed as m used to be dropped without a word
            # (bug_audit_6.md #12)
            raise ValueError("Embedding takes either a defect m, embedded "
                    "in the infinite crystal h, or a boundary selfenergy= "
                    "of the finite system h, not both: with selfenergy= the "
                    "defect would be ignored. Put the defect into h itself "
                    "and pass only selfenergy=")
        if m is not None:
            hd = m if isinstance(m, Hamiltonian) else None
            if hd is not None: m = m.intra # get the intracell
            hs = self.H # the crystal, in the cell of m
            m = algebra.todense(m) # the Green's functions are dense
            self.m = m # provided matrix
            if m.shape[0]!=h.intra.shape[0]:
                if nsuper is None:
                    raise ValueError("Dimensions do not match in embedding: "
                            +str(m.shape[0])+" vs "+str(h.intra.shape[0])
                            +" (pass nsuper if m is a supercell onsite matrix)")
                else:
                    self.nsuper = nsuper # store the supercell
                    from .htk.supercell import uncut_supercell
                    hs = uncut_supercell(h,nsuper)
                    if m.shape[0]!=hs.intra.shape[0]:
                        raise ValueError("Dimensions do not match after supercell: "
                                +str(m.shape[0])+" vs "+str(hs.intra.shape[0]))
                    self.geometry = hs.geometry # the sites of the cell of m
            if hd is not None: _require_same_bonds(hd,hs)
        else: self.m = algebra.todense(h.intra) # pristine one
    def get_gf(self,**kwargs):
        return get_gf(self,**kwargs)
    def get_density_matrix(self,ds=None,T=None,**kwargs):
        """Return the density matrix of the embedded cell, in the index
        convention of Hamiltonian.get_density_matrix (see
        embeddingtk.embedded.get_dm).

        With ds, a list of lattice vectors, it returns the dictionary
        {d: matrix} that the mean-field loops read, as
        Hamiltonian.get_density_matrix(ds=...) does. The embedded cell
        is a single cell, so only d=(0,0,0) exists. The density matrix is a
        contour integral at zero temperature, so T is accepted for the
        loops only when it is negligible against the hopping."""
        from .multicell import energy_unit
        if T is not None and T>1e-4*energy_unit(self):
            raise NotImplementedError("the density matrix of an embedded "
                    "cell is a contour integral at zero temperature, so it "
                    "takes no T=%g; use a temperature below 1e-4 of the "
                    "hopping, as the default of the mean-field loops is"%T)
        source = contour_source(self) # the mesh of the contour in 2d
        if ds is None: return get_dm(source,**kwargs)
        ds = [tuple(d) for d in ds]
        if any(d!=(0,0,0) for d in ds):
            raise NotImplementedError("an embedded cell has only the "
                    "density matrix of the cell itself, d=(0,0,0), so an "
                    "interaction between cells is not available. Give a "
                    "larger cell and an interaction inside it, as a "
                    "function Vr(r1,r2) or Jr(r1,r2) that is zero for the "
                    "sites of another cell; got ds=%s"%(ds,))
        return {(0,0,0): get_dm(source,**kwargs)}
    def get_ldos(self,**kwargs):
        return get_ldos(self,**kwargs)
    def ldos(self,**kwargs): 
        return self.get_ldos(**kwargs)
    def get_dos(self,energies=None,**kwargs):
        """The DOS of the embedded cell at one energy, a number, or with
        energies=, as h.get_dos takes them, the pair (energies,dos)"""
        if energies is not None: return self.multidos(es=energies,**kwargs)
        (x,y,d) = self.get_ldos(**kwargs)
        return np.sum(d) # sum the DOS
    def dos(self,**kwargs): 
        return self.get_dos(**kwargs)
    def multidos(self,es=np.linspace(-1.0,1.0,30),
                   energies=None,write=None,**kwargs):
        """The DOS of the embedded cell at many energies, given as es or as
        energies, the pair (energies,dos). It writes no file, write is
        accepted as in the other methods"""
        if energies is not None: es = energies # overwrite
        from .embeddingtk.ldos import ldos_sweep
        (x,y,ldos) = ldos_sweep(self,es,**kwargs) # the sweep of get_ldos
        return (es,np.sum(ldos,axis=1)) # the sum over sites of each map
    def multildos(self,**kwargs):
        """Compute the ldos at different energies"""
        from .embeddingtk.ldos import multildos
        return multildos(self,**kwargs)
    def set_multihopping(self,mh):
        """Set a multihopping as the impurity"""
        dd = mh.get_dict() # get the dictionary
        for d in dd:
            if d not in [(0,0,0)]: pass#raise # not implemented
            else:
                self.m = dd[d] # copy intra cell matrix
    def copy(self):
        from copy import deepcopy
        return deepcopy(self)
    def get_energy_ingap_state(EO,**kwargs):
        from .embeddingtk import ingap
        return ingap.energy_ingap_state(EO,**kwargs)
    # dummy methods for compatibility
    def turn_multicell(self): pass
    def get_multicell(self): return self
#    def turn_dense(self): pass
    def get_dense(self): return self
    is_sparse = False # the matrix m is dense, also for a sparse crystal
    def global_spin_rotation(self,**kwargs):
        """Rotate the spin of the crystal and of the embedded cell, as
        Hamiltonian.global_spin_rotation does. The selfenergy of a boundary
        is the same for both spins, so it stays. The crystal is replaced and
        not changed in place, as in shift_fermi"""
        from .rotate_spin import global_spin_rotation
        self.H = self.H.copy()
        self.H.global_spin_rotation(**kwargs)
        self.m = global_spin_rotation(self.m,**kwargs)
    def get_cell_hamiltonian(self):
        """The embedded cell alone, the matrix m with the defect in it, as
        the Hamiltonian of a finite system, without the crystal around it"""
        h = _embedded_cell(self).get_multicell().copy()
        h.geometry = self.geometry.copy()
        h.geometry.set_finite()
        h.dimensionality = 0
        h.hopping = [] # the bonds to the crystal
        h.V = h.Vchannels = None
        h.is_sparse = False
        h.intra = self.m.copy()
        return h
    def get_dict(self):
        """The hoppings of the embedded cell, {(0,0,0): m}, with the defect
        m in it. The mean-field loops start from this dictionary and give
        the result back through set_multihopping, which reads (0,0,0)
        only, so the defect is kept and the rest of the crystal stays
        the pristine h. It used to return the hoppings of the pristine h,
        so the loop replaced the defect by the pristine cell"""
        return {(0,0,0): self.m}
    @property
    def intra(self):
        """The onsite matrix m of the embedded cell, with the defect in
        it, which the mean-field loops read as the cell of a Hamiltonian"""
        return self.m
    def shift_fermi(self,mu):
        """Add the number mu to the onsite energies of the crystal and of
        the embedded cell, as Hamiltonian.shift_fermi does (-mu on the
        holes of a Nambu Hamiltonian). The crystal is replaced and not
        changed in place, since the shallow copies of an Embedding that the
        mean-field loops take share it. A boundary selfenergy that is a
        function of the energy moves with the levels"""
        old = algebra.todense(_embedded_cell(self).intra)
        self.H = self.H.copy()
        self.H.shift_fermi(mu)
        self.m = self.m + (algebra.todense(_embedded_cell(self).intra) - old)
        if callable(self.selfenergy):
            from .embeddingtk.boundaryembedding import shift_selfenergy
            self.selfenergy = shift_selfenergy(self.selfenergy,mu)
    def _refuse_filling(self,*args,**kwargs):
        """The answer to a search of the Fermi level from a filling"""
        raise ValueError("an embedded cell has no Bloch Hamiltonian and no "
                "filling of its own, since it exchanges electrons with the "
                "infinite crystal around it, which sets the Fermi level. A "
                "mean field of an Embedding needs the chemical potential "
                "fermi= and not filling=; fermi=0. is the Fermi level of a "
                "crystal h that was already shifted to it")
    get_hk_gen = _refuse_filling # the search diagonalizes H(k)
    get_fermi4filling = _refuse_filling
    def get_total_energy(self,**kwargs):
        """An embedded cell has no total energy: the mean-field loops leave
        scf.total_energy as None for it"""
        raise NotImplementedError("the total energy of an embedded cell is "
                "not implemented: it is the energy with respect to the "
                "pristine crystal, which includes the change of the states "
                "around the cell. To order the solutions of a mean field, "
                "use a large supercell with the defect")
    def get_didv(self,**kwargs):
        from .embeddingtk import didv
        return didv.get_didv_single(self,**kwargs)
    def get_didv_all(self,**kwargs):
        from .embeddingtk import didv
        return didv.get_didv(self,**kwargs)
    # for compatibility with kappa functionality
    def didv(self,**kwargs): 
        return self.get_didv(**kwargs) 
    def get_kappa(self,**kwargs):
        from .embeddingtk import kappa
        return kappa.get_kappa(self,**kwargs)






@keywords.renamed_keywords(silent=keywords.silent_alias)
def dos_impurity(h,vc=None,energies=np.linspace(-.5,.5,20),
                   mode="adaptive",delta=None,nk=None,verbose=False,
                   use_generator=False,write=None):
  """The density of states -Im Tr G/pi of the pristine cell and of the
  defective cell vc, by the embedding technique, with the normalization of
  h.get_dos and of Embedding.get_dos. It returned -Im Tr G, pi times the
  DOS (bug_audit_12.md #15).

  delta: the broadening, by default 0.01 times the largest hopping.
  nk: the k-mesh of a mode that sums over one ("renormalization" in 2d,
      "full", the generator, the tetrahedra). By default k_mesh of delta in
      units of the largest hopping
      per direction for "renormalization" and "full", and 50 for the
      tetrahedra of a 3d crystal and for the generator, whose nk^2
      eigenvectors are all kept; the default mode, "adaptive", does not
      read it."""
  silent = not verbose # print the progress if verbose
  write = filewrite.resolve(write,True) # the call, else the global switch
  from .greentk.selfenergy import _selfenergy_modes
  if mode=="adaptative": mode = "adaptive" # as bloch_selfenergy reads it
  mode = keywords.canonical(mode,_selfenergy_modes) # any case
  from .topologytk.green import scaled_energy
  if delta is None: delta = scaled_energy(h,0.01)
  if nk is None: # tied to the broadening, see k_mesh
      if mode=="triangle" or use_generator: nk = 50 # as they were
      elif mode in ("renormalization","full"):
          nk = k_mesh(delta/scaled_energy(h,1.))
      else: nk = nk_floor # not read by the adaptive integral
  if vc is None: vc = h.intra  # assume perfect
  iden = np.identity(h.intra.shape[0],dtype=np.complex128)
  if use_generator:
    getgreen = green.green_generator(h,nk=nk) # get the function
    def get_green(energy): return getgreen(energy,delta=delta)
  else: # use the conventional method
    def get_green(energy):
      return green.bloch_selfenergy(h,energy=energy,delta=delta,nk=nk,
                                       mode=mode)
  def pfun(energy,gselfe=None): # function to parallelize
    if gselfe is None: gselfe = get_green(energy) # get Green and selfenergy
    g,selfe = gselfe
    emat = iden*(energy + delta*1j)  # E +i\delta
    gv = lg.inv(emat - vc -selfe)   # Green function of a vacancy, with selfener
    d = -np.trace(g).imag/np.pi  # DOS of the pristine
    dv = -np.trace(gv).imag/np.pi  # DOS of the defective
    if not silent: print("Done",energy)
    return [d,dv]
  if mode=="triangle" and not use_generator:
    # the tetrahedra of a 3d crystal: the bulk of the whole sweep from one
    # diagonalization of the nk^3 mesh, then the Dyson step energy by energy
    gs,selfes = green.supercell_selfenergy_batch(h,energies,delta=delta,
            nk=nk,nsuper=1,gf_mode=mode)
    out = np.array([pfun(e,(g,s)) for (e,g,s) in zip(energies,gs,selfes)])
  else: # energy by energy
    out = np.array(parallel.pcall(pfun,energies)) # compute
  ds,dsv = out[:,0],out[:,1] # get the different data
  if write:
    np.savetxt("DOS_PRISTINE.OUT",np.array([energies,ds]).T)
    np.savetxt("DOS_DEFECTIVE.OUT",np.array([energies,dsv]).T)
  return ds,dsv # return object





def bulk_and_surface(h1,nk=None,energies=np.linspace(-1.,1.,100),write=None,
                         delta=None,**kwargs):
  """DOS of the bulk and of the surface of a semi-infinite 2D crystal, as
  (energies, bulk DOS, surface DOS), each -Im Tr G without the 1/pi.

  It is the average over a uniform mesh of nk momenta along the edge, and
  delta is the broadening. By default delta is 0.05 times the largest hopping
  and the mesh resolves it. A smaller delta takes more momenta, in proportion
  to 1/delta, and a given nk without delta takes the width that
  the nk momenta resolve."""
  write = filewrite.resolve(write,True) # the call, else the global switch
  from scipy.sparse import csc_matrix,bmat
  if h1.dimensionality!=2:
      raise NotImplementedError("bulk_and_surface is only implemented for 2d "
              "Hamiltonians")
  ik = 0
  h1 = h1.get_multicell() # multicell Hamiltonian
  from .dos import _surface_momenta
  kpath,delta = _surface_momenta(h1,nk=nk,delta=delta)
  tr = timing.Testimator("DOS") # generate object
  dos_bulk = energies*0.0
  dos_sur = energies*0.0
  for k in kpath:
    tr.remaining(ik,len(kpath)) # generate object
    ik += 1
    outs = green.surface_multienergy(h1,k=k,energies=energies,delta=delta,
            **kwargs)
    dos_bulk += np.array([-algebra.trace(g[1]).imag for g in outs])
    dos_sur += np.array([-algebra.trace(g[0]).imag for g in outs])
  dos_bulk /= len(kpath)
  dos_sur /= len(kpath)
  if write: np.savetxt("DOS.OUT",np.array([energies,dos_bulk,dos_sur]).T)
  return energies,dos_bulk,dos_sur




def onsite_defective_central(h,m,nsuper):
    return onsite_supercell(h,nsuper,mc=m)



def central_cell(h,nsuper):
    """The index of the cell of a supercell of nsuper cells of h that holds
    the defect"""
    if h.dimensionality not in (1,2):
        raise NotImplementedError("the supercell onsite matrix is only "
                "implemented for 1d and 2d Hamiltonians")
    from .greentk.supercell import supercell_sizes
    nx,ny = supercell_sizes(h,nsuper) # one number, or one per direction
    ic = nx*ny//2
    if h.dimensionality==2 and nx%2==0: ic = ic - nx//2 # even supercell
    return ic


def onsite_supercell_multicell(h,nsuper,mc=None):
    """Compute the onsite matrix of a supercell, with a defect mc"""
    if nsuper==1: hs = h.copy() # just make a copy
    else:
        from .htk.supercell import uncut_supercell
        hs = uncut_supercell(h,nsuper) # get a supercell of the Hamiltonian
    # new lets replace the onsite matrix of the defective cell
    ni = h.intra.shape[0] # dimension of minimal cell
    nis = hs.intra.shape[0] # dimension of supercell
    if mc is None: return hs.intra
    ### setup the central (defective) cell
    ic = central_cell(h,nsuper)
    ii = ic*ni # first index
    jj = (ic+1)*ni # last index
    hs.intra[ii:jj,ii:jj] = mc[:,:] # replace
    return hs.intra # return intracell

# redefine
def onsite_supercell(h0,nsuper,**kwargs):
    """Generic function for supercell"""
    try: # try to use the non multicell method
        h = h0.get_no_multicell()
        multicell_mode = False
    except: # if not possible, try the multicell one (not well tested yet)
        h = h0.copy()
        multicell_mode = True
    if multicell_mode:
        print("WARNING, Multicell function in onsite_supercell")
        return onsite_supercell_multicell(h,nsuper,**kwargs)
    else:
        return onsite_supercell_no_multicell(h,nsuper,**kwargs)



def onsite_supercell_no_multicell(h,nsuper,mc=None):
    """Compute the onsite matrix of a supercell, with a defect mc"""
    if nsuper==1:
        if mc is None: return h.intra # pristine
        else: return mc # defective
    if h.is_multicell: # try to make it multicell
        from .htk.kchain import detect_longest_hopping
        if detect_longest_hopping(h)>1:
            print("This function requires short-range hopping, stopping")
            raise NotImplementedError("Not implemented beyond nearest-neighbor hopping")
        h = h.get_no_multicell() # redefine
    from .checkclass import is_iterable
    if not is_iterable(nsuper): # just a number
        if h.dimensionality==1: nsuper = [nsuper,1]
        elif h.dimensionality==2: nsuper = [nsuper,nsuper]
        else:
            raise NotImplementedError("a single number for nsuper is only "
                    "understood for 1d and 2d Hamiltonians, give one size per "
                    "direction")
    if h.dimensionality>2:
        raise NotImplementedError("the supercell onsite matrix is only "
                "implemented up to 2d")
    #### this is a dirty workaround ####
    if h.dimensionality==1:
        h = h.copy()
        h.tx = h.inter
        h.ty = h.intra*0.0
        h.txy = h.intra*0.0
        h.txmy = h.intra*0.0
    #### end of the dirty trick ###
    nx,ny = nsuper[0],nsuper[1]
    n = nx*ny # number of cells
    dim = h.intra.shape[0] # orbitals per cell
    dag = algebra.dagger
    intra = algebra.todense(h.intra)
    tx = algebra.todense(h.tx)
    ty = algebra.todense(h.ty)
    txy = algebra.todense(h.txy)
    txmy = algebra.todense(h.txmy)
    mc = intra if mc is None else algebra.todense(mc)
    # place only the O(n) nonzero neighbor blocks directly in the dense
    # output, instead of building an n x n (mostly-None) block list and
    # routing it through scipy.sparse.bmat -- for the fixed, regular
    # nearest-neighbor block structure used here, the sparse machinery
    # (COO/CSC construction, index-dtype inference) costs far more than
    # the O(n) numpy slice-assignments it replaces.
    def kidx(x,y): return x*ny+y # matches the (i,j) row-major order below
    out = np.zeros((n*dim,n*dim),dtype=np.complex128)
    for x in range(nx):
        for y in range(ny):
            k = kidx(x,y)
            out[k*dim:(k+1)*dim,k*dim:(k+1)*dim] = intra # intracell
            if x+1<nx: # (dx,dy) = (1,0) and its dagger
                k2 = kidx(x+1,y)
                out[k*dim:(k+1)*dim,k2*dim:(k2+1)*dim] = tx
                out[k2*dim:(k2+1)*dim,k*dim:(k+1)*dim] = dag(tx)
            if y+1<ny: # (dx,dy) = (0,1) and its dagger
                k2 = kidx(x,y+1)
                out[k*dim:(k+1)*dim,k2*dim:(k2+1)*dim] = ty
                out[k2*dim:(k2+1)*dim,k*dim:(k+1)*dim] = dag(ty)
            if x+1<nx and y+1<ny: # (dx,dy) = (1,1) and its dagger
                k2 = kidx(x+1,y+1)
                out[k*dim:(k+1)*dim,k2*dim:(k2+1)*dim] = txy
                out[k2*dim:(k2+1)*dim,k*dim:(k+1)*dim] = dag(txy)
            if x+1<nx and y-1>=0: # (dx,dy) = (1,-1) and its dagger
                k2 = kidx(x+1,y-1)
                out[k*dim:(k+1)*dim,k2*dim:(k2+1)*dim] = txmy
                out[k2*dim:(k2+1)*dim,k*dim:(k+1)*dim] = dag(txmy)
    ### setup the central (defective) cell
    ii = central_cell(h,nsuper)
    out[ii*dim:(ii+1)*dim,ii*dim:(ii+1)*dim] = mc # central onsite
    return out


def get_gf(self,operator=None,**kwargs):
    """Return the Green's function

    operator: None, or an operator spec (a name, a matrix, an Operator,
        a potential). The Green's function G is then weighted with that
        operator A as (G A + A G)/2, so that -Im of its diagonal over pi
        is the map of Embedding.get_ldos with the same operator, the
        local matrix element of ldos.green2ldos. It is applied here
        rather than in each branch so that both the exact and the
        boundary-selfenergy Green's functions honour it. A name or a
        potential is built on the embedded cell, the supercell when
        nsuper>1 (embeddingtk.ldos.operator_matrix).
    delta: the broadening, by default 0.01 times the largest hopping of the
        crystal, and 1e-4 times it with a boundary selfenergy.
    """
    if self.selfenergy is None: # no selfenergy given, compute it
        gv = get_gf_exact(self,**kwargs)
    else: # a selfenergy is given
        from .embeddingtk.boundaryembedding import boundary_embedding_gf
        gv = boundary_embedding_gf(self,selfenergy=self.selfenergy,**kwargs)
    if operator is not None: # weight with the operator
        from .embeddingtk.ldos import operator_matrix
        op = operator_matrix(self,operator,nsuper=kwargs.get("nsuper",1))
        gv = algebra.todense(gv)
        gv = (gv@op + op@gv)/2. # symmetric, see the docstring
    return gv


def _embedded_cell(self):
    """The cell of the periodic embedding. When self.m is the onsite
    matrix of a supercell (self.nsuper times the original cell) with a
    defect in it, that supercell is the cell used for the bulk selfenergy,
    so that the outer nsuper of get_gf_exact plays the same role (extra
    padding around the given defective supercell) as it does in the
    plain, non-supercell case"""
    h = self.H
    if self.nsuper is not None:
        from .htk.supercell import uncut_supercell
        h = uncut_supercell(h,self.nsuper)
    return h


def _dyson(ms,selfe,e,delta):
    """Green's function of the defective cell ms with the bulk selfenergy
    selfe at the energy e"""
    iden = np.identity(ms.shape[0],dtype=np.complex128) # identity
    emat = iden*(e + delta*1j) # energy matrix
    return algebra.inv(emat - ms - selfe) # Defective Green function


# The default k-mesh of a k-sum over the Brillouin zone at the broadening
# eta: nk = nk_per_delta/eta points per direction, and at least nk_floor.
# The sum converges as exp(-a nk eta), the pole of the Green's function
# being at a distance eta/v from the real k axis. Measured against the
# adaptive integral at error=1e-9 (bug_audit_9.md #78), the worst local
# Green's function at nk*eta=8, relative to its largest entry, was 9e-4 at
# eta=1e-1, 3e-4 at 1e-2 and 9e-5 at 1e-3 (square metal at E=1, honeycomb
# metal at E=0.1 and E=1, a gapped s-wave honeycomb); nk*eta=4 gave 1e-2,
# 4e-3 and 2e-3. eta is in units of the largest hopping (resolve_nk). The
# contour of the density matrix (contour_mesh) reads no nk.
nk_per_delta = 8.
nk_floor = 100 # the old fixed default, so that delta>=0.08 does not move
nk_triangle = 100 # the tetrahedra of 3d, whose error does not grow as delta drops
# The contour of the density matrix of a 2d embedding (contour_mesh). Its
# points are at complex energies, eta = |Im z + delta| between delta (the
# end of the contour at the Fermi energy) and the radius of the contour, 5
# by default, in units of the largest hopping. Most of them are far from the
# real axis, where 8/eta points would be fewer than 20. The ones close to the
# axis carry a small arc of the contour, so their mesh is capped: without a cap
# the end point takes 8/delta points (800 at the default delta, 0.01 of the
# hopping, and 8000 at 0.001) and the cap is what keeps a small delta affordable. Measured on the
# spinful honeycomb, pristine and with an antiferromagnetic cell, against
# adaptive at error=1e-9: floor 20 and cap 50 give the density matrix to
# 2.5e-5 at delta=1e-2 and 3.6e-5 at 1e-3, below the 1e-4 tolerance of the
# contour itself, at 1.6-1.8 s against 1.05 s for nk=20 everywhere (2e-4 off) and
# 6.7 s for adaptive; cap 100 gives 4e-6 to 9e-6 at 2.6-2.9 s, and no cap
# 1.6e-7 at 5.1 s (bug_audit_9.md #78). On the spinless square metal the
# cap 50 leaves 1.6e-5 to 5.6e-4 against the exact density, depending on
# the filling, and at two of five fillings the adaptive contour takes 10^4
# points, about 270 s, likely (not checked) because 8/eta jumps by one
# point between eta=0.16 and 0.4 (bug_audit_6.md, the embedding entry).
nk_contour_floor = 20
nk_contour_cap = 50


def k_mesh(delta,energy=0.,floor=None):
    """The default number of k-points per direction of a k-sum at the
    complex energy energy+1j*delta, both in units of the largest hopping,
    nk_per_delta/eta with eta its distance to the real axis, at least floor
    (nk_floor by default). Converged to about 1e-3 relative (see
    nk_per_delta)."""
    if floor is None: floor = nk_floor
    eta = abs(np.imag(energy)+delta) # the distance to the real axis
    if eta==0.:
        raise ValueError("the default k-mesh resolves the broadening, "
                "nk = %g/delta, and an energy on the real axis with "
                "delta=0 has none; pass nk= or a delta>0"%nk_per_delta)
    return max(floor,int(np.ceil(nk_per_delta/eta)))


def contour_mesh(energy,delta,scale=1.):
    """The k-mesh of a point energy+1j*delta of the contour of the density
    matrix of a 2d embedding: nk_per_delta/eta, at least nk_contour_floor
    and at most nk_contour_cap (see those), with eta measured in units of
    scale, the largest hopping. eta counts as 1e-2 at least, since the
    weight of a point closer to the axis is smaller than its error"""
    eta = max(abs(np.imag(energy)+delta)/scale,1e-2)
    return min(nk_contour_cap,k_mesh(eta,floor=nk_contour_floor))


class ContourGreen():
    """The Green's function that the contour of the density matrix of a 2d
    embedding in the default mode reads. The contour points sit at complex
    energies, where the integrand over k is smooth, so a mesh tied to their
    distance to the real axis in units of the largest hopping (contour_mesh)
    replaces the adaptive integral of the real axis, at a fraction of its
    cost. The points of the vertical end at the Fermi energy take the two
    meshes of embedded.axis_green, with the same cap. An nk of the caller is
    not read, as in the adaptive mode: the mean-field loops always pass one"""
    def __init__(self,eb):
        from copy import copy
        from .htk.kchain import energy_scale
        self.embedding = copy(eb) # shallow, only the mode differs
        self.embedding.gf_mode = "renormalization"
        self.selfenergy = eb.selfenergy # None, see contour_source
        self.scale = energy_scale(eb.H) # the largest hopping
    def get_gf(self,energy=0.,delta=1e-2,nk=None,**kwargs):
        nk = contour_mesh(energy,delta,scale=self.scale)
        return self.embedding.get_gf(energy=energy,delta=delta,nk=nk,**kwargs)


def contour_source(self):
    """The object whose get_gf the density matrix integrates: a
    ContourGreen for a 2d embedding of a crystal in the default mode, and
    the embedding itself otherwise"""
    if self.selfenergy is not None or self.dimensionality!=2: return self
    from .greentk.selfenergy import _selfenergy_modes
    mode = self.gf_mode
    if mode=="adaptative": mode = "adaptive"
    if keywords.canonical(mode,_selfenergy_modes)!="adaptive": return self
    return ContourGreen(self)


def _reads_nk(self):
    """Whether the bulk Green's function of the embedding sums over a
    k-mesh of nk points: the "renormalization" mode in 2d (in 1d it is
    the exact decimation) and the "full" k-sum. The adaptive integral
    and the decimation do not read nk, and the tetrahedra of 3d take
    their own nk_triangle"""
    from .greentk.selfenergy import _selfenergy_modes
    mode = self.gf_mode
    if mode=="adaptative": mode = "adaptive" # as bloch_selfenergy reads it
    mode = keywords.canonical(mode,_selfenergy_modes)
    if mode=="full": return True
    return mode=="renormalization" and self.dimensionality==2


def resolve_delta(self,delta):
    """The broadening of the Green's function of an embedding in a crystal:
    the delta of the caller when there is one, and 0.01 times the largest
    hopping of the crystal"""
    if delta is not None: return delta # the caller always wins
    from .topologytk.green import scaled_energy
    return scaled_energy(self.H,1e-2)


def resolve_nk(self,nk,energy=0.,delta=None):
    """The k-mesh of the bulk Green's function of the embedding: the nk
    of the caller when there is one, nk_triangle in 3d, and k_mesh of the
    energy and of delta in units of the largest hopping for a mode that
    sums over a mesh (_reads_nk). A mode that does not
    read nk gets nk_floor, which it ignores"""
    if nk is not None: return nk # the caller always wins
    if self.dimensionality==3: return nk_triangle
    if not _reads_nk(self): return nk_floor # not read
    from .topologytk.green import scaled_energy
    t = scaled_energy(self.H,1.)
    return k_mesh(resolve_delta(self,delta)/t,energy=energy/t)


def get_gf_exact(self,energy=0.0,delta=None,
        nsuper=1,nk=None,error=1e-3,chain_error=None):
    """Return the Green's function of the defective cell, or of the
    supercell of nsuper cells around it.

    nk: the k-mesh of a mode that sums over one ("renormalization" in 2d,
        "full"). By default nk_per_delta/eta points, eta the distance of
        the complex energy to the real axis, and at least nk_floor
        (resolve_nk); the default 2d mode, "adaptive", does not read it.
    error, chain_error: the relative error of the adaptive integrals over k
        and of the decimations, and the one of the decimations alone, see
        bloch_selfenergy"""
    delta = resolve_delta(self,delta)
    nk = resolve_nk(self,nk,energy=energy,delta=delta)
    h = _embedded_cell(self)
    g,selfe = green.supercell_selfenergy(h,e=energy,delta=delta,nk=nk,
            nsuper=nsuper,gtype=self.mode,gf_mode=self.gf_mode,
            error=error,chain_error=chain_error)
    ms = onsite_defective_central(h,self.m,nsuper)
    return _dyson(ms,selfe,energy,delta)


def get_gf_exact_batch(self,energies,delta=None,nsuper=1,nk=None):
    """get_gf_exact at every energy of energies, as a list of matrices.
    The bulk selfenergies of the whole sweep come from one call of
    green.supercell_selfenergy_batch, so that with gf_mode="triangle"
    the nk^3 mesh is diagonalized once and not once per energy, and the
    Dyson step is done energy by energy. The default nk is the finest
    resolve_nk asks for over the sweep"""
    delta = resolve_delta(self,delta)
    if nk is None:
        nk = max(resolve_nk(self,None,energy=e,delta=delta) for e in energies)
    h = _embedded_cell(self)
    gs,selfes = green.supercell_selfenergy_batch(h,energies,delta=delta,
            nk=nk,nsuper=nsuper,gtype=self.mode,gf_mode=self.gf_mode)
    ms = onsite_defective_central(h,self.m,nsuper)
    return [_dyson(ms,selfe,e,delta) for (e,selfe) in zip(energies,selfes)]


from .embeddingtk.embedded import get_dm
from .embeddingtk.embedded import embed_hamiltonian
from .embeddingtk.selfenergies import get_selfenergy_from_potential
from .embeddingtk.ldos import get_ldos











