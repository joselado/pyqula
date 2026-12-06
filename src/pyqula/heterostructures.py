from __future__ import print_function
from . import filewrite
import numpy as np
import pylab as py
from copy import deepcopy as dc
import scipy.linalg as lg
from scipy.sparse import bmat,coo_matrix,csc_matrix
from . import green
from .algebra import dagger

dag = dagger

class Heterostructure():
    """Class for a HTstructure"""
    def copy(self):
      """Copy the HTstructure"""
      from copy import deepcopy
      return deepcopy(self)
    def __init__(self,h=None):  # initialization using a hamiltonian
      self.file_right_green = "green_right.dat"  # in/out file for right green
      self.file_left_green = "green_left.dat"   # in/out file for left green
      self.file_heff = "heff.dat"   # out for the effective hamiltonian
      self.scale_rc = 1.0 # scale coupling to the right lead
      self.scale_lc = 1.0 # scale coupling to the left lead
      self.is_sparse = False
      self.dimensionality = 1 # default is one dimensional
      self.coupling = None # the c of set_coupling, the default T of get_kappa
      self.delta = 1e-4
      self.extra_delta_central = 0. # additional delta in the central region
      self.extra_delta_right = 0. # additional delta in the right region
      self.extra_delta_left = 0. # additional delta in the left region
      self.interpolated_selfenergy = False
      self.use_minimal_selfenergy = False # use a model selfenergy
      self.minimal_selfenergy_gamma = 1.0 # the Gamma of the leads
      self.block_diagonal = False
      if h is not None:
        self.heff = None  # effective hamiltonian
        self.right_intra = h.intra  # intraterm in the right lead
        self.right_inter = h.inter  # interterm in the right lead (to the right)
        self.right_green = None  # right green function
        self.left_intra = h.intra  # intraterm in the left lead
        self.left_inter = dagger(h.inter)  # interterm in the left lead (to the left)
        self.left_green = None  # left green function
        self.central_intra = h.intra  # intraterm in the center
        self.right_coupling = h.inter # coupling from the center to the right lead
        self.left_coupling = dagger(h.inter) # coupling from the center to the left lead
        # geometry of the central part
        gc = dc(h.geometry)
        self.central_geometry = gc # geometry of the central part
        # additional degrees of freedom
        self.has_spin = h.has_spin   # spin degree of freedom
        self.has_eh = h.has_eh   # electron hole pairs
    def surface_dos(self,**kwargs):
        from .transporttk import sdos
        return sdos.surface_dos(self,**kwargs)
    def get_kdos(self,**kwargs):
        from .transporttk import kdos
        return kdos.kdos(self,**kwargs)
    def get_ldos(self,**kwargs):
        from .transporttk import ldos
        return ldos.ldos(self,**kwargs)
    def get_dos(self,**kwargs):
        from .transporttk import dos
        return dos.get_dos(self,**kwargs)
    def get_coupled_central_dos(self,**kwargs):
        return device_dos(self,mode="central",**kwargs)
    def get_coupled_left_dos(self,**kwargs):
        return device_dos(self,mode="left",**kwargs)
    def get_coupled_right_dos(self,**kwargs):
        return device_dos(self,mode="right",**kwargs)
    def landauer(self,energy=0.,left_channel=None,
                  right_channel=None,**kwargs):
      """ Return the Landauer transmission"""
      if self.has_eh:
          raise NotImplementedError("the Landauer formula is not valid "
            +"with the electron-hole (Nambu) degree of freedom, since a "
            +"Cooper pair carries charge 2e; use didv instead, which uses "
            +"the BTK/BdG scattering formula")
      if left_channel is not None or right_channel is not None:
          # these were accepted and then dropped by landauer's own
          # **kwargs, so channel resolution never happened
          raise NotImplementedError("channel-resolved transmission "
            +"(left_channel/right_channel) is not implemented; use "
            +"get_smatrix and project the transmission block yourself")
      # kwargs used to be accepted here and then dropped on the floor
      return landauer(self,energy=energy,**kwargs)
    def write_green(self):
        """Writes the green functions in a file"""
        from .green import write_matrix
        write_matrix(self.file_right_green,self.right_green)
        write_matrix(self.file_left_green,self.left_green)
    def read_green(self):
      """Reads the green functions from a file"""
      from .green import read_matrix
      self.right_green = read_matrix(self.file_right_green)
      self.left_green = read_matrix(self.file_left_green)
    def write_heff(self):
      """ Writes effective hamiltonian in a file"""
      from .green import write_sparse
      write_sparse(self.file_heff,self.heff)
    def eigenvalues(self,numeig = 10,effective=False,full=False):
      """ Calculates eigenvalues of the central part """
      return eigenvalues(self,numeig=numeig,effective=effective,
                          full=full)
    def replace_center(self,ht_replacement):
        """ Replaces the central part by the second argument"""
        self.central_intra = ht_replacement.central_intra  # make the change
    def calculate_surface_green(self,energy=0.0,delta=0.0001,error=0.0000001):
        """Calculate the surface Green function"""
        delta = self.delta
        # Right
        intra = self.right_intra
        inter = self.right_inter
        gbulk,g = green.green_renormalization(intra,inter,error=error,
                                               energy=energy,delta=delta)
        self.right_green = g # save green function
        # Left
        intra = self.left_intra
        inter = self.left_inter
        gbulk,g = green.green_renormalization(intra,inter,error=error,
                                               energy=energy,delta=delta)
        self.left_green = g # save green function
        self.energy_green = energy # energy of the Green function
    def copy_surface_green(self,ht):
        """Copy the surface Green fucntions"""
        self.energy_green = ht.energy_green
        self.left_green = ht.left_green
        self.right_green = ht.right_green
    def get_selfenergy(self,energy,**kwargs):
       """Return selfenergy of iesim lead"""
       from .transporttk.selfenergy import get_selfenergy
       return get_selfenergy(self,energy,**kwargs)
    def get_selfenergy_batch(self,energies,**kwargs):
       """Return selfenergy of iesim lead at many energies at once, using
       a numba prange-parallel Sancho-Rubio iteration (see
       transporttk/selfenergy.py:get_selfenergy_batch)"""
       from .transporttk.selfenergy import get_selfenergy_batch
       return get_selfenergy_batch(self,energies,**kwargs)
    def get_reflection_normal_lead(self,s):
       from .transporttk.builder import get_reflection_normal_lead
       return get_reflection_normal_lead(self,s)
    def get_central_gmatrix(self,**kwargs):
       """Return the inverse central Green's function"""
       from .transporttk.smatrix import get_central_gmatrix
       return get_central_gmatrix(self,**kwargs) 
    def with_delta(self,delta):
       """Return a copy of this junction whose broadening is `delta`.

       The broadening is an attribute, read independently by the lead
       selfenergies and by the central Green's function, so this is how a
       `delta=` keyword given to a single call (didv, get_smatrix,
       get_tmatrix) is made to mean exactly what the attribute means.
       The copy is shallow: nothing downstream mutates the leads, and a
       deepcopy of them would cost more than the calculation it
       precedes. So the copy shares its blocks, Hl, Hr, and for a 2D
       junction central_hamiltonians and build_kwargs, with this junction,
       and an in-place edit of them reaches both; use copy() to edit."""
       from copy import copy
       out = copy(self) # shallow, the matrices are shared
       out.delta = delta # the only thing that changes
       return out
    def generate(self,k,prepared=None):
       """The 1D junction at the momentum k along the interface, for a 2D
       junction, with the broadening and the coupling of this one.
       prepared is transporttk.builder.PreparedSlices(self), for a loop
       over k that does not change the junction"""
       from .transporttk.builder import junction_at_k
       return junction_at_k(self,k,prepared=prepared)
    def set_coupling(self,c):
       """Scale the coupling between the leads and the central part by c,
       the coupling of get_kappa. It is recorded, and get_kappa uses it
       when it is given no T, as LocalProbe.get_kappa uses its own T."""
       self.scale_lc = np.sqrt(c)
       self.scale_rc = np.sqrt(c)
       self.coupling = c
    def setup_selfenergy_interpolation(self,es=np.linspace(-4.0,4.0,100),
             delta=0.0001,pristine=False):
        """Create the functions that interpolate the selfenergy"""
        from .interpolation import intermatrix
        self.interpolated_selfenergy = False # set as False
        fsl = lambda e: self.get_selfenergy(e,delta=delta,lead=0,pristine=pristine)
        fsr = lambda e: self.get_selfenergy(e,delta=delta,lead=1,pristine=pristine)
        fun_sr = intermatrix(fsr,xs=es) # get the function
        fun_sl = intermatrix(fsl,xs=es) # get the function
        self.selfgen = [fun_sl,fun_sr] # store functions
        self.interpolated_selfenergy = True # set as true
    def didv(self,**kwargs):
        from .transporttk.didv import generic_didv
        return generic_didv(self,**kwargs)
    def didv_curve(self,energies,**kwargs):
        from .transporttk.didv import didv_curve
        return didv_curve(self,energies,**kwargs)
    def kdidv(self,**kwargs):
        from .transporttk.didv import didv_kmap
        return didv_kmap(self,**kwargs)
    def block2full(self,sparse=False):
        """Put in full form"""
        return block2full(self,sparse=sparse)
    def get_kappa(self,temp=0.,**kwargs):
        """Kappa (SC/normal conductance power-law ratio). temp=0 (default)
        keeps the original zero-temperature get_kappa_ratio behavior
        unchanged; temp!=0 routes through the thermally-averaged
        get_kappa_finite_temperature_energies instead (see kappa.py),
        which shares one AAA self-energy interpolant across the whole
        thermal sweep for whichever branch is superconducting rather than
        rebuilding it call by call. Accepts the same single-`energy`
        convention as the zero-temperature path (returning a scalar);
        pass `energies=[...]` explicitly for the batched multi-energy
        result instead.

        `T` is the coupling the exponents are taken at. By default it is
        the c of the last set_coupling(c), and 1e-2, the tunnelling
        regime, on a junction that was never given one. It is not the
        scale 1 such a junction is built with: at full coupling the
        normal conductance saturates, its exponent goes to zero, and the
        ratio is meaningless (2.000399 at T=1e-2 and 23.627934 at T=1 on
        an N-S chain, Delta=0.1, bug_audit_10.md, finding 9). It used to
        be 1e-2 whatever set_coupling gave."""
        from .transporttk.kappa import get_kappa_ratio
        if "T" not in kwargs:
            c = getattr(self,"coupling",None) # None, never set
            kwargs["T"] = 1e-2 if c is None else c
        return get_kappa_ratio(self,temp=temp,**kwargs)
    def get_dc_current(self,voltage,**kwargs):
        """Floquet-Keldysh DC current (MAR/AC-Josephson) at a given bias
        voltage, following San-Jose, Cayao, Prada, Aguado, NJP 15, 075019
        (2013) (arXiv:1301.4408). The leads are one-dimensional and in the
        Nambu basis; a junction with an explicit central region is solved
        by the dense Floquet inversion, and one without by the faster
        chain of keldyshtk/current.py. The current is the charge leaving
        the left side through the biased bond, the one next to the right
        lead, so with a superconducting central cell under a normal left
        lead it includes what the pairing of that cell takes"""
        from .keldysh import dc_current
        return dc_current(self,voltage,**kwargs)
    def get_iv_curve(self,voltages,**kwargs):
        """Floquet-Keldysh I(V) curve, see get_dc_current"""
        from .keldysh import iv_curve
        return iv_curve(self,voltages,**kwargs)
  




def create_leads_and_central(h_right,h_left,h_central,num_central=1,
      interpolation="None",block_diagonal=True):
  """ Creates an HTjunction by giving the hamiltonian
     of the leads and the center, with a certain number of cells
     in the center  """
  # check the hamiltonians
  if num_central==1: block_diagonal = False
#  h_right.check()
#  h_left.check()
#  h_central.check()
  ht = HTstructure(h_central) # create HTstructure
  ht.has_eh = h_right.has_eh # if it has electron-hole
  ht.get_eh_sector = h_right.get_eh_sector # if it has electron-hole
  # assign matrices of the leads
  ht.right_intra = h_right.intra.copy()  
  ht.right_inter = h_right.inter.copy()  
  ht.left_intra = h_left.intra.copy()  
  ht.left_inter = dagger(h_left.inter).copy() 
  # create matrix of the central part and couplings to the leads
  from scipy.sparse import csc_matrix,bmat
  z = csc_matrix(h_central.intra*0.0j) # zero matrix
  hc = [[None for i in range(num_central)] for j in range(num_central)]
  tcr = [[None] for i in range(num_central)]
  tcl = [[None] for i in range(num_central)]  
  ##############################################################
  # create the centrla hamiltonian according to different schemes
  ##############################################################
  if not block_diagonal: 
    ec = csc_matrix(h_central.intra) 
    er = csc_matrix(h_right.intra) 
    el = csc_matrix(h_left.intra) 
    tr = csc_matrix(h_right.inter) 
    tl = csc_matrix(h_left.inter) # the LEFT lead's hopping, not the right's
    tc = csc_matrix(h_central.inter) 
  if block_diagonal: 
    ec = h_central.intra.copy()  
    er = h_right.intra.copy()  
    el = h_left.intra.copy()  
    tr = h_right.inter.copy()  
    tl = h_left.inter.copy() # the LEFT lead's hopping, not the right's
    tc = h_central.inter.copy() 
  # central part is pure central input hamilotnian
  if interpolation=="None": # without central interpolation
    for i in range(num_central):  # intra term of the central blocks
      hc[i][i] = ec
    for i in range(num_central-1): # interterm of the central blocks
      hc[i][i+1] = tc
      hc[i+1][i] = dagger(tc)

  # central part is a step of the right and left hamiltonians
  elif interpolation=="step": # with step interpolation
    # intraterm
    for i in range(num_central):  # intra term of the central blocks
      if i<num_central/2:
          hc[i][i] = el
      elif i>num_central/2:
          hc[i][i] = er
      elif i==num_central/2:
          hc[i][i] = ec
      else:
        raise ValueError("the central-block index fell outside the junction "
                "while assigning the onsite matrices")
    # interterm
    for i in range(num_central-1): # interterm of the central blocks
      if i<num_central/2:
        hc[i][i+1] = tl
        hc[i+1][i] = dagger(tl)
      elif i>num_central/2:
        hc[i][i+1] = tr
        hc[i+1][i] = dagger(tr)
      elif i==num_central/2:
        hc[i][i+1] = tc
        hc[i+1][i] = dagger(tc)
      else:
        raise ValueError("the central-block index fell outside the junction "
                "while assigning the hopping matrices")


  # central part is a linear interpolation of right and left
  elif interpolation=="linear": 
    for i in range(num_central):  # intra term of the central blocks
      r = float(i+1)/float(num_central+1)   # 
      hc[i][i] = er*r + el*(1.-r)  # mean interpolation
    for i in range(num_central-1): # interterm of the central blocks
      r = float(i+1)/float(num_central+1)   # 
      hc[i][i+1] = tr*r + tl*(1.-r)
      hc[i+1][i] = dagger(tr*r + tl*(1.-r))


  else:
    raise NotImplementedError("this interpolation mode between the two leads "
            "is not implemented")

  for i in range(num_central):  # intra term of the central blocks
    tcr[i][0] = csc_matrix(z) 
    tcl[i][0] = csc_matrix(z) 

  tcr[-1][0] = csc_matrix(h_right.inter) # hopping to the right lead
  tcl[0][0] = csc_matrix(dagger(h_left.inter)) # hopping to the left lead
  # create dense matrices
  if not block_diagonal:
    hc = bmat(hc).todense()
    tcr = bmat(tcr).todense() 
    tcl = bmat(tcl).todense()
    ht.block_diagonal = False
  # do not create dense matrices
  if block_diagonal:
    hc = hc   # this is a list !!!!!
    tcr = h_right.inter.copy()    # this is a matrix
    tcl = dagger(h_left.inter).copy()   # this is a matrix
    ht.block_diagonal = True
  # assign to the HTstructure
  ht.right_coupling = tcr
  ht.left_coupling = tcl
  ht.central_intra = hc
  # and modify the geometry
  ht.central_geometry.supercell(num_central) 
  ht.Hr = h_right.copy()
  ht.Hl = h_left.copy()
  return ht

HTstructure = Heterostructure

from .transporttk import dos
device_dos = dos.device_dos


def plot_central_dos(ht,energies=[0.0],num_rep=100,
                      mixing=0.7,eps=0.0001,green_guess=None,max_error=0.0001):
   """ Plots the density of states by using a 
    green function approach"""
   # get the dos
   dos = central_dos(ht,energies=energies,
             num_rep=num_rep,mixing=mixing,
             eps=eps,green_guess=green_guess,max_error=max_error)
   # plot the figure
   fig = py.figure() # create figure
   fig.set_facecolor("white") # face in white
   sp = fig.add_subplot(111) # create subplot
   sp.set_xlabel("Energy",size=20)
   sp.set_ylabel("Central DOS",size=20)
   sp.plot(energies,dos) # create the plot
   return fig




from .transporttk.landauer import landauer





def block2full(ht,sparse=False):
  """Convert a HTstructure with block diagonal Hamiltonian
  into the full form"""
  if not ht.block_diagonal: return ht # stop
  ho = ht.copy()
  ho.block_diagonal = False # set in false from now on
  nb = len(ht.central_intra) # number of blocks
  if nb>=2:
      lc = [csc_matrix(ht.central_intra[i][i].shape) for i in range(nb)]
      rc = [csc_matrix(ht.central_intra[i][i].shape) for i in range(nb)]
      lc[0] = csc_matrix(ht.left_coupling)
      rc[nb-1] = csc_matrix(ht.right_coupling)
  else: 
    raise NotImplementedError("block2full is only implemented for junctions "
            "with a block-diagonal central part")
  # convert the central to sparse form
  central = [[None for i in range(nb)] for j in range(nb)]
  for i in range(nb):
    for j in range(nb):
      if ht.central_intra[i][j] is None: continue
      else:
        central[i][j] = csc_matrix(ht.central_intra[i][j])
  from scipy.sparse import vstack
  if sparse:
    ho.left_coupling = vstack(lc)
    ho.right_coupling = vstack(rc)
    ho.central_intra = bmat(ht.central_intra) # as sparse matrix
  else:
    ho.left_coupling = vstack(lc).todense()
    ho.right_coupling = vstack(rc).todense()
    ho.central_intra = bmat(central).todense() # as dense matrix
  return ho








def create_leads_and_central_list(h_right,h_left,list_h_central,
        right_coupling = None,left_coupling = None,
        scale_right_coupling = 1.0,
        scale_left_coupling = 1.0,
        coupling=lambda i,j: 1.0):
    """ Creates an HTjunction by giving the hamiltonian
       of the leads and the list of the center """
    # check the hamiltonians
  #  h_right.check()
  #  h_left.check()
    # convert to the classical way
    h_right = h_right.get_no_multicell() # new objects, stored as Hr, Hl
    h_left = h_left.get_no_multicell()
    # the central Hamiltonians are only read below, so one that is already
    # in the non-multicell form is not copied: a 2D junction builds this at
    # every k, and the copies were most of the cost of a slice
    list_h_central = [h.get_no_multicell() if h.is_multicell else h
                      for h in list_h_central]
    # a central Hamiltonian bigger than the lead cell (a supercell) is cut
    # into slices of the lead cell, so the recursive sweep over the slices
    # costs L*n^3 where one dense block of the whole supercell costs (L*n)^3.
    # Explicit couplings to the leads are matrices of the size of the
    # central region, so with them the region stays one block, as before
    from .transporttk import slicing
    sliced = (right_coupling is None and left_coupling is None and
              slicing.needs_slicing(h_right,h_left,list_h_central))
    if len(list_h_central)==1 and not sliced: # only one central part
      ht = create_leads_and_central(h_right,h_left,list_h_central[0])
      # the couplings to the leads, as in the case of several cells below
      # (coupling only joins two central cells, so it plays no role here)
      if right_coupling is not None: ht.right_coupling = right_coupling
      if left_coupling is not None: ht.left_coupling = left_coupling
      ht.right_coupling = ht.right_coupling*scale_right_coupling
      ht.left_coupling = ht.left_coupling*scale_left_coupling
      return ht
    ht = HTstructure(h_right) # create HTstructure
    ht.Hr = h_right # store, already a copy from get_no_multicell
    ht.Hl = h_left # store
    # assign matrices of the leads
    ht.right_intra = h_right.intra.copy() 
    ht.right_inter = h_right.inter.copy()  
    ht.left_intra = h_left.intra.copy()  
    ht.left_inter = dagger(h_left.inter).copy() 
    # elecron hole stuff
    ht.has_eh = h_right.has_eh # if it has electron-hole
    ht.get_eh_sector = h_right.get_eh_sector # if it has electron-hole
    # create matrix of the central part and couplings to the leads
    from scipy.sparse import csc_matrix,bmat
    z = csc_matrix(h_right.intra*0.0j) # zero matrix
    num_central = len(list_h_central) # length of the central hamiltonian
    if sliced: # supercells, cut into slices of the lead cell
      hc = slicing.slice_central(h_right,h_left,list_h_central,
                                 coupling=coupling)
    else: # every central Hamiltonian has the dimension of the lead cell
      # create list of lists for the central part
      hc = [[None]*num_central for j in range(num_central)]
      # create elements of the central hamiltonian
      for i in range(num_central):  # intra term of the central blocks
        hc[i][i] = list_h_central[i].intra.copy()  # intra term of the iesim
      for i in range(num_central-1):  # intra term of the central blocks
        tr = list_h_central[i].inter + list_h_central[i+1].inter
        tr = tr/2.*coupling(i,i+1)   # mean value of the hoppings
        hc[i][i+1] = tr # inter term of the iesim
        hc[i+1][i] = dagger(tr) # inter term of the iesim

    # hoppings to the leads
    tcr = h_right.inter.copy()    # this is a matrix
    tcl = dagger(h_left.inter).copy()   # this is a matrix
    ht.block_diagonal = True
    # hoppings from the center to the leads
    if right_coupling is not None:
      ht.right_coupling = right_coupling*scale_right_coupling
    else:
      ht.right_coupling = h_right.inter*scale_right_coupling
    if left_coupling is not None:
      ht.left_coupling = left_coupling*scale_left_coupling
    else:
      ht.left_coupling = dagger(h_left.inter)*scale_left_coupling
  
    # assign central hamiltonian
    ht.central_intra = hc
#    # and modify the geometry of the central part
#    ht.central_geometry.supercell(num_central) 
#    # put if it si sparse
#    ht.is_sparse = list_h_central[0].is_sparse
    return ht


def eigenvalues(HT,numeig=10,effective=False,gf=None,full=False):
  """ Gets the lowest eigenvalues of the central part of the hamiltonian"""
  if not HT.block_diagonal:
    raise ValueError("the eigenvalues of the central part need a junction "
            "with a block-diagonal central Hamiltonian")
  # if effective hamiltonian, just calculate the eigenvalues
  if effective: # effective hamiltonian
    print("Calculating eigenvalues of effective hamiltonian...")
    if HT.heff is None:  #if hasn't been calculated so far
      effective_central_hamiltonian(HT,write=False)
    heff = HT.heff # store the list of list with central EFF ham
    import scipy.sparse.linalg as lg
    from .algebratk import krylov
    eig,eigvec = krylov.eigs(heff,numeig,sigma=0.0)
    return eig

  from scipy.sparse import csc_matrix,bmat
  import scipy.sparse.linalg as lg
  if not effective: # do not use the effective hamiltonian, only the central
    intra = HT.central_intra # store the list of list with central ham
  numb = len(intra) # number of central blocks
  intrasp = [[None for i in range(numb)] for j in range(numb)]
  # assign onsite and couplings in sparse form
  if not HT.is_sparse:
    for i in range(numb):
      intrasp[i][i] = csc_matrix(intra[i][i])
    for i in range(numb-1):
      intrasp[i][i+1] = csc_matrix(intra[i][i+1])
      intrasp[i+1][i] = csc_matrix(intra[i+1][i])
  if HT.is_sparse:
    for i in range(numb):
      intrasp[i][i] = intra[i][i]
    for i in range(numb-1):
      intrasp[i][i+1] = intra[i][i+1]
      intrasp[i+1][i] = intra[i+1][i]
  intrasp = bmat(intrasp) # create sparse matrix
  if effective:
    from .algebratk import krylov
    evals,evecs = krylov.eigs(intrasp,numeig,sigma=0.0)
  if not effective:
    if full:  # full diagonalization
      from scipy.linalg import eigvalsh
      evals = eigvalsh(intrasp.todense())
    else:
      from . import algebra
      evals = algebra.partial_eigh(intrasp,numeig,sigma=0.0,
              return_eigenvectors=False)
  return evals




def effective_central_hamiltonian(HT,energy=0.0,delta=0.0001,write=None):
   """ Plots the local density of states in the central part"""
   write = filewrite.resolve(write,False) # the call, else the global switch
   from .green import green_renormalization
   from .green import dyson
   # perform dyson calculation
   intra = HT.right_intra
   inter = HT.right_inter
#   gr = dyson(intra,inter,is_sparse=HT.is_sparse)
   ggg,gr = green_renormalization(intra,inter,energy=energy,delta=delta)
   HT.right_green = gr # save green function
   # left green function
   intra = HT.left_intra
   inter = HT.left_inter
#   gl = dyson(intra,inter,is_sparse=HT.is_sparse)
   ggg,gl = green_renormalization(intra,inter,energy=energy,delta=delta)
   HT.left_green = gl # save green function
   # save green functions
#   HT.write_green()
   # left selfenergy
   inter = HT.left_coupling
   selfl = inter@gl@dagger(inter) # left selfenergy
   # right selfenergy
   inter = HT.right_coupling
   selfr = inter@gr@dagger(inter) # right selfenergy
   # central green function
   intra = HT.central_intra
# dyson equation for the center     
   # full matrix
   if not HT.block_diagonal:
     heff = intra + selfl + selfr
     HT.heff = heff
     if write: # save hamiltonian if desired
       print("Saving effective hamiltonian in ",HT.file_heff)
       HT.write_heff()
   # reduced matrix
   if HT.block_diagonal:
     from copy import deepcopy
     heff = deepcopy(intra)
     heff[0][0] = intra[0][0] + selfl
     heff[-1][-1] = intra[-1][-1] + selfr
    # save the green function
     from scipy.sparse import csc_matrix,bmat
     numb = len(heff) # number of central blocks
     heffsp = [[None for i in range(numb)] for j in range(numb)]
     for i in range(numb):
       heffsp[i][i] = csc_matrix(heff[i][i])
     for i in range(numb-1):
       heffsp[i][i+1] = csc_matrix(heff[i][i+1])
       heffsp[i+1][i] = csc_matrix(heff[i+1][i])
     HT.heff = bmat(heffsp) # sparse effective Hamiltonian
     if write: # save hamiltonian
       print("Saving effective hamiltonian in ",HT.file_heff)
       HT.write_heff()
   return heff




def get_tmatrix(ht,energy=0.0,delta=None):
  """The transmission block s[0][1] of the S-matrix of an HTstructure,
  the amplitudes from the right lead into the left one, so Tr(t t^dag) is
  the conductance of a normal junction.

  `delta` defaults to the junction's own attribute, and used to be
  declared here and never forwarded, so it had no effect. It used to
  refuse a block-diagonal central part, which is what build gives for two
  or more central cells, although get_smatrix handles both forms."""
  smatrix = get_smatrix(ht,energy=energy,delta=delta)
  return smatrix[0][1]






def get_surface_green(HT,energy=0.0,delta=1e-5):
   """Calculate left and right greeen functions"""
   from .green import green_renormalization
   # right lead
   intra = HT.right_intra
   inter = HT.right_inter
   ggg,gr = green_renormalization(intra,inter,energy=energy,delta=delta)
#   HT.right_green = gr # save green function
   # left lead
   intra = HT.left_intra
   inter = HT.left_inter
   ggg,gl = green_renormalization(intra,inter,energy=energy,delta=delta)
   return (gl,gr)




def get_bulk_green(HT,energy=0.0,delta=0.0001):
   """Calculate left and right bulk green functions"""
   from .green import green_renormalization
   # right lead
   intra = HT.right_intra
   inter = HT.right_inter
   gr,gr2 = green_renormalization(intra,inter,energy=energy,delta=delta)
#   HT.right_green = gr # save green function
   # left lead
   intra = HT.left_intra
   inter = HT.left_inter
   gl,gl2 = green_renormalization(intra,inter,energy=energy,delta=delta)
   return (gl,gr)









def get_surface_selfenergies(HT,energy=0.0,delta=0.0001,pristine=False):
   """Calculate left and right selfenergies"""
   (gl,gr) = get_surface_green(HT,energy=energy,delta=delta)
   if pristine:
     inter = HT.left_inter
   else:
     inter = HT.left_coupling
   selfl = inter@gl@np.conjugate(inter).T # left selfenergy
   # right selfenergy
   if pristine:
     inter = HT.right_inter
   else:
     inter = HT.right_coupling
   selfr = inter@gr@np.conjugate(inter).T # right selfenergy
   return (selfl,selfr) # return selfenergies




from .transporttk.builder import build

from .transporttk.smatrix import get_smatrix

from .transporttk.localprobe import LocalProbe
