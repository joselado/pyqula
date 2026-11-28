from .. import filewrite
from .. import keywords
from .oldnames import mean_field_names
import os
import numpy as np
from .. import algebra
from ..scftypes import scfclass
from ..scftypes import get_fermi_energy
from ..scftypes import get_occupied_states
from scipy.sparse import csc_matrix
import time
from ..scftypes import directional_mean_field
from .. import limits
from .. import inout
from .. import filesystem as fs
from ..check import require_spin


mf_file = "MF.pkl" # mean field file

@keywords.deprecated_keywords(silent=keywords.silent_alias)
@mean_field_names
def hubbardscf(h,g=1.0,nkp = 100,filling=0.5,mag=None,mix=0.9,
                  tol=1e-05,verbose=True,mf=None,
                  T=None,collinear=False,fermi_shift=0.0,
                  maxiter=1000,save=False,nk=None,U=None,write=None):
  """ Solve a selfconsistent Hubbard mean field"""
  silent = not verbose # print the progress if verbose
  maxerror = tol # the convergence threshold of the loop
  write = filewrite.resolve(write,True) # the call, else the global switch
  # alternative input variables
  if nk is not None: nkp = nk
  if U is not None: g = U
  #############################
  mix = 1. - mix
  U = g # redefine
  require_spin(h,"the Hubbard mean field (or use hubbardscf_spinless)")
  fs.rmfile("STOP") # remove stop file
  from scipy.linalg import eigh
  nat = h.intra.shape[0]//2 # number of atoms
  htmp = h.copy()  # copy hamiltonian
  htmp = htmp.get_dense() # turn into a dense Hamiltonian
  # generate the necessary list of correlators
  if mf is None: # generate initial mean field
    try:  
        old_mf = inout.load(mf_file) # load the file
        print("Mean field read from file")
    except: # generate mean field
      if mag is None: mag = np.random.random((nat,3))
# get mean field matrix
      old_mf = selective_U_matrix(U,directional_mean_field(mag))
  else: old_mf = mf # use guess
  # get the pairs for the correlators
  ndim = h.intra.shape[0] # dimension
  totkp = nkp**(h.dimensionality) # total number of kpoints
  # the energy and error of every iteration, or nowhere with write=False
  file_etot = open("SCF_ENERGY.OUT" if write else os.devnull,"w")
  file_error = open("SCF_ERROR.OUT" if write else os.devnull,"w")
  ite = 0 # iteration counter
  scf = scfclass(h) # create scf class
  while True: # infinite loop
    ite += 1 # increase counter
    htmp.intra = h.intra + old_mf # add mean field 
    t1 = time.time()
# get eigenvectors
    eigvals,eigvecs,kvectors = htmp.get_eigenvectors(nk=nkp,kpoints=True)
    eigvecs = np.conjugate(eigvecs)
# fermi energy
    t2 = time.time()
    fermi = get_fermi_energy(eigvals,filling,fermi_shift=fermi_shift)
# occupied states
    eoccs,voccs,koccs = get_occupied_states(eigvals,eigvecs,kvectors,fermi,
            smearing=T)
# mean field
    mf,edc,charge,mag = magnetic_mean_field(voccs,U,collinear=collinear,
                                totkp=totkp)
    t3 = time.time()
    error = np.max(np.abs(old_mf-mf)) # absolute difference
    # total energy
    print("DC energy",edc)
    print("Occupied energies",np.sum(eoccs)/totkp)
    etot = np.sum(eoccs)/totkp + edc  # eigenvalues and double counting
    file_etot.write(str(ite)+"    "+str(etot)+"\n") # write energy in file
    file_error.write(str(ite)+"    "+str(error)+"\n") # write energy in file
    file_etot.flush()
    file_error.flush()
    totcharge = np.sum(charge).real # total charge
    avcharge = totcharge/nat # average charge
    if write: htmp.write_magnetization() # write in a file
    if save: inout.save(mf,mf_file) # save the mean field
    ######
    if not silent:
      print("Times in diagonalization",t2-t1)
      print("Times in new mean field",t3-t2)
      print("\n")
      print("Iteration number =",ite)
      print("Error in SCF =",error)
      print("Fermi energy =",fermi)
      print("Total energy =",etot)
      print("Total charge =",totcharge)
      mx = htmp.extract(name="mx")
      my = htmp.extract(name="my")
      mz = htmp.extract(name="mz")
      print("Mag =",np.sum(mx),np.sum(my),np.sum(mz))
      print("Abs mag =",np.sum(np.abs(mx)),np.sum(np.abs(my)),np.sum(np.abs(mz)))
      print("Average charge =",avcharge)
    old_mf = old_mf*mix + mf*(1.-mix) # mixing
    if error<maxerror or os.path.exists("STOP"): # if converged break
      break
    if ite>=maxiter: break # if too many iterations
  file_etot.close() # close file
  file_error.close() # close file
  # output result
  class scftmp(): pass # create an empty class
  scf = scftmp() # empty class
  scf.hamiltonian = htmp.copy() # copy Hamiltonian
  scf.hamiltonian.intra -= fermi*np.identity(ndim) # shift Fermi energy
  scf.total_energy = etot # store total energy
  scf.mf = mf # store mean field matrix
  scf.magnetization = mag # store magnetization
  if write: scf.hamiltonian.write_magnetization() # write magnetization into a file
  return scf # return mean field




def selective_U_matrix(Us,m):
  """Return a mean field matrix, using a different U for each atom"""
  try: Us[0] # try to get an index
  except: return Us*m # return
  if len(Us)!=len(m)//2:
    raise ValueError("a site-dependent U needs one value per site")
  mout = m.copy()
  fac = np.array(np.identity(len(Us)*2),dtype=np.complex128)
  for i in range(len(Us)):
    fac[2*i,2*i] = Us[i]
    fac[2*i+1,2*i+1] = Us[i]
  return m@fac # return matrix



def selective_U_vector(Us,m):
  """Return a mean field matrix, using a different U for each atom"""
  try:
    Us[0] # try to get an index
    return np.array(Us)*m
  except: return Us*m # return






def magnetic_mean_field(wf,U,collinear=False,totkp=1):
  """Return the mean field matrix"""
  (vdup,vddn,vxc,ndn,nup,xc) = get_udxc(wf,totkp=totkp) # density and XC
  if collinear: mf = ndn + nup
  else: mf = ndn + nup - xc - algebra.dagger(xc)
  mf = selective_U_matrix(U,mf.todense()) # new intramatrix mean field
  edc = -np.sum(selective_U_vector(U,vdup*vddn)).real
  edc += np.sum(selective_U_vector(U,vxc*np.conjugate(vxc))).real
  charge = (vdup+vddn).real # total charge
  mag = np.array([vxc.real,vxc.imag,(vdup-vddn)/2.]).transpose().real
  return mf,edc,charge,mag # return mean field and double counting energy











def spinless_mean_field(wf,U,collinear=False,totkp=1):
  """Return the mean field matrix"""
  raise NotImplementedError("spinless_mean_field is not implemented; use "
          "hubbardscf_spinless instead")



@keywords.deprecated_keywords(silent=keywords.silent_alias)
@mean_field_names
def hubbardscf_spinless(h,g=1.0,nkp = 100,filling=0.5,mag=None,mix=0.9,
                  tol=1e-05,verbose=True,mf=None,
                  smearing=None,collinear=False,fermi_shift=0.0,write=None):
  """ Solve a selfconsistent Hubbard mean field"""
  silent = not verbose # print the progress if verbose
  maxerror = tol # the convergence threshold of the loop
  write = filewrite.resolve(write,True) # the call, else the global switch
  mix = 1. - mix
  U = g # redefine
  if h.has_spin: # only for spinless systems
    raise ValueError("the spinless Hubbard mean field needs a spinless "
            "Hamiltonian, use hubbardscf instead")
  fs.rmfile("STOP") # remove stop file
  from scipy.linalg import eigh
  nat = h.intra.shape[0] # number of atoms
  htmp = h.copy()  # copy hamiltonian
  # generalate the necessary list of correlators
  if mf is None: # generate initial mean field
    mf = np.random.random(h.intra.shape) # random matrix
  else: old_mf = mf # use guess
  # get the pairs for the correlators
  ndim = h.intra.shape[0] # dimension
  totkp = nkp**(h.dimensionality) # total number of kpoints
  # the energy and error of every iteration, or nowhere with write=False
  file_etot = open("SCF_ENERGY.OUT" if write else os.devnull,"w")
  file_error = open("SCF_ERROR.OUT" if write else os.devnull,"w")
  ite = 0 # iteration counter
  scf = scfclass(h) # create scf class
  while True: # infinite loop
    ite += 1 # increase counter
    htmp.intra = h.intra + old_mf # add mean field 
    t1 = time.time()
# get eigenvectors
    eigvals,eigvecs,kvectors = htmp.get_eigenvectors(nk=nkp,kpoints=True)
    eigvecs = np.conjugate(eigvecs)
# fermi energy
    t2 = time.time()
    fermi = get_fermi_energy(eigvals,filling,fermi_shift=fermi_shift)
# occupied states
    eoccs,voccs,koccs = get_occupied_states(eigvals,eigvecs,kvectors,fermi)
# spinless mean field
    mf,edc,charge = spinless_mean_field(voccs,U,totkp=totkp)
    t3 = time.time()
    print("Times in diagonalization",t2-t1)
    print("Times in new mean field",t3-t2)
    error = np.max(np.abs(old_mf-mf)) # absolute difference
    # total energy
    etot = np.sum(eoccs)/totkp + edc  # eigenvalues and double counting
    file_etot.write(str(ite)+"    "+str(etot)+"\n") # write energy in file
    file_error.write(str(ite)+"    "+str(error)+"\n") # write energy in file
    totcharge = np.sum(charge).real # total charge
    avcharge = totcharge/nat # average charge
    ######
    if not silent:
      print("\n")
      print("Iteration number =",ite)
      print("Error in SCF =",error)
      print("Fermi energy =",fermi)
      print("Total energy =",etot)
      print("Total charge =",totcharge)
      print("Average charge =",avcharge)
    old_mf = old_mf*mix + mf*(1.-mix) # mixing
    if error<maxerror or os.path.exists("STOP"): # if converged break
      break
    if ite>maxiter: break # if too many iterations
  file_etot.close() # close file
  file_error.close() # close file
  # output result
  class scfclass(): pass # create an empty class
  scf = scftmp() # empty class
  scf.hamiltonian = htmp.copy() # copy Hamiltonian
  scf.hamiltonian.intra -= fermi*np.identity(ndim) # shift Fermi energy
  scf.total_energy = etot # store total energy
  scf.mf = mf # store mean field matrix
  scf.magnetization = mag
  if write: scf.hamiltonian.write_magnetization() # write magnetization into a file
