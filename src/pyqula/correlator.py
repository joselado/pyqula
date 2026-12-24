from __future__ import print_function
from . import filewrite
import scipy.linalg as lg
from .algebra import todense
from .algebratk.lapackeigh import lapack_eigh
import scipy.sparse.linalg as slg
from scipy.sparse import csc_matrix,eye
import numpy as np

def correlator0d(m,energies=np.linspace(-10.,10.,400),i=0,j=0,delta=0.07,
        write=None):
  """Green's function G^R_ij(E) = <i|(E + i delta - m)^-1|j> from a matrix
  inversion at each energy. Returns (E, Re G^R_ij, -Im G^R_ij), so that for
  i=j the third array is pi times the local DOS, the same pair that the
  Chebyshev expansion kpm.correlator0d returns. write=True also writes the
  three columns to CORRELATOR.OUT"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  iden = np.identity(m.shape[0],dtype=np.complex128)
  zs = np.zeros(energies.shape[0],dtype=np.complex128)
  for (ie,e) in zip(range(len(energies)),energies):
    m0 = lg.inv((e+1j*delta)*iden - m) # inverse
    zs[ie] = m0[i,j]
  if write:
    np.savetxt("CORRELATOR.OUT",np.array([energies,zs.real,-zs.imag]).T)
    print("Saved correlator in CORRELATOR.OUT")
  return (energies,zs.real,-zs.imag)



def gs_correlator(m,i=0,j=0):
    """Compute the integrated correlator using wavefunctions"""
    (es,vs) = lapack_eigh(todense(m)) # diagonalize
    vs = vs.transpose() # transpose matrix
    c = 0.0
    for (e,v) in zip(es,vs):
        if e<0.0:
            c += v[i]*np.conjugate(v[j])
    return c.real


def dm_ij_energy(m,ne=500,scale=10.,i=0,j=0,delta=0.07):
  """Energy-resolved density matrix between sites i and j from a matrix
  inversion at ne energies in [-scale,scale],

  pi<i|delta(E-m)|j> = (i/2)[G^R_ij(E) - G^A_ij(E)],

  with G^{R,A}_ij = <i|(E +- i delta - m)^-1|j>: the spectral part of the
  Green's function, each level broadened into a Lorentzian of half width
  delta, not the Green's function itself (for that, see correlator0d). For
  i=j it is pi times the local DOS. It is the quantity kpm.dm_ij_energy
  computes with a Chebyshev expansion. Returns (E, complex array)"""
  energies = np.linspace(-scale,scale,ne)
  iden = np.identity(m.shape[0],dtype=np.complex128)
  zs0 = np.zeros(energies.shape[0],dtype=np.complex128)
  zs1 = np.zeros(energies.shape[0],dtype=np.complex128)
  for (ie,e) in zip(range(len(energies)),energies):
    m0 = lg.inv((e+1j*delta)*iden - m) # inverse
    m1 = lg.inv((e-1j*delta)*iden - m) # inverse
    zs0[ie] = m0[i,j]
    zs1[ie] = m1[i,j]
  z = (zs1 - zs0)/2. # both contributions
  return (energies,-z*1j)






def gij(m,i=0,delta=0.01,e=0.0):
  """Calculate a single row of the Green function"""
  v0 = np.zeros(m.shape[0])
  v0[i] = 1.
  iden = eye(v0.shape[0]) # identity matrix
  g = iden*(e+1j*delta) - csc_matrix(m) # matrix to invert
#  print(type(g)) ; exit()
  (b,info) = slg.lgmres(g,v0) # solve the equation  
  go = (b*np.conjugate(b)).real
  return go



