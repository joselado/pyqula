import numpy as np
from numba import jit
from ..spectrum import eigenvalues_kmesh
from .. import parallel
from .chiAB import frequencies_and_broadening

# routines to compute the dielectric response function solely from eigenvalues
# note that this will ignore form factors coming from
# wavefunctions!


def epsilonk(h,energies=None,nk=40,delta=None,
        verbose=True):
    """Compute the dielectric response function and the k-resolved DOS at
    each energy. Returns two arrays (nenergies,n1,n2), both on the mesh
    (i/n1,j/n2) of nk points per direction. By default there are 100 energies
    from -4 to 4 and delta is 0.002, in units of the largest hopping"""
    from ..check import require_hermitian
    require_hermitian(h,"the dielectric response function")
    energies,delta = frequencies_and_broadening(h,energies,delta,span=4.,
            width=2e-3)
    es = eigenvalues_kmesh(h,nk=nk) # get eigenvalues in a mesh
    fp = lambda omega: epsilonk_fs_2d(es,omega,delta,verbose=verbose)
    out = np.array(parallel.pcall(fp,energies)) # call in parallel
    return out[:,0],out[:,1]



def epsilonk_fs_2d(es,omega,delta,verbose=True):
    """Compute the response function in a 2d grid, es[i,j,n] the band
    energies on it. The response jumps when omega crosses a level, and at a
    level it is the mean of the values just below and just above it, so that
    the rounding of the energies does not put the states of one level on
    different sides"""
    if verbose: print("Doing",omega)
    tol = 1e-9*max(np.max(np.abs(es)),abs(omega)) # rounding of a level
    if np.any(np.abs(es-omega)<tol): omegas = [omega-tol,omega+tol]
    else: omegas = [omega]
    out = np.mean([epsilonk_2d_jit(es,o,delta,np.zeros(es.shape[:2]))
            for o in omegas],axis=0)
    fs = fermisurface_2d_jit(es,omega,delta,np.zeros(es.shape[:2]))
    return out,fs



@jit(nopython=True,cache=True)
def epsilonk_2d_jit(es,omega,delta,out):
    """Compute the response function in a 2d grid, out[ii,jj] the sum over
    the pairs of a state below omega at k+q and one above it at k, with
    q=(ii/nx,jj/ny)"""
    nx = es.shape[0] # nx
    ny = es.shape[1] # ny
    ne = es.shape[2] # number of energies
    for i in range(nx): # loop over kx
      for j in range(ny): # loop over ky
        for ii in range(nx): # loop over kx
          for jj in range(ny): # loop over ky
              o = 0.0 # initialize
              ei = es[(i+ii)%nx,(j+jj)%ny,:] # list of energies
              ej = es[i,j,:] # list of energies
              for ie in range(ne): # loop over energies
                for je in range(ne): # loop over energies
                    if ei[ie]<omega and ej[je]>omega:
                      o = delta/((ei[ie]-ej[je])**2+delta*delta) + o
              out[ii,jj] += o # add contribution
    return out # return output



@jit(nopython=True,cache=True)
def fermisurface_2d_jit(es,omega,delta,out):
    """Compute the response function in a 2d grid"""
    nx = es.shape[0] # nx
    ny = es.shape[1] # ny
    ne = es.shape[2] # number of energies
    for i in range(nx): # loop over kx
      for j in range(ny): # loop over ky
         o = 0.0 # initialize
         ei = es[i,j,:] # list of energies
         for ie in range(ne): # loop over energies
            o = delta/((ei[ie]-omega)**2+delta*delta) + o
         out[i,j] = o # add contribution
    return out # return output


