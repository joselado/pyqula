# library to deal with the spectral properties of the hamiltonian
from . import filewrite
from . import keywords
import numpy as np
import scipy.linalg as lg
import scipy.sparse.linalg as slg
import os
from .operators import operator2list
from . import parallel
from . import kpm
from . import timing
from . import algebra
from . import filesystem as fs



from numba import jit

@jit(nopython=True,cache=True)
def fermi_weight(es,freqs,delta=1e-2):
    """Return the weigth on the energy"""
    ws = np.zeros(len(freqs),dtype=float) # weights
    for ie in range(len(freqs)):
        freq = freqs[ie]
        w = np.sum(delta/((freq-es)**2+delta**2)) # weight
        ws[ie] = w # store
    return ws

@keywords.renamed_keywords(info='verbose')
def fermi_surface_generator(h,
                    energies=[0.0],nk=50,nsuper=1,reciprocal=True,
                    delta=1e-2,refine_delta=1.0,operator=None,
                    full_bz=False, # special flag for unfolding
                    primal_mesh=False,
                    numw=20,verbose=False):
    """Calculates the Fermi surface of a 2d system at several energies,
    returning (energies,kpoints,weights) with weights of shape
    (nk*nk,len(energies)). The weight is the one of
    h.get_fermi_surface(), computed by fermisurfacetk.singlefs.

    full_bz: the mesh covers [0,nsuper] instead of [-nsuper,nsuper].

    numw: for a sparse Hamiltonian without an operator, the number of
    states nearest to the middle of the energy window that are computed
    at every kpoint, which must cover the window.

    primal_mesh: draw the mesh in the Brillouin zone of the primal cell of
    a supercell built with store_primal=True, and compute every point at
    its image k_S = M@k_0 in the supercell (see
    unfolding.get_primal_mesh_map), which is what an unfolded Fermi
    surface of any supercell matrix M is computed on"""
    from .fermisurfacetk.singlefs import fermi_weights
    from .klist import kgrid2d
    energies = np.array(energies) # convert to array
    if h.dimensionality!=2: # continue if two dimensional
      raise ValueError("the Fermi surface is only defined for 2d Hamiltonians")
    if full_bz:
        kxs = np.linspace(0.,nsuper,nk,endpoint=True)  # generate kx
        kys = np.linspace(0.,nsuper,nk,endpoint=True)  # generate ky
    else:
        kxs = np.linspace(-nsuper,nsuper,nk,endpoint=True)  # generate kx
        kys = np.linspace(-nsuper,nsuper,nk,endpoint=True)  # generate ky
    if reciprocal: fR = h.geometry.get_k2K_generator() # get matrix
    else:  fR = lambda x: x # get identity
    if primal_mesh: # the mesh is in the primal cell's Brillouin zone
        from .unfolding import get_primal_mesh_map
        fR = get_primal_mesh_map(h.geometry,reciprocal=reciprocal)
    # refine_delta is the refinement factor of the broadening, here
    # applied to the delta that is passed (singlefs applies it only to the
    # delta it picks automatically)
    delta = delta/refine_delta # refine the broadening
    operator = h.get_operator(operator) # overwrite operator
    # a sparse Hamiltonian without an operator computes only the numw
    # states nearest to the energy window; any other case all of them
    if h.is_sparse and operator is None: mode = "lowest"
    else: mode = "eigen"
    rs = np.array(kgrid2d(kxs,kys)) # create the grid
    ks = np.array([fR(r) for r in rs]) # kpoints, change of basis applied
    kdos = fermi_weights(h,ks,energies,delta,operator=operator,mode=mode,
            num_waves=numw,verbose=verbose)
    return energies,rs,kdos


def multi_fermi_surface(h,nk=None,delta=1e-2,write=None,
        output_folder="MULTIFERMISURFACE",**kwargs):
    """Compute several fermi surfaces"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    # the same rule as h.get_fermi_surface(), delta=6/nk
    if nk is None: nk = max(2,int(round(6./delta)))
    energies,rs,kdos = fermi_surface_generator(h,nk=nk,delta=delta,**kwargs)
    if write: 
        fs.rmdir(output_folder) # remove folder
        fs.mkdir(output_folder) # create folder
        fo = open(output_folder+"/"+output_folder+".TXT","w")
    nki = rs.shape[0]
    out = np.zeros((len(energies),3,nki)) # create storage for the output
    for i in range(len(energies)): # loop over energies
        filename = output_folder+"_"+str(energies[i])+"_.OUT" # name
        name = output_folder+"/"+filename
        o = np.array([rs[:,0],rs[:,1],kdos[:,i]]) # output
        out[i,:,:] = o # store
        if write:  
            np.savetxt(name,o.T) # write in file
            fo.write(filename+"\n")
    if write: # if output is written
        name = output_folder+"/DOS.OUT" # inside the folder
        np.savetxt(name,np.array([energies,np.sum(kdos,axis=0)]).T)
        fo.close()
    return out # return all fermi surfaces


