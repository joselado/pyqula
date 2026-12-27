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
from .topologytk.green import scaled_energy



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
                    delta=None,refine_delta=1.0,operator=None,
                    full_bz=False, # periodic mesh of the zone
                    primal_mesh=False,
                    numw=None,verbose=False):
    """Calculates the Fermi surface of a 2d system at several energies,
    returning (energies,kpoints,weights) with weights of shape
    (nk*nk,len(energies)). The weight is the one of
    h.get_fermi_surface(), computed by fermisurfacetk.singlefs.

    full_bz: the periodic mesh of [0,nsuper) in reduced coordinates,
    without the endpoint, which is the same point as 0, so that a sum over
    it is one over the Brillouin zone, on every lattice. The momenta are
    returned in Cartesian coordinates with reciprocal=True, where the mesh
    is a parallelogram, and in the reduced ones otherwise. The default mesh
    is a map for a plot, over [-nsuper,nsuper] with both ends, a Cartesian
    square with reciprocal=True.

    delta: the broadening, by default 0.01 times the largest hopping.

    numw: None computes every state. With a number and no operator, only the
    numw states nearest to the middle of the energy window are computed at
    every kpoint, which is meant for a very large sparse Hamiltonian; see
    mode="lowest" of h.get_fermi_surface() for what it leaves out.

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
    from .kpointstk.kmesh import nk_per_direction
    (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
    if full_bz:
        kxs = np.linspace(0.,nsuper,n1,endpoint=False)  # generate kx
        kys = np.linspace(0.,nsuper,n2,endpoint=False)  # generate ky
    else:
        kxs = np.linspace(-nsuper,nsuper,n1,endpoint=True)  # generate kx
        kys = np.linspace(-nsuper,nsuper,n2,endpoint=True)  # generate ky
    # a square of Cartesian momenta is not a period of the reciprocal
    # lattice, so the mesh of the whole zone is always in reduced coordinates
    cartesian = reciprocal and not full_bz
    if cartesian: fR = h.geometry.get_k2K_generator() # get matrix
    else:  fR = lambda x: x # get identity
    if primal_mesh: # the mesh is in the primal cell's Brillouin zone
        from .unfolding import get_primal_mesh_map
        fR = get_primal_mesh_map(h.geometry,reciprocal=cartesian)
    # refine_delta is the refinement factor of the broadening, here
    # applied to the delta that is passed (singlefs applies it only to the
    # delta it picks automatically)
    if delta is None: delta = scaled_energy(h,1e-2)
    delta = delta/refine_delta # refine the broadening
    operator = h.get_operator(operator) # overwrite operator
    if numw is not None and operator is None: mode = "lowest"
    else: mode = "eigen" # every state
    rs = np.array(kgrid2d(kxs,kys)) # create the grid
    ks = np.array([fR(r) for r in rs]) # kpoints, change of basis applied
    kdos = fermi_weights(h,ks,energies,delta,operator=operator,mode=mode,
            num_waves=numw,verbose=verbose)
    if full_bz and reciprocal: # return the Cartesian momenta of the mesh
        from .kpointstk.mapping import get_k2K
        g = h.geometry.primal_geometry if primal_mesh else h.geometry
        rs = rs@np.linalg.inv(get_k2K(g)).T # K = R^-1@k
    return energies,rs,kdos


def multi_fermi_surface(h,nk=None,delta=None,write=None,
        output_folder="MULTIFERMISURFACE",**kwargs):
    """Compute several fermi surfaces, with a broadening delta that is by
    default 0.01 times the largest hopping"""
    if delta is None: delta = scaled_energy(h,1e-2)
    write = filewrite.resolve(write,True) # the call, else the global switch
    # the same rule as h.get_fermi_surface(), delta=6/nk times the hopping
    if nk is None: nk = max(2,int(round(scaled_energy(h,6.)/delta)))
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
    if write: fo.close()
    return out # return all fermi surfaces


