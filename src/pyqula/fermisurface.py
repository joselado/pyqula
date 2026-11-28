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

arpack_tol = 1e-5
arpack_maxiter = 10000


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

@keywords.deprecated_keywords(info='verbose')
def fermi_surface_generator(h,
                    energies=[0.0],nk=50,nsuper=1,reciprocal=True,
                    delta=1e-2,refine_delta=1.0,operator=None,
                    full_bz=False, # special flag for unfolding
                    primal_mesh=False,
                    numw=20,verbose=False):
    """Calculates the Fermi surface of a 2d system.

    primal_mesh: draw the mesh in the Brillouin zone of the primal cell of
    a supercell built with store_primal=True, and compute every point at
    its image k_S = M@k_0 in the supercell (see
    unfolding.get_primal_mesh_map), which is what an unfolded Fermi
    surface of any supercell matrix M is computed on"""
    info = verbose # print the progress
    if h.is_sparse: mode = "sparse"
    else: mode = "full"
    energies = np.array(energies) # convert to array
    if h.dimensionality!=2: # continue if two dimensional
      raise ValueError("the Fermi surface is only defined for 2d Hamiltonians")
    hk_gen = h.get_hk_gen() # gets the function to generate h(k)
    if full_bz:
        kxs = np.linspace(0.,nsuper,nk,endpoint=True)  # generate kx
        kys = np.linspace(0.,nsuper,nk,endpoint=True)  # generate ky
    else:
        kxs = np.linspace(-nsuper,nsuper,nk,endpoint=True)  # generate kx
        kys = np.linspace(-nsuper,nsuper,nk,endpoint=True)  # generate ky
    iden = np.identity(h.intra.shape[0],dtype=np.complex128)
    kxout = []
    kyout = []
    if reciprocal: fR = h.geometry.get_k2K_generator() # get matrix
    else:  fR = lambda x: x # get identity
    if primal_mesh: # the mesh is in the primal cell's Brillouin zone
        from .unfolding import get_primal_mesh_map
        fR = get_primal_mesh_map(h.geometry,reciprocal=reciprocal)
    # setup a reasonable value for delta: refine_delta is the refinement
    # factor of the broadening, as it is in fermisurfacetk.singlefs (which
    # applies it only to the delta it picks automatically). It used to be
    # declared and never read, so asking for a 50 times sharper Fermi
    # surface returned the unrefined one
    delta = delta/refine_delta # refine the broadening
    #### function to calculate the weight ###
    operator = h.get_operator(operator) # overwrite operator
    def get_weight(hk,k=None):
        if operator is None:
            if mode=='full': es = algebra.eigvalsh(hk) # get eigenvalues
            elif mode=='sparse': es = algebra.smalleig(hk,numw=numw)
            # maybe this should be vectorized
            ws = fermi_weight(es,energies,delta=delta)
#            ws = [np.sum(delta/((e-es)**2+delta**2)) for e in energies] # weights
            return np.array(ws) # return weights
        else:
            # get_dos returns a DOS, with the 1/pi of the Lorentzian, while
            # fermi_weight above has none; without undoing it an operator
            # (the unfolding one, for instance) scaled the map by 1/pi
            tmp,ds = h.get_dos(ks=[k],operator=operator,write=False,
                          energies=energies,delta=delta)
            return np.pi*np.array(ds) # return weight
  ##############################################
    ts = timing.Testimator()
    # setup the operator
    from .klist import kgrid2d
    rs = kgrid2d(kxs,kys) # create the grid
#    rs = [] # empty list
#    for x in kxs:
#      for y in kys:
#        rs.append([x,y,0.]) # store
    def getf(r): # function to compute FS
        k = fR(r) # get the reciprocal space vector
        hk = hk_gen(k) # get hamiltonian
        return get_weight(hk,k=k) # get the array with the weights
    rs = np.array(rs) # transform into array
    from . import parallel
    kxout = rs[:,0] # x coordinate
    kyout = rs[:,1] # y coordinate
    kdos = np.zeros((len(rs),len(energies))) # initialize
    if mode=='full' and operator is None:
        # batched, numba-parallel path -- no interprocess dispatch
        from .htk.eigenvectors import peigvalsh_bloch
        ks = np.array([fR(r) for r in rs]) # kpoints, change of basis applied
        batch_size = 64
        for i0 in range(0,len(rs),batch_size): # loop over batches of kpoints
            kbatch = ks[i0:i0+batch_size]
            es_batch = peigvalsh_bloch(hk_gen,kbatch) # diagonalize the whole batch in parallel
            for ii in range(len(kbatch)):
                kdos[i0+ii,:] = fermi_weight(es_batch[ii],energies,delta=delta)
    elif parallel.cores==1: # serial execution
        for ir in range(len(rs)): # loop
          if info: print("Doing",rs[ir])
          kdos[ir,:] = getf(rs[ir]) # store in the list
    else: # parallel execution
        kdos = parallel.pcall(getf,rs) # compute all
    kdos = np.array(kdos) # transform into an array
    return energies,rs,kdos


def multi_fermi_surface(h,nk=None,delta=1e-2,write=None,
        output_folder="MULTIFERMISURFACE",**kwargs):
    """Compute several fermi surfaces"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if nk is None: nk = int(10./delta)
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
        name = output_folder+"/DOS.OUT"
        name = "DOS.OUT"
        np.savetxt(name,np.array([energies,np.sum(kdos,axis=0)]).T)
        fo.close()
    return out # return all fermi surfaces


