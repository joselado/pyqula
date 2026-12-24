from .. import filewrite
import numpy as np
from numba import jit
import os
from .. import filesystem as fs
from numba import jit


@jit(nopython=True,cache=True)
def jit_get_orbital(r0,rs,ratomic): 
    """Atomic orbital"""
    dr = rs-r0
    dr2 = np.sum(dr*dr,axis=1) # sum
    return np.exp(-np.sqrt(dr2)/ratomic)


def ldos_generator(h,**kwargs):
    return profile_generator(h,mode="LDOS",**kwargs)


def profile_generator(h,delta=0.05,nrep=1,nk=20,dl=None,mode="LDOS",
        ratomic=1.5,dr=0.2,num_bands=None,energies=(0.,),
        deltax=None, deltay=None,operator=None):
    """Compute the LDOS at different eenrgies, and add an envelop atomic
    orbital. With num_bands and a sparse Hamiltonian only about that many
    states nearest to the middle of energies are computed at each k-point,
    and every state closer than 10 delta to one of them, as in
    ldos.multi_ldos_tb.

    With an operator A a state Psi(r) = sum_n Psi(n) phi(r-r_n) counts with
    Re Psi^*(r) (A Psi)(r), summed over the components of its spinor, the
    local matrix element of ldos.get_ldos on a point of the grid in the place
    of a site. The operator acts on the amplitudes Psi(n), and the
    normalization of each state is the one of its |Psi(r)|^2."""
    if num_bands is not None and mode=="density":
        raise ValueError("the density sums every state below the energy, so "
                "it does not accept num_bands, got "+str(num_bands))
    if h.is_sparse and num_bands is not None: # a few states per k-point
        e0 = (np.min(energies)+np.max(energies))/2. # middle of the window
        reach = (np.max(energies)-np.min(energies))/2. + 10*delta
        evals,vs,ks = h.get_eigenvectors(nk=nk,kpoints=True,
                numw=num_bands,energy=e0,reach=reach)
    else: # every state
        evals,vs,ks = h.get_dense().get_eigenvectors(nk=nk,kpoints=True)
    if dl is None: 
        if h.dimensionality==0: nrepdl = int(ratomic*10)
        dl = h.geometry.neighbor_directions(nrep+int(ratomic*10)) # directions of the neighbors
    def get_orbital(r0,r):
        return jit_get_orbital(r0,r,ratomic)
    # generate a dictionary with all the real space local orbitals
    ##########################################################
    lodict = dict() # dictionary for the local orbitals
    # get the grids
    if deltax is None: deltax=ratomic
    if deltay is None: deltay=ratomic
    x,y = get_grids(h.geometry,nrep=nrep,dr=dr,
            deltax=deltax,deltay=deltay)
    r = np.zeros((len(x),3)) ; r[:,0] = x ; r[:,1] = y
    # now chack which centers to accept
    xmin,xmax = np.min(x),np.max(x)
    ymin,ymax = np.min(y),np.max(y)
    def accept_center(r):
        """Check if this center is close enough"""
        fac = 10
        if r[0]-xmin<-(fac*ratomic): return False # too left
        if r[0]-xmax>(fac*ratomic): return False # too right
        if r[1]-ymin<-(fac*ratomic): return False # too down
        if r[1]-ymax>(fac*ratomic): return False # too right
        return True
    for d in dl: # loop over directions
          rrep = h.geometry.replicas(d=d) # replicas in this direction
          for i in range(len(rrep)): # loop over the atoms
              r0 = rrep[i] # get this center
              if not accept_center(r0): continue # skip this iteration
              lodict[(tuple(d),i)] = get_orbital(r0,r) # store
    ##########################################################
    # now compute the real-space wavefunctions including the Bloch phase
    # one array of site amplitudes per component of the spinor that counts:
    # the spin, and the electron and hole ones of a Nambu Hamiltonian, of
    # which the density of electrons takes the two electron ones
    vs = np.array(vs,dtype=np.complex128) # (nwf,norb)
    ncomp = vs.shape[1]//len(h.geometry.r) # components per site
    kept = 2 if h.has_eh and mode=="density" else ncomp
    if operator is not None: # the states with the operator applied to them
        operator = h.get_operator(operator)
        if not operator.linear: vs = fixed_basis(operator,evals,vs,ks)
        ws = np.array([np.asarray(operator(v,k=k)).reshape(-1)
                for (v,k) in zip(vs,ks)])
    channels = [vs[:,c::ncomp] for c in range(kept)]
    ds = get_real_space_density_batch(lodict,h.geometry,channels,
                              ks) # (nwf,ngrid) array
    scale = scale_per_state(ds,channels,x,y,h.geometry,nrep) # weight of each state
    if operator is not None:
        ds = get_real_space_density_batch(lodict,h.geometry,channels,ks,
                others=[ws[:,c::ncomp] for c in range(kept)])
    ds = ds*scale[:,None]
    from ..klist import kmesh
    nkp = len(kmesh(h.dimensionality,nk=nk)) # kpoints the mesh has
    if mode=="LDOS": # LDOS mode
      def f(e): return ldos_at_energy(evals,ds,e,delta,nkp) # compute the LDOS
    elif mode=="density": # LDOS mode
      def f(e): return density_at_energy(evals,ds,e,delta,nkp) # compute the LDOS
    else:
        raise ValueError("unknown mode; the atomic LDOS accepts 'LDOS' and "
                "'density'")
    return f,evals,x,y,nkp # return generator


def fixed_basis(operator,evals,vs,ks):
    """The states vs (rows) of the k-points ks, with every degenerate level
    in the basis that a non-linear operator fixes, see
    operatortk.degenerate"""
    from ..operatortk import degenerate
    vs = np.array(vs)
    starts = [0]+[i for i in range(1,len(ks)) if np.any(ks[i]!=ks[i-1])]
    for (i,j) in zip(starts,starts[1:]+[len(ks)]): # one k-point at a time
        vs[i:j] = degenerate.resolve([operator],evals[i:j],vs[i:j].T,k=ks[i]).T
    return vs


def get_ldos(h,e=0.0,delta=0.05,write=None,**kwargs):
    """Compute a single LDOS"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    ldos_gen,evals,x,y,nkp = ldos_generator(h,energies=[e],delta=delta,**kwargs) 
    out = ldos_gen(e) # compute the LDOS
    if write: np.savetxt("LDOS.OUT",np.array([x,y,out]).T) # save
    return x,y,out


def get_density(h,e=0.0,delta=1e-3,write=None,**kwargs):
    """Compute a single LDOS"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    ldos_gen,evals,x,y,nkp = profile_generator(h,delta=delta,
                               mode="density",**kwargs)
    out = ldos_gen(e) # compute the LDOS
    if write: np.savetxt("DENSITY.OUT",np.array([x,y,out]).T) # save
    return x,y,out




def multi_ldos(h,energies=np.linspace(-2.0,2.0,100),delta=0.05,write=None,**kwargs):
    """Compute the LDOS at different eenrgies, and add an envelop atomic
    orbital"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    ldos_gen,evals,x,y,nkp = ldos_generator(h,energies=energies,delta=delta,
            **kwargs) # get the generator
    # now compute all the LDOS
    outs = np.array([ldos_gen(e) for e in energies]) # one map per energy
    if write:
        fs.rmdir("MULTILDOS")
        fs.mkdir("MULTILDOS")
        fo = open("MULTILDOS/MULTILDOS.TXT","w") # files with the names
        for (e,out) in zip(energies,outs): # loop over energies
            name0 = "LDOS_"+str(e)+"_.OUT" # name of the output
            name = "MULTILDOS/" + name0
            np.savetxt(name,np.array([x,y,out]).T) # save
            fo.write(name0+"\n") # name of the file
        fo.close()
        from ..dos import calculate_dos,write_dos
        es2 = np.linspace(min(energies),max(energies),len(energies)*10)
        # same normalization as the maps above, and as dos.dos_kmesh: 1/pi
        # for the Lorentzian and 1/nkp for the average over the Brillouin zone
        ys = calculate_dos(evals,es2,delta,w=None)/(np.pi*nkp) # compute DOS
        write_dos(es2,ys,output_file="MULTILDOS/DOS.OUT")
    return x,y,np.array(energies),outs



def get_real_space_density_batch(lodict,g,channels,ks,others=None):
    """Compute the real-space density for all the wavefunctions at once, or
    with others, the amplitudes of a second set of them, Re Psi^*(r) Phi(r).

    channels: the (nwf,nsites) amplitudes of the wavefunctions, one array
    per spin or electron-hole component, whose densities are summed.

    Every eigenvector is expanded in the same fixed set of atomic orbitals
    (one row of ``orbs`` per (direction,site) key), so the whole batch of
    wavefunctions can be projected with a single dense matrix product
    (BLAS ``zgemm``) instead of one Python/numba call per wavefunction. The
    Bloch phase for a given k-point is also cached, since many wavefunctions
    (all the bands at the same k) share it."""
    orbs = np.array([lodict[key] for key in lodict]) # (nentries,ngrid)
    inds = np.array([key[1] for key in lodict],dtype=int) # (nentries,)
    dirs = [key[0] for key in lodict]
    phis_cache = dict() # cache the Bloch phases, shared across bands at a k
    phis = np.empty((len(ks),len(dirs)),dtype=np.complex128)
    for i,k in enumerate(ks):
        key = tuple(k)
        cached = phis_cache.get(key)
        if cached is None:
            cached = np.array([g.bloch_phase(d,k) for d in dirs])
            phis_cache[key] = cached
        phis[i] = cached
    def project(w):
        """Coefficients of each wavefunction in the fixed orbital basis"""
        c = w[:,inds]*phis # (nwf,nentries)
        return c@orbs # (nwf,ngrid) single dense matrix product
    def density(i): # of one component
        psi = project(channels[i])
        phi = psi if others is None else project(others[i])
        return (phi*np.conjugate(psi)).real
    return sum(density(i) for i in range(len(channels)))




def grid_cell_area(x,y):
    """Area of one cell of the rectangular grid returned by get_grids"""
    xs = np.unique(x) ; ys = np.unique(y)
    if len(xs)<2 or len(ys)<2:
        raise ValueError("the real-space grid of the atomic LDOS needs at "
                "least two points in each direction; lower dr")
    return (xs[1]-xs[0])*(ys[1]-ys[0])


def scale_per_state(ds,channels,x,y,g,nrep):
    """The factor that normalizes the real-space density of every eigenstate
    on the grid.

    The atomic orbitals are not normalized and the orbitals of neighboring
    sites overlap, so |Psi(r)|^2 carries the cross terms between them and a
    bonding state integrates to much more than an antibonding one. Each row
    of ds is rescaled so that its integral over the grid (sum times the
    area of a grid cell) is the weight the state has in the tight-binding
    map, |v|^2 per unit cell summed over the channels, times the number of
    unit cells the grid
    covers. The shape of each state is unchanged, and the maps at
    different energies have the same normalization as projection="TB"."""
    area = grid_cell_area(x,y) # area of one cell of the grid
    ncells = len(g.multireplicas(nrep-1))/len(g.r) # unit cells on the grid
    # target weights
    weights = sum(np.sum(np.abs(w)**2,axis=1) for w in channels)*ncells
    integrals = np.sum(ds,axis=1)*area # integral of each state on the grid
    scale = np.zeros(len(integrals))
    nonzero = integrals>0.
    scale[nonzero] = weights[nonzero]/integrals[nonzero]
    return scale


def get_grids(g,nrep=1,dr=0.1,deltax=1.0,deltay=1.0):
    """Return the grids to plot the real space wavefunctions"""
    r = g.multireplicas(nrep-1) # get all the position
    xmin = np.min(r[:,0])
    xmax = np.max(r[:,0])
    ymin = np.min(r[:,1])
    ymax = np.max(r[:,1])
    nx = int((xmax-xmin+2*deltax)/dr) # number of x points
    ny = int((ymax-ymin+2*deltay)/dr) # number of y points
    xp = np.linspace(xmin-deltax,xmax+deltax,nx) # generate the points
    yp = np.linspace(ymin-deltay,ymax+deltay,ny) # generate the points
    gridx = np.zeros(nx*ny)
    gridy = np.zeros(nx*ny)
    gridx,gridy = get_grids_jit(xp,yp,gridx,gridy)
    return gridx,gridy # return the grids

@jit(nopython=True,cache=True)
def get_grids_jit(x,y,gridx,gridy):
    nx = len(x)
    ny = len(y)
    k = 0
    for i in range(nx):
      for j in range(ny):
          gridx[k] = x[i]
          gridy[k] = y[j]
          k += 1
    return gridx,gridy

def ldos_at_energy(evals,ds,e,delta,nkp):
    """Compute the different local density of states at each energy"""
    de2 = (evals-e)**2 # difference in energy
    out = np.sum(ds.T*delta/(de2+delta**2),axis=1)
    return out/(np.pi*nkp) # normalize the Lorentzian and the kpoints

def density_at_energy(evals,ds,e,delta,nkp):
    """Compute the density at this energy"""
    de = evals-e # difference in energy
    w = (1. - np.tanh(de/delta))/2. # weight
    out = np.sum(ds.T*w,axis=1) # output
    # an occupation, so only the average over the Brillouin zone here
    return out/nkp # return that density


