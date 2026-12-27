from .. import filewrite
import numpy as np
from numba import jit
from .. import filesystem as fs
from . import atomicorbitals

# the default width of the maps in each dimensionality, in units of the
# largest hopping, see mesh_and_width
_MESH_WIDTH = {1:0.25,2:0.25,3:0.5}


def ldos_generator(h,**kwargs):
    return profile_generator(h,mode="LDOS",**kwargs)


def profile_generator(h,delta,nrep=1,nk=20,mode="LDOS",
        ratomic=1.5,dr=0.2,num_bands=None,energies=(0.,),
        deltax=None, deltay=None,operator=None):
    """Compute the LDOS at different energies with an atomic orbital of radius
    ratomic on each site, on a grid of the plane z=0. With num_bands and a
    sparse Hamiltonian only about that many states nearest to the middle of
    energies are computed at each k-point, and every state closer than 10
    delta to one of them, as in ldos.multi_ldos_tb.

    nrep, dr, deltax and deltay only choose the points that are drawn: nrep
    the unit cells, dr the step of the grid and deltax, deltay the margin
    around the outermost sites. The value at a point does not depend on
    them, since each state is normalized over one unit cell, or over the
    whole space in 0d (atomicorbitals.normalize_levels).

    When every site is in the plane z=0 the normalization is over that plane,
    and the integral of a map over one unit cell is the DOS of the
    tight-binding model, the sum of the map of projection="TB" over the sites
    of the cell. With sites out of the plane, and in 3d, each state is
    normalized over the volume and the map is a cut of that density: an
    isolated orbital at the height z is fainter by exp(-2|z|/ratomic), a state
    of a layer that changes fast in the plane decays faster, and the integral
    of the map is not the DOS. The scale is fixed by an isolated orbital in the plane, which
    has the same map in both cases. The one of a layer changes when it goes
    from flat to slightly buckled, by the factor between the overlaps in
    the plane and in the volume: for the honeycomb lattice with
    ratomic=1.5 it is about 1 at the bonding edge of the band and 3.5 at the
    antibonding one.

    With an operator the map is Re Psi^*(r) (A Psi)(r), and the
    normalization of each state is the one of its |Psi(r)|^2.

    For N sites in the cell, a k-point costs N times the states times the
    points drawn. The normalization adds the pairs of sites closer than
    40 ratomic"""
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
    # get the grids
    if deltax is None: deltax=ratomic
    if deltay is None: deltay=ratomic
    x,y = get_grids(h.geometry,nrep=nrep,dr=dr,
            deltax=deltax,deltay=deltay)
    r = np.zeros((len(x),3)) ; r[:,0] = x ; r[:,1] = y
    # one array of site amplitudes per component of the spinor that counts:
    # the spin, and the electron and hole ones of a Nambu Hamiltonian, of
    # which the density of electrons takes the two electron ones
    vs = np.array(vs,dtype=np.complex128) # (nwf,norb)
    ncomp = vs.shape[1]//len(h.geometry.r) # components per site
    kept = 2 if h.has_eh and mode=="density" else ncomp
    def get_channels(ws): return [ws[:,c::ncomp] for c in range(kept)]
    ws = None
    from ..topologytk.green import scaled_energy
    scale = scaled_energy(h,1.) # of the degenerate levels
    if operator is not None: # the states with the operator applied to them
        operator = h.get_operator(operator)
        if not operator.linear: vs = fixed_basis(operator,evals,vs,ks,scale)
        ws = np.array([np.asarray(operator(v,k=k)).reshape(-1)
                for (v,k) in zip(vs,ks)],dtype=np.complex128)
    for (l,C) in atomicorbitals.normalize_levels(h.geometry,ratomic,
            get_channels(vs),evals,ks,scale=scale):
        vs[l] = C@vs[l]
        if ws is not None: ws[l] = C@ws[l]
    ds = atomicorbitals.real_space_density(h.geometry,r,ratomic,
            get_channels(vs),ks,
            others=None if ws is None else get_channels(ws)) # (nwf,ngrid)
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


def fixed_basis(operator,evals,vs,ks,scale):
    """The states vs (rows) of the k-points ks, with every degenerate level
    in the basis that a non-linear operator fixes, with scale the energy
    scale of the Hamiltonian, see
    operatortk.degenerate"""
    from ..operatortk import degenerate
    vs = np.array(vs)
    for b in atomicorbitals.kpoint_blocks(ks): # one k-point at a time
        vs[b] = degenerate.resolve([operator],evals[b],vs[b].T,
                k=ks[b.start],scale=scale).T
    return vs


def mesh_and_width(h,nk=None,delta=None):
    """The k-mesh and the Lorentzian width of the atomic maps, as (nk,delta).

    Without nk the mesh is the one that resolves the width 0.25 times the
    largest hopping, and 0.5 times in 3d, from the hoppings and the shape of
    the cell (kpointstk.broadening), and delta is by default this width. It is
    larger than the one of h.get_ldos(), since every state is drawn on the
    grid. With delta alone the mesh has also at least 20 points per
    direction, and a delta below that width needs a larger nk. With nk alone
    delta is the width that nk resolves, as in h.get_dos(). The levels of a
    0d system have the width 0.05 times the largest hopping"""
    from ..topologytk.green import scaled_energy
    from ..kpointstk.broadening import mesh_delta,delta_mesh
    if h.dimensionality==0: nk,width = 1,scaled_energy(h,0.05)
    elif nk is None:
        width = scaled_energy(h,_MESH_WIDTH[h.dimensionality])
        nk = delta_mesh(h,width)
        if delta is not None: nk = [max(20,n) for n in nk]
    else: width = mesh_delta(h,nk)
    return nk,width if delta is None else delta


def get_ldos(h,e=0.0,delta=None,nk=None,write=None,**kwargs):
    """Compute a single LDOS, with the k-mesh and the broadening of
    mesh_and_width"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    nk,delta = mesh_and_width(h,nk,delta)
    ldos_gen,evals,x,y,nkp = ldos_generator(h,energies=[e],delta=delta,
            nk=nk,**kwargs)
    out = ldos_gen(e) # compute the LDOS
    if write: np.savetxt("LDOS.OUT",np.array([x,y,out]).T) # save
    return x,y,out


def get_density(h,e=0.0,delta=None,write=None,**kwargs):
    """The density of the states below the energy e, with a step of width
    delta, by default 0.001 times the largest hopping"""
    from ..topologytk.green import scaled_energy
    if delta is None: delta = scaled_energy(h,1e-3)
    write = filewrite.resolve(write,True) # the call, else the global switch
    ldos_gen,evals,x,y,nkp = profile_generator(h,delta=delta,
                               mode="density",**kwargs)
    out = ldos_gen(e) # compute the LDOS
    if write: np.savetxt("DENSITY.OUT",np.array([x,y,out]).T) # save
    return x,y,out




def multi_ldos(h,energies=np.linspace(-2.0,2.0,100),delta=None,nk=None,
        write=None,**kwargs):
    """Compute the LDOS at different energies, and add an envelop atomic
    orbital, with the k-mesh and the broadening of mesh_and_width"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    nk,delta = mesh_and_width(h,nk,delta)
    ldos_gen,evals,x,y,nkp = ldos_generator(h,energies=energies,delta=delta,
            nk=nk,**kwargs) # get the generator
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
    out = (delta/(de2+delta**2))@ds # sum over the states
    return out/(np.pi*nkp) # normalize the Lorentzian and the kpoints

def density_at_energy(evals,ds,e,delta,nkp):
    """Compute the density at this energy"""
    de = evals-e # difference in energy
    w = (1. - np.tanh(de/delta))/2. # weight
    out = w@ds # sum over the states
    # an occupation, so only the average over the Brillouin zone here
    return out/nkp # return that density


