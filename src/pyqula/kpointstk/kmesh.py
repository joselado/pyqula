import itertools
import math

import numpy as np




def filling_nk(h):
    """The default k-mesh of a count of electrons, a list with the points of
    each direction. The states of a metal below an energy are counted one
    by one, so a coarse mesh moves its Fermi level: with 10 points per
    direction by 0.1 to 0.4 of the hopping for the lattices with one site.
    A cell with one orbital gets about 90000 k-points and at most 300 per
    direction, and a cell with n orbitals n^2 times fewer, since each of
    them costs n^3 and holds n states. No direction has fewer than 10, and
    the numbers are even, so that a bipartite lattice keeps the momentum
    that joins its two sublattices. Neither the spin nor the holes of a Nambu
    Hamiltonian are counted, so the two forms of one state get the same
    mesh"""
    d = h.dimensionality
    if d==0: return 1 # a finite system has no mesh
    n = h.intra.shape[0]/((2. if h.has_spin else 1.)*(2. if h.has_eh else 1.))
    g = h.geometry
    L = np.array([np.linalg.norm(a) for a in (g.a1,g.a2,g.a3)[:d]])
    nk = (90000./n**2*np.prod(L))**(1./d)/L # the same step along each
    return [min(300,max(10,2*int(round(ni/2.)))) for ni in nk]


def kmesh(dimensionality,nk=10,nsuper=1,
        endpoint=False):
    """Return a mesh of k-points for a certain dimensionality. nk is either
    one number, used in every direction, or one number per direction, as
    a list, a tuple or a numpy array"""
    kp = []
    if dimensionality==0: return [[0.,0.,0.]]
    nk = nk_per_direction(nk,dimensionality)
    if all(n==1 for n in nk): return [[0.,0.,0.]]
    if dimensionality==1:
        for k1 in np.linspace(0.,nsuper,nk[0],endpoint=endpoint):
          kp.append([k1,0.,0.]) # store
    elif dimensionality==2:
        return kmesh2d(nk,nsuper,endpoint=endpoint) # get 2D kmesh
    elif dimensionality==3: # k1 slowest and k3 fastest, as nested loops
        axes = [np.linspace(0.,nsuper,n,endpoint=endpoint) for n in nk]
        return np.stack(np.meshgrid(*axes,indexing="ij"),
                axis=-1).reshape(-1,3)
    else:
        raise ValueError("a k-mesh needs a dimensionality between 0 and 3")
    kp = [np.array(k) for k in kp] # to array
    return np.array(kp)


def nk_per_direction(nk,dimensionality):
    """Return nk as a list with one entry per direction. A scalar, a Python
    or numpy integer or a 0-d array, is used for every direction; a
    sequence or a 1-d array gives one entry per direction, and a single
    entry is used for all of them. Going through np.asarray is what makes
    a numpy array behave like a list: comparing an array with a number
    gives an array, whose truth value is ambiguous. Whole numbers come
    out as Python integers, so two meshes compare entry by entry"""
    nks = np.asarray(nk).ravel().tolist()
    nks = [int(n) if isinstance(n,float) and n.is_integer() else n
            for n in nks]
    if len(nks)==1: return nks*dimensionality
    if len(nks)<dimensionality:
        raise ValueError("a k-mesh in "+str(dimensionality)+" dimensions "
                "needs nk as one number or one per direction, got "
                +str(nk))
    return nks[:dimensionality]


def number_of_kpoints(nk,dimensionality):
    """The number of points of the mesh nk, as nk_per_direction reads it"""
    return math.prod(nk_per_direction(nk,dimensionality))


def kmesh_piece(dimensionality,nk,i,j):
    """The points i to j-1 of kmesh(dimensionality,nk=nk), made from their
    index alone, so that a sum over a mesh of many millions of points does
    not hold the mesh in memory"""
    ks = np.zeros((j-i,3))
    index = np.arange(i,j)
    nks = nk_per_direction(nk,dimensionality)
    for a in reversed(range(dimensionality)): # the last direction is fastest
        index,m = np.divmod(index,nks[a])
        ks[:,a] = m/nks[a]
    return ks


def kpoint_pieces(h,nk=None,ks=None,random=False):
    """The k-points of a sum over the Brillouin zone, the mesh nk or the list
    ks, or as many random ones, in pieces of about a million states of h, and
    fewer with many hoppings, whose Bloch phases take the memory. Each piece
    is made when it is asked for, so the memory does not grow with the mesh"""
    if ks is None: n = number_of_kpoints(nk,h.dimensionality)
    else: n = len(ks)
    ncells = len(h.get_multihopping().get_dict()) # one phase for each
    size = max(1,2**20//h.intra.shape[0]//max(1,ncells//10))
    for i in range(0,n,size):
        j = min(i+size,n)
        if random: yield np.random.random((j-i,3))
        elif ks is not None: yield ks[i:j]
        else: yield kmesh_piece(h.dimensionality,nk,i,j)


def mesh_valleys(values,nk,dimensionality):
    """The points of a periodic mesh where the minimization over k of a
    function starts, one index per valley, given its values on the mesh nk,
    flat and in the order of kmesh.

    They are the points that are not above their neighbors, those across the
    border included. The lowest points of the mesh are not enough, since
    they can all belong to one wide valley while a narrow one, whose bottom
    falls between the points, is deeper. Points with the same values around
    them count once: the valleys related by a symmetry, or a direction in
    which the function is flat. The value of the point alone is not enough,
    K and K' can share it while their valleys differ. A finite system
    has one point, and it is the start"""
    if dimensionality==0: return np.array([0])
    values = np.asarray(values,dtype=float)
    dim = dimensionality
    grid = np.reshape(values,nk_per_direction(nk,dim))
    # the values around every point of the mesh, one row per point
    near = np.stack([np.roll(grid,d,axis=tuple(range(dim))).ravel()
            for d in itertools.product((0,1,-1),repeat=dim)],axis=1)
    starts = np.flatnonzero(values<=np.min(near,axis=1))
    # a value can be infinite, where the function is not defined
    scale = np.max(np.abs(values[np.isfinite(values)]),initial=1e-300)
    _,one = np.unique(np.round(np.sort(near[starts])/scale,9),axis=0,
            return_index=True)
    return starts[one]


def square_nk(nk,dimensionality,what,remedy):
    """nk as one number, for a routine whose mesh needs the same number of
    points in every direction: a quantics grid, which encodes each
    direction in the same number of bits. A mesh with different numbers is
    refused, rather than read as its first entry; what names the routine
    and remedy the routes that take such a mesh. A finite
    system, with no direction, takes nk as one number"""
    nks = nk_per_direction(nk,max(dimensionality,1))
    if len(set(nks))!=1:
        raise ValueError(what+" needs the same nk in every direction, since "
                "its quantics grid gives each one the same number of bits; "
                "got nk="+str(nk)+". Use one number, or "+remedy)
    return nks[0]



def kmesh2d(nk,nsuper,endpoint=False):
    """The 2D k-mesh as an (nk1*nk2,3) array, k1 slowest and k2 fastest,
    as the two nested loops that built it point by point. The mean-field
    loops ask for it in every iteration, and the loop over points was 8%
    of an iteration of the honeycomb at nk=60"""
    axes = [np.linspace(0.,nsuper,n,endpoint=endpoint) for n in nk[0:2]]
    k1,k2 = np.meshgrid(*axes,indexing="ij")
    kp = np.zeros((k1.size,3),dtype=np.float64) # kpoints
    kp[:,0] = k1.ravel()
    kp[:,1] = k2.ravel()
    return kp
