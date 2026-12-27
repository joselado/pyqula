"""The broadening that a k-mesh resolves, and the k-mesh that resolves a
broadening.

A sum of Lorentzians of width delta over the points of a mesh is a smooth
curve when the energy between two neighboring points is small against delta.
With v the largest velocity in the reduced momentum, over 2 pi, the ripple of
the sum over n points is about 2 exp(-n delta/v), so delta has to be several
times v/n."""

import numpy as np

from .kmesh import nk_per_direction,number_of_kpoints

# n delta/v of the default meshes, with the velocity of reduced_velocity
_MESH_DENSITY = {1:7.,2:5.,3:5.}
# the points of the largest mesh that a broadening sets by itself, some
# minutes for a cell with one or two orbitals
_MAX_POINTS = 10**8


def reduced_velocity(h,lattice=None):
    """The velocity of an electron along each reduced momentum k_i, over
    2 pi, estimated from the hoppings,

      v_i^2 = max_a sum_b |t_ab|^2 (x_b - x_a)_i^2 ,

    with x the positions in units of the lattice vectors. A supercell of n
    cells has a velocity n times smaller along the direction that is
    repeated only, and more sites across a ribbon or a slab do not change
    it. A hopping that is only rounding, as in h-h, counts as none. With
    lattice, vectors that span the crystal like those of h, the
    momenta are the reduced ones of that lattice"""
    from scipy.sparse import coo_matrix
    d = h.dimensionality
    g = h.geometry
    A = np.array([g.a1,g.a2,g.a3],dtype=float)[:d]
    if lattice is None: lattice = A
    toreduced = np.linalg.pinv(np.array(lattice,dtype=float)[:d])
    r = np.array(g.r,dtype=float)
    r = np.repeat(r,h.intra.shape[0]//len(r),axis=0) # one per orbital
    v2 = np.zeros((len(r),d)) # squared velocity of every orbital
    hops = [(n,coo_matrix(m)) for (n,m)
            in h.get_multihopping().get_dict().items()]
    rounding = 1e-12*max(np.max(np.abs(m.data),initial=0.) for (n,m) in hops)
    for (n,m) in hops:
        dx = (r[m.col] + np.array(n[:d])@A - r[m.row])@toreduced
        t = np.where(np.abs(m.data)>rounding,np.abs(m.data),0.)
        np.add.at(v2,m.row,t[:,None]**2*dx**2)
    return np.sqrt(np.max(v2,axis=0))


def point_broadening(h,lattice=None):
    """The broadening that one point per direction resolves, for each
    direction. A mesh of n points resolves one n times smaller"""
    return _MESH_DENSITY[h.dimensionality]*reduced_velocity(h,lattice)


def mesh_delta(h,nk,lattice=None):
    """The default broadening of a sum over the points of the mesh nk, the
    one of the direction that resolves the least. The levels of a finite
    system, and of a crystal without any hopping, do not depend on k, and
    nk sets their width as 5/nk times the largest hopping"""
    from ..topologytk.green import scaled_energy
    nks = np.array(nk_per_direction(nk,max(h.dimensionality,1)),dtype=float)
    if h.dimensionality>0:
        delta = np.max(point_broadening(h,lattice)/nks)
        if delta>0.: return float(delta)
    return scaled_energy(h,5./np.min(nks))


def delta_mesh(h,delta,lattice=None):
    """The mesh that resolves the broadening delta, as a list with the points
    of each direction"""
    if h.dimensionality==0: return [1]
    nk = np.ceil(point_broadening(h,lattice)/delta - 1e-6)
    return [int(max(n,1)) for n in nk]


def mesh_and_delta(h,nk=None,delta=None,lattice=None,width=0.05,
        instead=lambda: ""):
    """The mesh and the broadening of a sum over k, as (nk,delta), when the
    call gives both, one or none of them. The one that is missing follows
    from the other, and without any delta is width times the largest
    hopping.

    The number of points grows as 1/delta^d. A delta that asks for more than
    _MAX_POINTS raises ValueError, since the sum would run for hours, and
    the function instead gives for the message another way to integrate. A
    mesh nk of the call is taken as it is"""
    from ..topologytk.green import scaled_energy
    from ..utilities import check_delta
    default = delta is None
    if delta is None:
        if nk is None: delta = scaled_energy(h,width)
        else: delta = mesh_delta(h,nk,lattice)
    check_delta(delta)
    if nk is None:
        nk = delta_mesh(h,delta,lattice)
        n = number_of_kpoints(nk,h.dimensionality)
        if n>_MAX_POINTS:
            raise ValueError("a sum over k-points resolves the broadening "
                "delta="+str(delta)+(", the default," if default else "")
                +" with "+" x ".join(map(str,nk))
                +" = %.1e k-points, too many to take by default. "%n
                +"Use "+instead()+"a larger delta, or give nk= to sum over "
                "the mesh that you choose")
    return nk,delta
