import numpy as np

from ..geometry import Geometry
from ..sculpt import drop_fractional, drop_supercell_record
from ..sculpt import join_atoms_names
from .sublattice import join_sublattices

def sum_geometries(g1,g2):
    """The sites of g1 followed by those of g2, two geometries with the same
    lattice, in the unit cell of g1, or g1 shifted by the vector g2"""
    if type(g2)==Geometry:
        if g1.dimensionality!=g2.dimensionality:
            raise ValueError("two geometries can only be added if they have "
                    "the same dimensionality")
        require_same_lattice(g1,g2)
        g = g1.copy()
        g.r = np.concatenate([g1.r,g2.r])
        drop_fractional(g) # the ones of g1 only
        g.r2xyz()
        join_sublattices(g,[g1,g2])
        join_atoms_names(g,[g1,g2])
        # the sum is not a supercell of the primal cell of either of them
        drop_supercell_record(g)
        g.primal_geometry = None
        return g
    elif type(g2)==np.ndarray: # array input
        g = g1.copy() # copy geometry
        g.r = g.r + g2 # shift all the positions
        drop_fractional(g) # the ones before the shift
        g.r2xyz()
        return g
    else:
        raise TypeError("a geometry can only be added to another geometry or "
                "to a shift vector, and not to a "+str(type(g2)))



def require_same_lattice(g1,g2):
    """Raise unless two geometries have the same lattice along their periodic
    directions, in any choice of the two unit cells, since their sum has one
    unit cell"""
    n = g1.dimensionality
    if n==0: return # finite systems
    a,b = [np.array([g.a1,g.a2,g.a3][:n]) for g in (g1,g2)] # one per row
    m = np.round(b@np.linalg.pinv(a)) # the vectors of g2 in terms of those of g1
    tol = 1e-4*max(1.,np.max(np.abs(a)))
    if np.max(np.abs(m@a-b))<tol and round(abs(np.linalg.det(m)))==1: return
    raise ValueError("two geometries can only be added if they have the same "
            "lattice, and the lattice vectors are "+str(np.round(a,4).tolist())
            +" in one and "+str(np.round(b,4).tolist())+" in the other")
