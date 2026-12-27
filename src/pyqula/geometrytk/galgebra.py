import numpy as np

from ..geometry import Geometry
from ..sculpt import drop_fractional, drop_supercell_record
from ..sculpt import join_atoms_names

def sum_geometries(g1,g2):
    """Sum two geometries"""
    if type(g2)==Geometry:
        if g1.dimensionality!=g2.dimensionality:
            raise ValueError("two geometries can only be added if they have "
                    "the same dimensionality")
        g = g1.copy()
        g.r = np.concatenate([g1.r,g2.r])
        drop_fractional(g) # the ones of g1 only
        g.r2xyz()
        # an atom without a label leaves the sum without sublattice
        g.has_sublattice = g1.has_sublattice and g2.has_sublattice
        if g.has_sublattice:
            g.sublattice = np.concatenate([g1.sublattice,g2.sublattice])
            # the labels of three sublattices are still 0,1,2 in the sum
            g.sublattice_number = max(g1.sublattice_number,
                                      g2.sublattice_number)
        join_atoms_names(g,[g1,g2])
        if g1.primal_geometry is not None and g2.primal_geometry is not None:
            raise NotImplementedError("adding two geometries that both keep a "
                    "primal geometry is not implemented")
        drop_supercell_record(g) # the sum is not a supercell of anything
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

