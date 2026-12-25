from .. import filewrite
from . import fullgreen
import numpy as np
from ..increase_hilbert import full2profile as spatial_dos

def ldos(ht,operator=None,write=None,nsuper=None,kpath=None,**kwargs):
    """The local density of states of the central region of the junction ht,
    as the arrays x, y and the LDOS of each site, cell by cell from the
    left lead to the right one.

    The sites are those of the geometries of the central Hamiltonians,
    one after the other along the junction, see junction_positions. In 2D
    the junction runs along x, the direction a2 of the central
    Hamiltonians is turned to, and the interface is along their a1. The
    LDOS is the average over the momentum along the interface, adaptive by
    default, with an error of 1e-2 relative to its largest value
    (kaverage.k_average_array), or over the momenta of kpath, so it
    is periodic along a1, and the map shows nsuper cells in that direction
    (None: as many as cells in the junction).

    operator resolves the LDOS, and write=True writes LDOS.OUT."""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if ht.dimensionality==1:
        ls = cells_ldos(ht,operator=operator,**kwargs)[1]
        r = junction_positions(ht) # the cells of the junction
    elif ht.dimensionality==2: 
        if kpath is None: # adaptive
            from .kaverage import k_average_array
            from .builder import PreparedSlices
            prepared = PreparedSlices(ht) # what the 1D junctions share
            ls = k_average_array(
                    lambda k: cells_ldos(ht.generate(k,prepared=prepared),
                                    operator=operator,**kwargs),
                    what="the LDOS")[1]
        else:
            from ..parallel import pcall
            out = pcall(lambda k: cells_ldos(ht.generate([k,1.]),
                        operator=operator,**kwargs)[1],kpath) # one per k
            ls = sum(out)/len(kpath) # average
        if nsuper is None: nsuper = number_of_cells(ht.generate(0.))
        r = junction_positions(ht,nsuper=nsuper)
        ls = np.tile(ls,nsuper) # now replicate the LDOS
    else:
        raise NotImplementedError("the junction LDOS is only implemented for "
                "1d and 2d junctions")
    if write:
        np.savetxt("LDOS.OUT",np.array([r[:,0],r[:,1],ls]).T)
    return r[:,0],r[:,1],ls


def number_of_cells(ht):
    """The number of cells of the central region of the 1D junction ht; a
    region that is not cut in cells is one block"""
    return len(ht.central_intra) if ht.block_diagonal else 1


def cells_ldos(ht,operator=None,**kwargs):
    """The LDOS of the central region of the 1D junction ht on every site,
    cell by cell, without the operator and with it, as two rows"""
    nc = number_of_cells(ht)
    if nc==0:
        raise ValueError("the junction LDOS is the one of the central region, "
                "and this junction was built without it; give "
                "heterostructures.build the cells to look at, "
                "central=[h1,h2] with h1 and h2 the leads")
    from .dos import device_operator
    op = device_operator(ht,operator,"the junction LDOS")
    # every cell from one call: the lead selfenergies and the sweeps over
    # the cells are done once, not once per cell
    gs = fullgreen.get_full_green(ht,mode="central",ic=range(nc),**kwargs)
    # the spin and electron-hole components of each site summed
    def site_ldos(gs):
        ds = [-np.diag(np.asarray(g)).imag/np.pi for g in gs]
        return np.concatenate([spatial_dos(ht.Hr,d,check=False) for d in ds])
    ls = site_ldos(gs)
    if op is None: return np.array([ls,ls])
    if op.shape[0]!=gs[0].shape[0]:
        raise NotImplementedError("the junction LDOS takes an operator "
                "in the cell of the lead, of dimension "
                +str(op.shape[0])+", and the central region is one "
                "block of dimension "+str(gs[0].shape[0]))
    return np.array([ls,site_ldos([op@g for g in gs])])


def junction_positions(ht,nsuper=1):
    """The positions of the sites of the central region, cell by cell and
    each cell with its own geometry. The step from one cell to the next is
    the mean of the lattice vectors of the two along the junction, as their
    hopping is the mean of the two hoppings. A 2D junction is turned to run
    along x, and has nsuper copies along the interface. The center of mass
    is at the origin, and a finite system keeps its positions"""
    if ht.dimensionality==2:
        gs = [h.geometry for h in ht.central_hamiltonians]
        steps = [g.a2 for g in gs]
    else:
        gs = ht.central_geometries
        if gs[0].dimensionality==0: return np.array(gs[0].r)
        steps = [g.a1 for g in gs]
    shifts = [np.zeros(3)] # the position of each cell
    for (a,b) in zip(steps[:-1],steps[1:]): shifts.append(shifts[-1]+(a+b)/2.)
    # the cells of one copy, and then the next copy along the interface
    r = np.concatenate([np.array(g.r)+s+(i-(nsuper-1)/2.)*g.a1
                for i in range(nsuper) for (g,s) in zip(gs,shifts)])
    if ht.dimensionality==2: # the direction of the junction, turned to x
        (c,s) = sum(steps)[:2]/np.linalg.norm(sum(steps)[:2])
        r = np.array([c*r[:,0]+s*r[:,1],c*r[:,1]-s*r[:,0],r[:,2]]).T
    return r - np.mean(r,axis=0)
