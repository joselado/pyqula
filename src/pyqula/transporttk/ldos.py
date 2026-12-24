from .. import filewrite
from . import fullgreen
import numpy as np
from ..increase_hilbert import full2profile as spatial_dos

def ldos(ht,operator=None,write=None,nsuper=None,kpath=None,**kwargs):
    """The local density of states of the central region of the junction ht,
    as the arrays x, y and the LDOS of each site, cell by cell from the
    left lead to the right one.

    In 1D the positions are those of the cells repeated along the lattice
    vector of the leads. In 2D the junction runs along x, the direction a2
    of the leads is turned to, and the interface is along their a1. The
    LDOS is the average over the momenta kpath along the interface, so it
    is periodic along a1, and the map shows nsuper cells in that direction
    (None: as many as cells in the junction). A central region that is one
    block (one central Hamiltonian, or a finite system) has the positions
    of its own geometry.

    operator resolves the LDOS, and write=True writes LDOS.OUT."""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if ht.dimensionality==1:
        nc,ls = cells_ldos(ht,operator=operator,**kwargs)
        r = central_cell(ht).get_supercell(nc).r # the cells of the junction
    elif ht.dimensionality==2: 
        # periodic mesh, k=0 and k=1 are the same point
        if kpath is None: kpath = np.linspace(0.,1.,200,endpoint=False)
        from ..parallel import pcall
        out = pcall(lambda k: cells_ldos(ht.generate([k,1.]),
                        operator=operator,**kwargs),kpath) # one per k
        nc = out[0][0] # number of cells
        ls = sum(o[1] for o in out)/len(kpath) # average
        # now generate the positions
        from .. import sculpt
        g = central_cell(ht)
        g = sculpt.rotate_a2b(g,g.a2,np.array([1.0,0.0,0.0]))
        gs = g.get_supercell([1,nc]) # the junction, along a2
        if nsuper is None: nsuper = nc
        r = gs.get_supercell([nsuper,1]).r # copies along the interface, a1
        ls = np.tile(ls,nsuper) # now replicate the LDOS
    else:
        raise NotImplementedError("the junction LDOS is only implemented for "
                "1d and 2d junctions")
    if len(ls)!=len(r):
        raise NotImplementedError("the junction LDOS places the central "
                "region as "+str(nc)+" cells of the lead, "+str(len(r))
                +" sites, and it has "+str(len(ls))+"; without explicit "
                "couplings to the leads, a larger central Hamiltonian is "
                "cut in those cells")
    if write:
        np.savetxt("LDOS.OUT",np.array([r[:,0],r[:,1],ls]).T)
    return r[:,0],r[:,1],ls


def cells_ldos(ht,operator=None,**kwargs):
    """The number of cells of the central region of the 1D junction ht, and
    their LDOS on every site, cell by cell"""
    # a region that is not cut in cells is one block
    nc = len(ht.central_intra) if ht.block_diagonal else 1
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
    if op is not None:
        if op.shape[0]!=gs[0].shape[0]:
            raise NotImplementedError("the junction LDOS takes an operator "
                    "in the cell of the lead, of dimension "
                    +str(op.shape[0])+", and the central region is one "
                    "block of dimension "+str(gs[0].shape[0]))
        gs = [op@g for g in gs] # the operator times G
    ds = [-np.diag(np.asarray(g)).imag/np.pi for g in gs]
    # the spin and electron-hole components of each site summed
    ds = [spatial_dos(ht.Hr,d,check=False) for d in ds]
    return nc,np.concatenate(ds)


def central_cell(ht):
    """The geometry of one cell of the central region: the cell of the
    leads when the region is a list of them, and otherwise that of the
    region itself, which is one block"""
    if ht.dimensionality==2: # one block if its slices are
        if ht.generate([0.,1.]).block_diagonal: return ht.Hr.geometry
        return ht.central_hamiltonians[0].geometry
    return ht.Hr.geometry if ht.block_diagonal else ht.central_geometry
