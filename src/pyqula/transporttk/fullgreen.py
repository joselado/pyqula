import numpy as np
from ..green import gauss_inverse # calculate the desired green functions
from ..green import diagonal_blocks
from ..algebra import dagger,sqrtm
from .smatrix import enlarge_hlist,effective_tridiagonal_hamiltonian
from .smatrix import build_effective_hlist,broaden_center
from ..checkclass import is_iterable

def get_full_green(ht,energy,mode="right",delta=None,ic=0):
    """The Green's function of the junction at one energy, in its first
    lead cell, mode="left", its last one, mode="right", or its central cell
    ic, mode="central". A negative ic counts from the last central cell, a
    list gives a list of matrices, and None every central cell. With no
    central region, ic=0 is the first cell of the right lead and ic=-1 the
    last one of the left lead"""
    if delta is None: delta = ht.delta
    # get the selfenergies, using the same coupling as the lead
    selfl = ht.get_selfenergy(energy,delta=delta,lead=0,pristine=True)
    selfr = ht.get_selfenergy(energy,delta=delta,lead=1,pristine=True)
    if ht.block_diagonal:
        ht2 = enlarge_hlist(ht) # get the enlaged hlist with the leads
    # selfenergy of the leads (coupled to another cell of the lead)
        gmatrix = effective_tridiagonal_hamiltonian(ht2.central_intra,
                                        selfl,selfr,
                                        energy=energy,delta=delta)
    else: # not block diagonal
        gmatrix = build_effective_hlist(ht,energy=energy,delta=delta,
                                          selfl=selfl,
                                        selfr=selfr)
    gmatrix = broaden_center(gmatrix,ht)
    test_gauss = False # test=True has no effect: green.gauss_inverse never
    # forwards it to algebratk.gaussinv.gauss_inverse, which itself hardcodes
    # test=False internally regardless of what's passed in
    if mode=="left": g = gauss_inverse(gmatrix,0,0,test=test_gauss)
    elif mode=="right": g = gauss_inverse(gmatrix,-1,-1,test=test_gauss)
    elif mode=="central":
        nc = len(gmatrix)-2 # number of central cells
        def block(i):
            """The block of gmatrix of the cell i, block 0 is the last cell
            of the left lead"""
            if nc==0: valid = i in (-1,0) # the two lead cells
            else: valid = -nc<=i<nc
            if not valid:
                raise IndexError("there is no central cell ic="+str(i)+", "
                        "this junction has "+str(nc)+" of them")
            return 1 + (i%nc if nc>0 else i)
        # several cells: every diagonal block from one sweep from each
        # side, where one gauss_inverse per cell is a whole sweep per cell
        if ic is None: # every cell of the central region
            return diagonal_blocks(gmatrix)[1:-1] # not the two lead cells
        elif is_iterable(ic): # an iterable  
            gs = diagonal_blocks(gmatrix)
            return [gs[block(i)] for i in ic]
        else: # well implemented way, assume it is a number
          ii = block(ic)
          g = gauss_inverse(gmatrix,i=ii,j=ii,test=test_gauss)
    else:
        raise ValueError("unknown mode; the full Green's function accepts "
                "'left', 'right' and 'central'")
    return g
