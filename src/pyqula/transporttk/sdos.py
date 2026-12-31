import numpy as np


def surface_dos(ht,lead="r",operator=None,**kwargs):
    """The surface DOS of a lead of the junction, at its end next to the
    central region: the first cell of the right lead, lead="r", or the last
    cell of the left one, lead="l". The options are those of
    dos.surface_dos. When the hoppings of the leads reach n cells and the
    junction is written in layers of n of them, it is still the DOS of one
    cell, and an operator given as a matrix is one of the layer, whose block
    on that cell enters"""
    if lead not in ("l","r"):
        raise ValueError("unknown lead "+repr(lead)+" for the surface DOS of "
                "a junction, accepted values are l, r")
    from ..dos import surface_dos
    h = ht.Hr if lead=="r" else ht.Hl
    n = getattr(ht,"lead_cells",1) # the unit cells in a cell of the lead
    if n>1: operator = _outer_cell_operator(h,operator,n,last=lead=="l")
    # the left lead ends at the junction
    return surface_dos(h,operator=operator,reverse=lead=="l",**kwargs)


def _outer_cell_operator(h,operator,n,last=False):
    """The block of an operator, None for the identity, on the first of the
    n unit cells in the cell of h, or on the last one"""
    from ..kdos import get_surface_operator
    op = get_surface_operator(h,operator)
    m = op.shape[0]//n # the orbitals of a unit cell
    cell = slice((n-1)*m,n*m) if last else slice(0,m)
    out = np.zeros_like(op)
    out[cell,cell] = op[cell,cell]
    return out
