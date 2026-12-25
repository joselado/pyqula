

def surface_dos(ht,lead="r",**kwargs):
    """The surface DOS of a lead of the junction, at its end next to the
    central region: the first cell of the right lead, lead="r", or the last
    cell of the left one, lead="l". The options are those of
    dos.surface_dos"""
    if lead not in ("l","r"):
        raise ValueError("unknown lead "+repr(lead)+" for the surface DOS of "
                "a junction, accepted values are l, r")
    from ..dos import surface_dos
    if lead=="r": return surface_dos(ht.Hr,**kwargs)
    return surface_dos(ht.Hl,reverse=True,**kwargs) # it ends at the junction
