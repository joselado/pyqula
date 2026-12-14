import numpy as np
from .. import geometry
from .. import potentials


def _center_th(g):
    """Centered on a site, with the six-fold potential: the origin is
    moved to site 2, which sits on the maximum of the potential, and
    the other two sites sit on its minima"""
    g.shift(g.r[2])
    return 6

def _center_tri(g):
    """Centered on the cell, with the three-fold potential"""
    g.center()
    return 3

# mode -> function that places the origin and returns the order n of the
# commensurate potential
_modes = {"th": _center_th, "tri": _center_tri}


def decorated_triangular(t1=1.0,t2=1.0,mode="th",**kwargs):
    """Return the Hamiltonian of a decorated honeycomb lattice,
    namely a triangular lattice with sqrt(3) dimerization"""
    if mode not in _modes:
        raise ValueError("unknown mode '"+str(mode)+"'; decorated_triangular "
          +"accepts "+", ".join("'"+m+"'" for m in _modes))
    g = geometry.triangular_lattice_tripartite()
    n = _modes[mode](g)
    pot = potentials.commensurate_potential(g,n=n,minmax=[-.2,1.])
    g.get_fractional()
    h = g.get_hamiltonian(has_spin=False,**kwargs)
    pot = pot.redefine(lambda v: 1.*(v>0))
#    pot = 1.-pot/2.
    pot = t1*pot + (1.-pot)*t2
    h.add_strain(pot,mode="scalar")
    h.add_onsite(pot)
    return h
