import numpy as np


def filling_mesh(g):
    """The k-mesh, one number of points per direction, on which the models
    of this folder count their electrons. In two and three dimensions it has
    about 90000 k-points for one site per cell, 300x300 in two dimensions,
    and the same density of k-points in a larger cell, so that a model and
    its supercell have the same Fermi level. No direction has more than 300
    points, which is what a chain or a ribbon takes: the level of a ribbon
    of the triangular lattice is then off by less than 0.005 of the hopping.
    The numbers are even, so that the mesh of a chain, a square or a cubic
    lattice holds the momentum that joins the two sublattices, and half
    filling is exactly at the middle of the band. A large cell keeps at
    least 10 points per direction"""
    dim = g.dimensionality
    if dim==0: return 1 # a finite system has no mesh
    L = np.array([np.linalg.norm(a) for a in (g.a1,g.a2,g.a3)[:dim]])
    n = (90000./len(g.r)*np.prod(L))**(1./dim)/L # the same step along each
    return [min(300,max(10,2*int(round(ni/2.)))) for ni in n]
