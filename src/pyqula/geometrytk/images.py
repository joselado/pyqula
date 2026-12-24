import numpy as np


def image_shifts(v,S):
    """The images v + n@S of the separations v that can be the shortest one
    on a torus. v is (...,3), or (...,2) in the plane, S has the lattice
    vectors of the torus as rows, (dim,3) or (dim,2), and n is returned as an
    (ncand,...,dim) array of integers, in lexicographic order of n for every
    separation. Every image of the shortest length is among them.

    The range of n follows from S. Rounding the coordinates of v gives an
    image no longer than some R, and an image of length up to R has the
    coordinate |f_l| <= R*|b_l|, with b_l the dual vectors, S_l.b_m =
    delta_lm. On an elongated torus of a non-orthogonal lattice this reaches
    many cells of the short direction"""
    dual = np.linalg.pinv(S) # (3,dim), the vectors b_l as columns
    f = v@dual # coordinates in units of S
    n0 = -np.round(f)
    R = np.sqrt(np.max(np.sum(((f+n0)@S)**2,axis=-1)))
    reach = np.floor(R*np.linalg.norm(dual,axis=0)+0.5+1e-6).astype(int)
    grid = np.meshgrid(*[np.arange(-m,m+1) for m in reach],indexing="ij")
    grid = np.array(grid).reshape(len(reach),-1).T # (ncand,dim)
    return (n0 + grid.reshape((-1,)+(1,)*(n0.ndim-1)+(len(reach),))).astype(int)
