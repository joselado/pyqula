import numpy as np


# The high-symmetry point labels live in a registry (label -> builder)
# rather than in an if/elif chain, so known_labels below is derived from
# the dispatch instead of being a second list kept in sync by hand, and
# adding a label is one dict entry. Every builder takes the geometry and
# returns the kpoint in reduced coordinates.


def _b1b2(g):
    """The first two reciprocal vectors of the present lattice vectors of g,
    in the plane of the lattice for a 2d geometry"""
    from ..geometry import reciprocal_vectors
    return reciprocal_vectors(g)[0:2]


def is_hexagonal(g):
    """Whether the Brillouin zone of g is a hexagon, up to a strain that
    keeps the angle between the lattice vectors, so that K and K' are its
    corners. The angle alone does not tell: the supercell [1,2] of a
    hexagonal lattice keeps the 60 degrees, and its zone is not a hexagon.
    The lengths of the lattice vectors do not tell it from a strained
    crystal, so the recorded supercell matrix is applied to a hexagonal
    cell without strain"""
    if not _hexagonal_angle(*_b1b2(g)): return False
    M = getattr(g,"supercell_matrix",None)
    old = getattr(g,"supercell_ancestor_records",None)
    if old: M = old[-1][0] # a supercell of a supercell, from the first cell
    if M is None: return True # not a supercell
    M = np.array(M,dtype=float)
    a0 = np.linalg.inv(M)@np.array([g.a1,g.a2,g.a3]).real # the unit cell
    if _hexagonal_angle(a0[0],a0[1]): # the same cell without strain
        s = 0.5 if a0[0].dot(a0[1])>0. else -0.5 # at 60 or at 120 degrees
        a0 = np.array([[1.,0.,0.],[s,np.sqrt(3.)/2.,0.],
                       [0.,0.,np.linalg.norm(a0[2])]])
    a = M@a0
    l1,l2 = np.linalg.norm(a[0]),np.linalg.norm(a[1])
    return bool(abs(l1-l2)<1e-3*l1) and _hexagonal_angle(a[0],a[1])


def _hexagonal_angle(v1,v2):
    """Whether two vectors are at 60 or 120 degrees"""
    from .mapping import unitary
    return bool(abs(abs(np.real(unitary(v1).dot(unitary(v2))))-0.5)<=1e-3)


def _K(g):
    """Corner of the hexagonal Brillouin zone"""
    from .locate import target_moduli
    from .mapping import unitary
    b1,b2 = _b1b2(g)
    if not _hexagonal_angle(b1,b2): # not a hexagonal Brillouin zone
        cosab = np.real(unitary(b1).dot(unitary(b2)))
        raise ValueError("K and K' are the corners of a hexagonal Brillouin "
            "zone, which needs reciprocal vectors at 60 or 120 degrees; "
            "this lattice's are at %.1f degrees. They are defined for "
            "triangular, honeycomb and kagome-like lattices; a square "
            "lattice has G, X, Y and M instead"
            % (np.degrees(np.arccos(np.clip(cosab,-1.,1.)))))
    if not is_hexagonal(g):
        raise ValueError("K and K' are the corners of a hexagonal Brillouin "
            "zone, and the zone of this supercell is not a hexagon, since "
            "it repeats the unit cell differently along its two lattice "
            "vectors. For the K of the unit cell build the supercell with "
            "store_primal=True and take the k-path from "
            "g.get_unfolded_kpath([\"G\",\"K\",\"M\",\"G\"])")
    vm = np.sqrt(3) # moduli
    R = np.array([unitary(a) for a in g.get_k2K()]) # one unit per axis, as
    # the corner is a sum of the unit vectors of b1 and b2
    k = R@target_moduli(unitary(b1),unitary(b2),vm)
    return k*2/(3.*np.sqrt(3))


def _M(g):
    """M point: the corner (1/2,1/2) of a square or rectangular Brillouin
    zone, and the edge center (1/2,0) of a hexagonal one"""
    from .mapping import unitary
    b1,b2 = _b1b2(g)
    cosab = np.real(unitary(b1).dot(unitary(b2)))
    if abs(cosab)<1e-3: return [.5,.5,0.] # orthogonal reciprocal vectors
    return [.5,0.,0.]


# label -> builder(g). Every label above Z lies in the k3=0 plane; the
# three-dimensional ones were added because a 3d path used to be
# impossible to write down.
_labels = {
  "G":  lambda g: [0.,0.,0.],
  "M":  _M,
  "K":  _K,
  "K'": lambda g: -_K(g),
  "M1": lambda g: [.5,.0,.0],
  "M2": lambda g: [.0,.5,.0],
  "M3": lambda g: [.5,.5,.0],
  "X":  lambda g: [.5,.0,.0],
  "Y":  lambda g: [.0,.5,.0],
  "Z":  lambda g: [.0,.0,.5], # three dimensional high symmetry points
  "R":  lambda g: [.5,.5,.5],
  "A":  lambda g: [.5,.0,.5],
  "B":  lambda g: [.0,.5,.5],
  }


known_labels = list(_labels) # derived from the dispatch, never by hand


def get_label_names():
    """Return every high-symmetry kpoint label that label2k accepts"""
    return list(_labels)


def label2k(g,kl):
    """Given a kpoint label, return the kpoint"""
    if kl not in _labels:
        raise ValueError("Unrecognized kpoint label '"+str(kl)+"'. Known "
          +"labels: "+str(known_labels)+", or give the kpoint directly as "
          +"a list of three reduced coordinates")
    return _labels[kl](g)


def point2label(g,k):
    """The label of the kpoint k, the inverse of label2k: the one that
    label2k puts at k up to a reciprocal lattice vector, or None when no
    label is there. Of two names of one point the plain letter wins, so the
    edge center (1/2,0) of a hexagonal zone is M and not M1, while the
    center of another edge, (1/2,1/2), is M3"""
    from .locate import same_kpoint
    names = [l for l in _labels if not l[-1].isdigit()]
    names += [l for l in _labels if l[-1].isdigit()]
    if not is_hexagonal(g): # K and K' are the corners of a hexagon
        names = [l for l in names if l not in ("K","K'")]
    for l in names:
        # the tolerance covers lattice vectors rounded in a file
        if same_kpoint(k,label2k(g,l),tol=1e-2): return l
    return None
