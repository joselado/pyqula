import numpy as np
from scipy.sparse import csc_matrix
from ..htk.symmetry import largest_hopping
from ..geometrytk.images import image_shifts

# default onsite strength used to emulate a vacancy, in units of the largest
# hopping: a real site removal would require deleting rows/columns from every sparse intra/inter block of
# a multicell Hamiltonian, which is not implemented here; a strong onsite
# potential pushes the site's level far outside the energy window of
# interest instead, which is the standard tight-binding proxy for a vacancy
# and keeps the Hamiltonian's sparsity pattern and site bookkeeping untouched.
# What is left on the site goes as the inverse of the strength
default_vacancy_strength = 1e5


def _normalize_nsuper(nsuper):
    """Turn a scalar or (n1,n2) pair into the explicit (n1,n2,1) triple
    multicell.supercell_hamiltonian expects. h.get_supercell only pads a
    *scalar* nsuper this way; passed through as-is, a 2-tuple crashes
    with an IndexError deep in multicell.py (it unconditionally unpacks
    3 elements) and a 3-tuple is silently inconsistent between
    geometry.get_supercell (which only reads n1,n2 for a 2D lattice) and
    multicell.supercell_hamiltonian (which sizes the Hamiltonian by
    n1*n2*n3 regardless of dimensionality) -- doing the padding once
    here, explicitly, avoids both."""
    try: n1,n2 = nsuper[0],nsuper[1]
    except (TypeError,IndexError): n1 = n2 = nsuper
    return (int(n1),int(n2),1)


def _impurity_onsite(imp,vacancy_strength):
    """Return the onsite strength for one impurity spec, vacancy_strength
    for a vacancy without a 'strength' of its own, requiring
    exactly one of 'onsite'/'vacancy' -- a spec with neither (e.g. a
    typo'd key) used to silently default to onsite=0.0, a no-op that
    looked like a valid impurity."""
    has_onsite = "onsite" in imp
    has_vacancy = imp.get("vacancy",False)
    if has_onsite == bool(has_vacancy):
        raise ValueError("impurity spec needs exactly one of 'onsite' or 'vacancy': "+str(imp))
    if has_vacancy: return imp.get("strength",vacancy_strength)
    return imp["onsite"]


def _require_real_impurity(h,v):
    """Raise for an impurity strength v with an imaginary part when h is
    Hermitian. The LDOS of its supercell comes from a Hermitian solver, which
    reads only the real part of the onsite energies"""
    if h.non_hermitian: return v
    if np.abs(np.imag(v))>1e-8*np.abs(v):
        raise ValueError("the strength of an impurity in a supercell has to "
            "be real, and got "+str(v)+". For one impurity with gain or loss "
            "in the infinite system use h.get_qpi(mode='tmatrix',"
            "impurity="+str(v)+")")
    return v


def _to_crystal_frame(g,g0):
    """Move the supercell g, centered by its builder, back onto the crystal
    of the cell g0 it is made of, by the shortest shift that does it. Every
    site is then at a site of g0 plus a lattice vector of g0"""
    from ..islands import closest_image
    g.r = g.r - closest_image((g.r[0]-g0.r[0])[None],np.array([g0.a1,g0.a2]))
    g.r2xyz()


def _site_at(g,position):
    """Index of the site of the supercell g closest to a position, with the
    periodic images of the sites, and the first one of several at the same
    distance"""
    A = np.array([g.a1,g.a2]) # lattice vectors of the supercell
    d = g.r - np.array(position,dtype=float)
    d = np.min(np.linalg.norm(d + image_shifts(d,A)@A,axis=-1),axis=0)
    return int(np.argmin(np.round(d,8))) # equal up to rounding


def build_impurity_hamiltonian(h,nsuper,impurities):
    """Build a supercell of h with a list of real-space impurities added
    as onsite potentials.

    nsuper: supercell size, scalar or (n1,n2)
    impurities: list of dicts, each specifying where the impurity sits,
      either 'index' (site index in the supercell geometry) or 'position'
      (a real-space coordinate in the frame of h.geometry, snapped to the
      closest site of the supercell or of its periodic images), and
      how strong it is, either 'onsite' (a number) or 'vacancy'=True
      (default_vacancy_strength times the largest hopping of h, unless
      'strength' is also given). The strength is real

    The positions of the supercell are in the frame of h.geometry: each one
    is a site of h.geometry plus a lattice vector of h.geometry.

    The Hamiltonian is kept sparse throughout: h.turn_sparse() is applied
    before the supercell is built (sparse=True, already get_supercell's
    default) so the large supercell block matrix is never densified, and
    the onsite potential is added as a sparse diagonal built directly
    from the resolved site indices, so this never allocates a dense
    matrix of the supercell's size, nor a per-site Python callable
    (hamiltonians.add_onsite's generic position-function path) when the
    exact indices are already known here."""
    h = h.copy()
    h.turn_sparse()
    from ..htk.supercell import uncut_supercell
    hs = uncut_supercell(h,_normalize_nsuper(nsuper),sparse=True)
    hs.turn_sparse()
    g = hs.geometry
    _to_crystal_frame(g,h.geometry)
    if len(impurities)==0: return hs
    n = len(g.r)
    onsite = np.zeros(n,dtype=np.complex128)
    vacancy = default_vacancy_strength*(largest_hopping(h) or 1.)
    for imp in impurities:
        if "index" in imp: i = imp["index"]
        elif "position" in imp: i = _site_at(g,imp["position"])
        else: raise ValueError("impurity spec needs 'index' or 'position': "+str(imp))
        onsite[i] += _require_real_impurity(h,_impurity_onsite(imp,vacancy))
    idx = np.arange(n)
    m = csc_matrix((onsite,(idx,idx)),shape=(n,n),dtype=np.complex128)
    hs.intra = hs.intra + hs.spinless2full(m)
    return hs
