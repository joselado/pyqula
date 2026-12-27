# specialized routine to perform an SCF, taking as starting point an
# attractive local interaction in a spinless Hamiltonian

from .. import filewrite
from .oldnames import chemical_potential_names
from .oldnames import mean_field_names
from .. import keywords
from .. import inout
import numpy as np
import time
import os
import warnings
from ..multicell import energy_unit
from .convergence import loop_tol,loop_temperature,largest_coupling
from .. import filesystem as fs
from .. import densitymatrix
from copy import copy, deepcopy
from numba import jit
from .. import utilities
from ..multihopping import MultiHopping
from .. import algebra

class Interaction():
    def __init__(self,h=None):
        self.dimensionality = 0
        if h is not None: self.dimensionality = h.dimensionality
        self.v_dict = dict() # store dictionary
    def __mult__(self,a):
        """Function to multiply"""
        out = 0
        for key in self: out = out + self[key]*a[key]
        return out



def normal_term(v,dm):
    """Return the normal term of the mean field"""
    out = dm*0.0 # initialize
    return normal_term_jit(v,dm,out) # return the normal term



def normal_term_ii(v,dm):
    """Return the normal term of the mean field"""
    out = dm*0.0 # initialize
    return normal_term_ii_jit(v,dm,out) # return the normal term


def normal_term_jj(v,dm):
    """Return the normal term of the mean field"""
    out = dm*0.0 # initialize
    return normal_term_jj_jit(v,dm,out) # return the normal term


def normal_term_ij(v,dm):
    """Return the normal term of the mean field"""
    out = dm*0.0 # initialize
    return normal_term_ij_jit(v,dm,out) # return the normal term


def normal_term_ji(v,dm):
    """Return the normal term of the mean field"""
    out = dm*0.0 # initialize
    return normal_term_ji_jit(v,dm,out) # return the normal term

@jit(nopython=True,cache=True)
def normal_term_jit(v,dm,out):
    """Return the normal terms, jit function"""
    n = len(v[0])
    for i in range(n): # loop
      for j in range(n): # loop
        out[i,j] = out[i,j] - v[i,j]*dm[j,i]
        out[j,i] = out[j,i] - v[i,j]*dm[i,j]
        out[i,i] = out[i,i] + v[i,j]*dm[j,j]
        out[j,j] = out[j,j] + v[i,j]*dm[i,i]
    return out


@jit(nopython=True,cache=True)
def normal_term_ii_jit(v,dm,out):
    """Return the normal terms, jit function"""
    n = len(v[0])
    for i in range(n): # loop
      for j in range(n): # loop
        out[i,i] = out[i,i] + v[i,j]*dm[j,j]
    return out

@jit(nopython=True,cache=True)
def normal_term_jj_jit(v,dm,out):
    """Return the normal terms, jit function"""
    n = len(v[0])
    for i in range(n): # loop
      for j in range(n): # loop
        out[j,j] = out[j,j] + v[i,j]*dm[i,i]
    return out


@jit(nopython=True,cache=True)
def normal_term_ij_jit(v,dm,out):
    """Return the normal terms, jit function"""
    n = len(v[0])
    for i in range(n): # loop
      for j in range(n): # loop
        out[i,j] = out[i,j] - v[i,j]*dm[j,i]
    return out


@jit(nopython=True,cache=True)
def normal_term_ji_jit(v,dm,out):
    """Return the normal terms, jit function"""
    n = len(v[0])
    for i in range(n): # loop
      for j in range(n): # loop
        out[j,i] = out[j,i] - v[i,j]*dm[i,j]
    return out



def update_hamiltonian(tdict,mf):
    """Update the hoppings with the mean field"""
    return (MultiHopping(tdict) + MultiHopping(mf)).get_dict()


def mix_mf(mf,mf0,mix=0.8):
    """Mix mean fields"""
    return ((1-mix)*MultiHopping(mf0) + mix*MultiHopping(mf)).get_dict()



def number_of_sites(h):
    """Number of sites of a Hamiltonian: its electron states (without the
    Nambu doubling) over the spin degeneracy. Read once per loop, since
    get_dict copies a Hamiltonian that is not multicell"""
    n = h.get_dict()[(0,0,0)].shape[0] # an Embedding has no intra
    if h.has_eh: n //= 2 # the Nambu doubling
    return n//2 if h.has_spin else n


def diff_mf(mf0,mf,nsites,per_site=False):
    """Difference mean fields, summed over the directions that either of
    them holds. A direction that one does not hold is zero in it, as the
    bonds are in a guess that is one onsite matrix. A dense matrix
    is measured by the modulus of its change summed over its entries and
    divided by nsites, the number of sites, and a sparse one by the mean
    over the entries the two mean fields hold. per_site=True measures a
    sparse one as a dense one, the summed modulus over nsites: an entry
    that is not stored is zero, so it is the same number as for the dense
    matrices, and a loop that only changes its storage keeps the meaning
    of its tolerance (the exact loop of scftk.spinspin above
    limits.sparse_mean_field_dimension). When the mean field holds a
    fixed number of entries per site, as a short-range interaction gives,
    both stay finite as the system grows (a change on every one of the
    N^2 entries, as a random guess or an all-pairs Vr has, reads N times
    more). The mean over all N^2 entries of a dense matrix
    did not: a Hubbard mean field holds about 2N of them, so tol was
    loosened by about N/2, and at tol=1e-5 a spinful Hubbard island of
    324 sites stopped with its local moments 1e-2 away from the fixed
    point (future_development/mean_field_survey.md). Averaged over all
    N^2 entries, a change of 0.1 on every diagonal entry of 20,000
    orbitals read 1e-5"""
    from scipy.sparse import issparse
    out = 0.0 # initialize
    for key in list(mf)+[k for k in mf0 if k not in mf]: # every direction
        held = [m[key] for m in (mf0,mf) if key in m] # one or both
        d = held[0] - held[1] if len(held)==2 else held[0]
        if per_site and issparse(d): out += abs(d).sum()/nsites
        elif all(issparse(m) for m in held):
            stored = abs(held[0])
            for m in held[1:]: stored = stored + abs(m) # either one holds
            out += abs(d).sum()/max(1, stored.nnz)
        else: out += np.sum(np.abs(d))/nsites # per site
    return out # return


def hamiltonian2dict(h):
    return h.get_dict() # return dictionary


def set_hoppings(h,hop):
    """Set the hoppings as those of the Hamiltonian of one iteration. They
    are stored without the check of Hamiltonian.set_multihopping that they
    are Hermitian: a guess of the mean field does not have to be, and the
    mean field computed from its density matrix is. An embedded cell stores
    them in its own way"""
    from ..hamiltonians import Hamiltonian
    from ..multicell import set_multihopping
    mh = MultiHopping(hop)
    if isinstance(h,Hamiltonian): set_multihopping(h,mh)
    else: h.set_multihopping(mh) # an Embedding


def hermitian_mean_field(mf):
    """The Hermitian part of a mean field, (M_d + M_{-d}^dagger)/2 for the
    direction d. It is the part that jnp.linalg.eigh diagonalizes, since it
    symmetrizes H(k), so a loop started from a guess that is not Hermitian
    keeps a rest of the other part, of the order of its tolerance, that its
    density matrix never saw"""
    return {d: (mf[d] + mf[tuple(-x for x in d)].conj().T)/2. for d in mf}


def random_hermitian_guess(v,shape,scale=1.0):
    """Random initial mean-field guess dict over v's direction keys.

    Each direction's matrix is drawn independently EXCEPT when its
    opposite direction was already drawn, in which case it is set to that
    matrix's conjugate transpose -- required for the overall guess to be
    Hermitian (mf[d] == mf[-d].conj().T for every direction pair, not just
    the onsite (0,0,0) term, which used to be the only one symmetrized
    here). Exact diagonalization tolerates skipping this (diagonalizing a
    mildly non-Hermitian H(k) still gives a finite, if slightly-off,
    answer that the SCF loop's own mixing washes out within a few
    iterations), but integration="kpm" (densitydensity_kpm.py) does not:
    its Chebyshev recursion assumes real eigenvalues bounded by `scale`,
    and a non-Hermitian H(k) can have eigenvalues well outside that bound,
    which blows up exponentially over npol recursion steps (observed:
    >1e40 mean-field magnitude after a single SCF iteration with the old,
    onsite-only-symmetrized guess) instead of just being somewhat wrong.
    A Hermitian guess only covers that first step, though: the loop keeps
    the mean field Hermitian afterwards only because the KPM density
    matrix is Hermitian by construction (kpmtk.densitymatrix_kpm.
    _dm_kpm_from_needed computes one entry of each conjugate pair and sets
    the other by conjugation). When its two entries were computed
    independently, roundoff reopened an anti-Hermitian part every
    iteration and the loop amplified it until the recursion diverged,
    from this guess just as from any other.

    scale multiplies every freshly-drawn direction's matrix by a real
    constant before its opposite direction (if any) mirrors it -- this
    preserves the Hermitian-dict property (scaling a Hermitian pair by a
    real number keeps it Hermitian) while letting callers pick their own
    guess magnitude (e.g. scftk.spinspin._run_anisotropic_scf's
    own copy of this construction used a smaller 1e-1 scale than this
    module's own default of 1.0 unscaled)."""
    mf = dict()
    for d in v:
        d2 = tuple(-x for x in d)
        if d2 in mf: mf[d] = mf[d2].conj().T # mirror the opposite direction
        else: mf[d] = np.exp(1j*np.random.random(shape))*scale
    mf[(0,0,0)] = mf[(0,0,0)] + mf[(0,0,0)].T.conjugate()
    return mf


def load_cached_mf(h0):
    """The mean field stored in MF.pkl in the working directory, or None
    when there is no such file, it cannot be read, or its matrices do not
    have the shape of h0's. Read only with load_mf=True"""
    if not os.path.exists(mf_file): return None
    try: mf = inout.load(mf_file)
    except Exception: return None # an unreadable file is no guess
    if not isinstance(mf,dict) or not mf_matches_hamiltonian(h0,mf):
        return None
    from scipy.sparse import issparse
    if not getattr(h0,"is_sparse",False): # a dense loop stays dense, also
        # with a file that a sparse run wrote
        mf = {d: m.toarray() if issparse(m) else m for (d,m) in mf.items()}
    return mf


def mf_matches_hamiltonian(h0,mf):
    """True if every matrix in a candidate mean-field dict has the shape
    h0's own hopping matrices do. Used to validate a mean field loaded
    from MF.pkl before reusing it as an SCF starting guess: checking
    compatibility by attempting `MultiHopping(h0.get_dict()) +
    MultiHopping(mf)` and seeing if it raises is NOT reliable -- numpy
    silently broadcasts two differently-shaped arrays together (instead of
    raising) whenever one of the mismatched dimensions happens to be 1
    (e.g. a spinless 1-orbital h0 reusing an MF.pkl cached from an
    unrelated 2-orbital spinful run), corrupting h0's own matrix shapes
    downstream with an opaque failure (an "inhomogeneous shape" error deep
    inside Bloch-matrix construction) far from the actual cause. Checking
    shapes directly instead is exact, not just "usually works"."""
    n = h0.get_dict()[(0,0,0)].shape[0] # an Embedding has no intra
    for m in mf.values():
        if np.shape(m) != (n,n): return False
    return True


def dm_sparse_pairs(v,ds,n,has_spin=True):
    """The (row,col) entries of the density matrix that the normal-state
    mean field actually reads, one set of index arrays per direction.

    get_mf_normal's density-density terms (normal_term_ii/jj) read only
    the DIAGONAL of dm[(0,0,0)]; its cross term (normal_term_ij) reads
    dm[-d][j,i] wherever v[d][i,j] is nonzero -- the transpose of v[d]'s
    pattern at the OPPOSITE direction -- and get_dc_energy reads
    dm[d][i,j] at v[d]'s own pattern. Every one of them multiplies the
    entry by v[i,j], so an entry where the interaction vanishes cannot
    contribute to any of them and never has to be computed. A short-range
    v is overwhelmingly zero, so this is a small fraction of the n^2 grid
    per off-diagonal direction.

    Same construction as scftk.spinspin._build_sparse_pairs, which does
    this for the Jinteraction/VJinteraction engine; there the mask also has
    to be complete on every 2x2 spin block because that engine rotates the
    density matrix before reading it, which is not the case here.

    Only valid for a normal-state Hamiltonian: the BdG decoupling
    (superscf.get_mf_bdg) reads a different set of entries."""
    masks = {d: np.zeros((n,n),dtype=bool) for d in ds}
    for d,m in v.items(): # loop over the interaction directions
        nz = np.array(m)!=0 # nonzero pattern of the interaction
        masks[d] |= nz # read by get_dc_energy
        d2 = (-d[0],-d[1],-d[2]) # the opposite direction
        if d2 in masks: masks[d2] |= nz.T # read by the cross term
    # the full onsite block of every site, not just its diagonal: the mean
    # field only needs the diagonal, but this direction is dense anyway
    # (see densitymatrix.full_dm_accumulate_sparse's dense_fraction) and
    # scf.dm is user-visible, so an onsite magnetization read off it stays
    # meaningful
    norb = 2 if has_spin else 1 # orbitals per site
    masks[(0,0,0)] |= np.kron(np.eye(n//norb,dtype=bool),
            np.ones((norb,norb),dtype=bool))
    pairs = dict()
    for d,mask in masks.items():
        rows,cols = np.nonzero(mask)
        pairs[d] = (rows.astype(np.int64),cols.astype(np.int64))
    return pairs


def add_pair_interaction(v,g,Vr,rcut=None,name="Vr"):
    """Add the pair interaction Vr(r_i,r_j) of every pair of sites up to
    rcut (specialhopping.distance_cut_interaction) to the interaction
    dictionary v of a mean-field calculation, in place, and return v.

    v stores half of the interaction of each pair, which is how V1/V2/V3
    are stored (V1/2 on every first-neighbor entry) and U (U/2 on each of
    the two up-down entries of a site): the decoupling (get_mf_normal)
    visits every pair from both of its ends, through v[d] and v[-d], and
    so counts it twice. Vr is halved here for the same reason, so that a
    Vr equal to V1 on the first-neighbor shell is V1. It used to be stored
    whole, which made the mean field of Vr the one of 2*Vr, twice the Vr
    of bsetk.interaction.density_interaction and chitk.densitychi. The
    exchange tail Jr goes through here as well, with the same meaning.

    The pair of a site with itself is one of the pairs, so Vr(0) lands on
    the diagonal as Vr(0)/2, i.e. Vr(0) n_i n_i / 2, which on one orbital
    is a Hubbard U = Vr(0) plus a one-body term that Hartree-Fock drops
    (n_a n_a decouples to nothing). The callers that take Vr move it to U
    with take_self_pair, so that h.V holds it on the up-down entries only,
    as a U, and a spinless one drops it. Jr(0) is the same diagonal with
    the Sz_i Sz_j sign pattern, an onsite (Jr(0)/2) S_i.S_i; see
    spinspin._build_v for what that is at the mean-field level. A
    function meant as a bond coupling only has to return zero at zero
    distance.

    A pair has one coupling: a Vr that gives two numbers for the two ends
    of a pair, or one that is not real and finite, raises
    (specialhopping.require_pair_interaction, with name the keyword of the
    caller, Vr or Jr, in the message)."""
    from .. import specialhopping
    for d,m in specialhopping.distance_cut_interaction(g,Vr,rcut=rcut,
            name=name).items():
        v[d] = v[d] + m/2. if d in v else m/2.
    return v


def take_self_pair(v):
    """Take the pair of a site with itself, Vr(r_i,r_i)/2 on the diagonal of
    v[(0,0,0)] after add_pair_interaction, off the spinless interaction v,
    in place, and return Vr(r_i,r_i) per site.

    Vr(r_i,r_i) is an onsite Hubbard U = Vr(r_i,r_i) (see
    add_pair_interaction), so a spinful caller adds it to U, on the up-down
    entries of the site, and a spinless one drops it, since n_i n_i = n_i is
    a one-body term on which Hartree and Fock cancel. The mean field is the
    same either way; what changes is the stored h.V, whose same-spin entries
    of a site the screening of the Bethe-Salpeter kernel would otherwise
    see. bsetk.interaction.density_interaction and chitk.densitychi do the
    same, so that Vr(0) = U in every route."""
    m = v[(0,0,0)]
    if hasattr(m,"tolil"): # sparse
        d = np.real(np.array(m.diagonal())).ravel().copy()
        m = m.tolil() ; m.setdiag(0.) ; v[(0,0,0)] = m.tocsr()
    else:
        m = np.array(m) ; d = np.real(np.diag(m)).copy()
        np.fill_diagonal(m,0.) ; v[(0,0,0)] = m
    return 2.*d # the stored value is halved, as V1


def require_hermitian(h,what):
    """Refuse a non-Hermitian Hamiltonian in a mean-field backend that has
    no biorthogonal counterpart: only exact diagonalization builds the
    biorthogonal density matrix (densitymatrix.biorthogonal_dm)"""
    if getattr(h,"non_hermitian",False):
        raise NotImplementedError(what+" needs a Hermitian Hamiltonian; a "
                "non-Hermitian one is solved with its biorthogonal density "
                "matrix, which only exact diagonalization builds: use "
                "integration=\"ed\" (the default) without use_jax")


def refuse_embedding(h,what):
    """Refuse an Embedding in a mean-field backend what that works on the
    Bloch Hamiltonian, which an embedded cell does not have: its density
    matrix is the contour integral of its Green's function"""
    from ..embedding import Embedding
    if isinstance(h,Embedding):
        raise NotImplementedError(what+" works on the Bloch "
                "Hamiltonian, and an embedded cell has none; use the "
                "default integration=\"ed\", without use_jax "
                "or collinear, which takes the density matrix of the "
                "embedding")


def loop_band_energy(h):
    """The band energy of the converged h of a mean-field loop, and None
    for an embedded cell, whose energy is not implemented
    (Embedding.get_total_energy)"""
    from ..embedding import Embedding
    if isinstance(h,Embedding): return None
    return h.get_total_energy(nk=h.nk)


def _get_dm_ed(h,v,nk=None,tolerance=None,shell=None,**kwargs):
    """integration="ed": exact diagonalization on the uniform k-mesh"""
    if nk is None: nk = 1
    # every direction once: v holds (0,0,0) too, and listing it twice built
    # the onsite density matrix twice
    ds = [(0,0,0)] + [d for d in v if tuple(d)!=(0,0,0)]
    # normal state, and v is the interaction dictionary (not just a
    # list of directions, which carries no pattern to build a mask
    # from -- scftk.spinspin's post-convergence recompute passes one,
    # and wants the full matrices anyway): compute only the entries
    # the mean field reads, with the same kernel VJinteraction uses,
    # instead of a full (n,n) matmul per direction and kpoint
    from ..embedding import Embedding
    # an Embedding has no Bloch matrices to accumulate: it gives its own
    # density matrix, the contour integral of its Green's function
    if not h.has_eh and isinstance(v,dict) and not isinstance(h,Embedding):
        from ..densitymatrix import full_dm_accumulate_sparse, default_smearing
        T = kwargs.pop("T",None) # the energy smearing
        if T is None: T = default_smearing(h)
        if T==0.: T = 1e-15 # as densitymatrix.full_dm does
        pairs = dm_sparse_pairs(v,ds,h.intra.shape[0],
                has_spin=h.has_spin)
        return full_dm_accumulate_sparse(h,pairs,nk=nk,delta=T,**kwargs)
    if shell is not None: kwargs["shell"] = shell # a BdG h at a filling
    dms = h.get_density_matrix(ds=ds,nk=nk,**kwargs) # get all the density matrices
    return dms # return dictionary


def _get_dm_qtci(h,v,nk=None,tolerance=1e-6,shell=None,**kwargs):
    """integration="qtci": the triangle weights on a 2^R x 2^R mesh whose
    band energies and projectors come from quantics cross interpolations,
    see qtcitk.densitymatrix_qtci. It does not fill the shell of a gapless
    BdG state, so shell is not used"""
    require_hermitian(h,"integration=\"qtci\"")
    from ..qtcitk.densitymatrix_qtci import get_dm_qtci
    return get_dm_qtci(h,v,nk=nk,tolerance=tolerance,**kwargs)


def _get_dm_triangle(h,v,nk=None,tolerance=None,T=0.,shell=None,**kwargs):
    """integration="triangle": linear simplex integration of the
    occupations on the uniform k-mesh, see dmtk.simplexdm"""
    from ..dmtk import simplexdm
    if nk is None: nk = simplexdm.default_nk
    ds = [(0,0,0)] + [d for d in v if tuple(d)!=(0,0,0)]
    return simplexdm.get_dm(h,ds,nk=nk,T=T,shell=shell,**kwargs)


# the density-matrix backends of the SCF loop, by the name integration=
# selects them with
dm_integrations = {
    "ed": _get_dm_ed, # exact diagonalization on the k-mesh
    "qtci": _get_dm_qtci, # triangle on cross-interpolated fields
    "triangle": _get_dm_triangle, # linear simplex integration of the step
    }


def get_integration_names():
    """Accepted values of integration= in get_dm and in the mean-field
    entry points that go through densitydensity (Vinteraction, hubbard)"""
    return list(dm_integrations)


def check_integration(integration):
    """Refuse an integration= that no backend implements, and return its
    canonical spelling"""
    integration = keywords.canonical(integration,dm_integrations) # any case
    if integration not in dm_integrations:
        raise ValueError("unknown integration %r for the mean-field density "
                "matrix; it must be one of %s"%(integration,
                    get_integration_names()))
    return integration


def get_dm(h,v,nk=None,integration="ed",tolerance=1e-6,**kwargs):
    """Get the density matrix.

    integration: one of get_integration_names().
    "ed" (default) computes it by exact diagonalization on a
    k-mesh (h.get_density_matrix), with nk defaulting to 1 if not given.
    "qtci" is the triangle integration below on a 2^R x 2^R mesh in 2D,
    the tetrahedron one on a 2^R x 2^R x 2^R mesh in 3D (nk rounded up
    to a power of two), whose band energies and band projectors
    are reconstructed from quantics cross interpolations instead of a
    diagonalization at every point, see qtcitk.densitymatrix_qtci.get_dm_qtci;
    it computes only the entries the mean field reads, and nk defaults to
    get_dm_qtci's own DEFAULT_NK if not given (nk=None is forwarded
    through rather than substituting a different, ED-only default here).
    "triangle" diagonalizes the same uniform mesh as "ed" but integrates
    the Fermi step exactly over the linearly interpolated bands (the linear
    tetrahedron method in 3D), see dmtk.simplexdm; it returns every entry
    of each direction. tolerance only applies to "qtci"; the other
    backends never see it, so nothing needs to know which kwargs are safe
    for which backend other than this function itself.

    shell: None, or for a Bogoliubov-de Gennes h at a filling the
    superscf.ShellFilling of its superscf.BdGFermiLevel. "ed" and
    "triangle" then fill the shell of levels at zero energy in part when
    the charge misses the requested one, so that a gapless
    state holds it; "qtci" does not use it. Without it the density matrix
    is the one of before."""
    integration = check_integration(integration)
    return dm_integrations[integration](h,v,nk=nk,tolerance=tolerance,
            **kwargs)



def get_mf(v,dm,has_eh=False,compute_anomalous=True,
        compute_normal=True,non_hermitian=False,**kwargs):
    """Get the mean field matrix.

    has_eh=True (BdG/Nambu Hamiltonian) delegates to superscf.get_mf_bdg,
    which combines the normal (Hartree+Fock) and anomalous (pairing)
    decoupling of the interaction into one self-contained step -- see its
    docstring for why both are needed. has_eh=False is the plain
    Hartree-Fock decoupling, get_mf_normal below, which takes a
    biorthogonal density matrix with non_hermitian=True."""
    if has_eh:
        if non_hermitian:
            raise NotImplementedError("the mean field of a non-Hermitian "
                    "Hamiltonian is only implemented for a normal-state "
                    "(non-Nambu) one")
        from .superscf import get_mf_bdg
        return get_mf_bdg(v,dm,compute_anomalous=compute_anomalous,
                compute_normal=compute_normal,**kwargs)
    else: return get_mf_normal(v,dm,non_hermitian=non_hermitian,**kwargs)




def get_mf_normal_core(v,dm,keys,term_ii,term_jj,term_ij,dag,
        compute_dd=True,add_dagger=True,compute_cross=True):
    """Shared normal (Hartree+Fock) mean-field accumulation loop for the
    density-density interaction, parameterized by the backend's term/
    dagger primitives so the numpy/numba engine (get_mf_normal) and the
    JAX engine (get_mf_normal_jax, in densitydensity_jax.py) share this
    control flow instead of each re-implementing it."""
    zero = dm[(0,0,0)]*0. # zero
    mf = {d: zero for d in keys} # initialize
    for d in keys: # loop over directions
        d2 = (-d[0],-d[1],-d[2]) # minus this direction
        # add the normal terms
        if compute_cross: # only density density terms
            m = term_ij(v[d],dm[d2]) # get matrix
            mf[d] = mf[d] + m # add normal term
            if add_dagger:
                mf[d2] = mf[d2] + dag(m) # add normal term
        if compute_dd: # density density terms
            m = term_ii(v[d],dm[(0,0,0)]) # get matrix
            mf[(0,0,0)] = mf[(0,0,0)] + m # add normal term
            m = term_jj(v[d2],dm[(0,0,0)]) # get matrix
            mf[(0,0,0)] = mf[(0,0,0)] + m # add normal term
    return mf


def get_mf_normal(v,dm,compute_dd=True,add_dagger=True,
        compute_cross=True,non_hermitian=False):
    """Get the mean field. non_hermitian=True takes dm as the biorthogonal
    density matrix of a non-Hermitian Hamiltonian, see
    get_mf_normal_biorthogonal"""
    if non_hermitian:
        return get_mf_normal_biorthogonal(v,dm,compute_dd=compute_dd,
                add_dagger=add_dagger,compute_cross=compute_cross)
    def dag(m): return m.T.conjugate()
    return get_mf_normal_core(v,dm,v.keys(),normal_term_ii,normal_term_jj,
            normal_term_ij,dag,compute_dd=compute_dd,
            add_dagger=add_dagger,compute_cross=compute_cross)


def get_mf_normal_biorthogonal(v,dm,compute_dd=True,add_dagger=True,
        compute_cross=True):
    """Hartree-Fock mean field from the biorthogonal density matrix of a
    non-Hermitian Hamiltonian (densitymatrix.biorthogonal_dm), whose
    expectation values <c^dag_i c_j> are those of Brody's biorthogonal
    quantum mechanics (arXiv:1308.2609, Eq. (27)).

    The Hartree terms and the Fock term of the bond d are those of
    get_mf_normal. What changes is the Fock term of the opposite bond -d:
    get_mf_normal writes it as the Hermitian conjugate of the term of d,
    which uses <c^dag_j c_i> = <c^dag_i c_j>^*, true for a Hermitian
    density matrix and not for a biorthogonal one. It is computed here
    from the density matrix instead, with normal_term_ji, which reduces to
    that conjugate when dm is Hermitian and v real. The mean field that
    comes out is not Hermitian in general."""
    zero = dm[(0,0,0)]*0.0
    mf = {d: zero for d in v.keys()} # initialize
    for d in v.keys(): # loop over directions
        d2 = (-d[0],-d[1],-d[2]) # minus this direction
        if compute_cross: # the Fock terms of d and of -d
            mf[d] = mf[d] + normal_term_ij(v[d],dm[d2])
            if add_dagger:
                mf[d2] = mf[d2] + normal_term_ji(v[d],dm[d])
        if compute_dd: # the Hartree terms
            mf[(0,0,0)] = mf[(0,0,0)] + normal_term_ii(v[d],dm[(0,0,0)])
            mf[(0,0,0)] = mf[(0,0,0)] + normal_term_jj(v[d2],dm[(0,0,0)])
    return mf




@jit(nopython=True,cache=True)
def get_dc_energy_jit(v,dm00,dmd):
    """Double-counting energy contribution of a single interaction key,
    jit function -- the O(n^2) inner loop of get_dc_energy, split out so it
    compiles like the other normal_term_*_jit functions in this module
    instead of running as a pure-Python double loop (previously ~0.2s on
    its own for a ~200-orbital system, called once per Vinteraction call
    but once per active exchange channel -- up to 4x -- for VJinteraction)."""
    n = v.shape[0]
    out = 0.0+0.0j
    for i in range(n): # loop
      for j in range(n): # loop
          out -= v[i,j]*dm00[i,i]*dm00[j,j]
          c = dmd[i,j] # cross term
          out += v[i,j]*c*np.conjugate(c) # add contribution
    return out


def electron_dimension(h):
    """Number of ELECTRON states per unit cell.

    `filling` is always a fraction of the electron states -- for a Nambu
    (BdG) Hamiltonian spectrum.normal_fermi4filling removes the electron-hole
    doubling before counting -- so the mu*N un-shift of a total energy has
    to use this, and not the Nambu-doubled h.intra.shape[0]."""
    n = h.intra.shape[0] # dimension of the Hamiltonian
    return n//2 if h.has_eh else n # undo the Nambu doubling


def get_dc_energy(v,dm,non_hermitian=False):
    """Compute double counting energy. non_hermitian=True takes dm as a
    biorthogonal density matrix, where the Fock product
    <c^dag_i c_j><c^dag_j c_i> is not |<c^dag_i c_j>|^2, and returns the
    real part of the complex double counting"""
    out = 0.0
    dm00 = dm[(0,0,0)]
    if non_hermitian:
        n = np.diag(dm00) # biorthogonal occupations, complex in general
        for d in v:
            d2 = (-d[0],-d[1],-d[2])
            out -= n@v[d]@n # Hartree, as in get_dc_energy_jit
            out += np.sum(v[d]*dm[d]*dm[d2].T) # Fock, without conjugation
        return out.real
    for d in v: # loop over interactions
        out += get_dc_energy_jit(v[d],dm00,dm[d])
    return out.real


def _contract(a,b):
    """sum_ij a_ij b_ij, for dense or scipy-sparse a and b"""
    from scipy.sparse import issparse
    if issparse(a): return a.multiply(b).sum()
    if issparse(b): return b.multiply(a).sum()
    return np.sum(np.asarray(a)*np.asarray(b))


def get_dc_energy_mf(mf,dm,has_eh=False):
    """Double counting of the mean field mf that the loop used, -<MF>/2,
    with <MF> = sum_d sum_ij mf[d]_ij dm[d]_ij and dm[d]_ij =
    <c^dag_i c_j> as h.get_density_matrix gives it.

    The mean field is linear in the density matrix and is the derivative
    of the interaction energy of the decoupling it comes from, so its
    expectation value counts that energy twice, and the band energy minus
    half of it is the energy of the decoupling. This holds for whatever
    part of the decoupling the loop kept (compute_cross, compute_dd,
    compute_normal, compute_anomalous) and for a named constraint, a
    projection on channels that the decoupling does not mix, so that the
    projected mean field is the derivative of the interaction energy of
    the projected density matrix. no_net_moment does not commute with the
    decoupling when the onsite exchange coupling is not the same on every
    site: a U that changes from site to site, or an exchange J whose sum
    over the neighbours changes from site to site (an open chain or a
    flake). So the loops also remove the net moment from the density
    matrix before they build the mean field (mfconstrains.dm_projection),
    and the mean field is the derivative of the interaction energy of the
    projected density matrix in that case too. Before, only the mean field
    was projected, the converged state was the stationary point of no
    functional, and this energy failed Hellmann-Feynman by 1.9e-3 for a U
    that changes from site to site on a 6-site chain in a Zeeman field of
    1, and by 5.8e-4 for U=2 with J1=0.4 on an open 6-site chain with a
    Rashba coupling of 0.3 and an exchange field (0.2,0.1,0.6), at filling
    5/12. Now the two miss by 1e-10 and 5e-9, the size of the finite
    difference. For
    the full decoupling it equals get_dc_energy (plus
    superscf.get_dc_energy_anomalous for a Nambu dm).

    For a Nambu (has_eh) dm the normal part is read from the electron
    block and the pairing part from the (0,1) block, as get_dc_energy and
    superscf.get_dc_energy_anomalous read them: the hole block holds the
    same normal part again and the (1,0) block the complex conjugate of
    the (0,1) one. For the biorthogonal density matrix of a non-Hermitian
    Hamiltonian <MF> is complex, and its real part is taken, as
    get_dc_energy does. mf and dm can be dense or scipy-sparse; an entry
    or a direction the density matrix does not hold counts as zero, so a
    sparse density matrix has to hold every entry the mean field has,
    which the loops that compute only the entries the decoupling reads
    do."""
    if has_eh: from ..superconductivity import get_eh_sector
    out = 0.0
    for d in mf: # loop over directions
        r = dm.get(tuple(d),None)
        if r is None: continue # no density matrix in this direction
        m = mf[d]
        if has_eh:
            out += _contract(get_eh_sector(m,i=0,j=0),
                    get_eh_sector(r,i=0,j=0)) # normal part
            out += _contract(get_eh_sector(m,i=0,j=1),
                    get_eh_sector(r,i=0,j=1)) # pairing part
        else: out += _contract(m,r)
    return -np.real(out)/2.



from .mfconstrains import obj2mf, record_loop_shift

mf_file = "MF.pkl" 

stop_file = "STOP" # a file of this name in the working directory stops the loop


class _ManualStop(Exception):
    """A STOP file ended a solver of generic_densitydensity inside its own
    iterations; scf is the iterate it was evaluating and residual its
    error"""
    def __init__(self,scf,residual):
        super().__init__("the mean-field loop was stopped by a STOP file")
        self.scf, self.residual = scf, residual


def manual_stop(scf,ite,residual):
    """The SCF object of a loop stopped by a STOP file in the working
    directory: its current iterate, marked as not converged, as a loop
    that reaches maxiter is, so that the public entry points raise
    MeanFieldConvergenceError on it. Before, a STOP file put the incoming
    guess back as the output of the iteration, so the loop saw no change
    and reported convergence on an unconverged iterate"""
    scf.converged = False # a manual stop is not convergence
    scf.held_by = "stop_file" # for the message of the error
    scf.iterations, scf.residual = ite, residual # for the error
    print("The loop was stopped by a STOP file, without convergence")
    return scf


@mean_field_names
def generic_densitydensity(h0,mf=None,mix=None,v=None,nk=8,solver="plain",
        tol=None,callback_mf=None,callback_dm=None,
        load_mf=False,compute_cross=True,compute_dd=True,verbose=1,
        compute_anomalous=True,compute_normal=True,info=False,
        maxiter=1000,
        T=None, # temperature, see convergence.loop_temperature
        integration="ed", # one of get_integration_names()
        tolerance=1e-6, # qtci-only: crossinterpolate2 convergence tolerance
        callback_h=None,fermi_level=None,dm_and_fermi=None,write=None,
        project_dm=None,**kwargs):
    """Perform the SCF mean field

    mix: the linear-mixing factor. solver="plain" and solver="linear"
    (scipy's linearmixing, the same step) mix with it (0.6 when not
    given), and solver="broyden_mixing" uses it as the mixing factor
    of its linear warm-up phase (broyden_mixing_solve's lam, whose own
    default applies when not given). The other scipy solvers ("krylov",
    "anderson", "broyden1") have no use for it, and warn when it is
    given.

    write: False keeps the converged mean field out of MF.pkl in the
    working directory. load_mf=True starts from an MF.pkl already there
    when no mf is given and its shape fits; the default False never reads
    it, so a result does not depend on the working directory.

    fermi_level: None, or an object that sets the chemical potential of
    each Hamiltonian from one extra unknown x of the loop, such as
    superscf.BdGFermiLevel: fermi_level.shift(h,x) before the density
    matrix, then fermi_level.step(x,dm) gives the x of the next iteration
    and leaves a charge error in fermi_level.error. The plain loop takes
    that step and holds its size, fermi_level.residual, to maxerror
    together with the change of the mean field; the other solvers take x
    as the last entry of their vector, so their fixed point has the step
    at rest, and call fermi_level.step(x,dm,adaptive=False), a step that
    depends on x and dm alone, since they fit a model of that map.

    dm_and_fermi: None, or a function of (h,v) that gives the density
    matrix and the Fermi level of h from one diagonalization, see
    densitydensity. The Hamiltonian of the iteration is then shifted by
    that Fermi level after the density matrix, which is the same as
    shifting it before, since a constant shift moves the eigenvalues and
    keeps the eigenvectors.

    project_dm: None, or the projection of the density matrix that goes
    with the constraints of the caller (mfconstrains.dm_projection),
    applied to the density matrix before the mean field is built from it,
    and only there: scf.dm stays the density matrix of the Hamiltonian."""
    integration = keywords.canonical(integration,dm_integrations) # any case
    coupling = largest_coupling(density=[v]) # the unit without any hopping
    unit = energy_unit(h0,coupling) # makes a charge an energy, for tol
    tol = loop_tol(tol,h0,coupling)
    T = loop_temperature(T,unit)
    if fermi_level is not None: fermi_level.unit = unit # the same one
    maxerror = tol # the convergence threshold of the loop
    write = filewrite.resolve(write,True) # the call, else the global switch
    reject_leftover_kwargs(kwargs)
    if verbose>1: info=True
#    if not h0.check_mode("spinless"): raise # sanity check
    h1 = h0.copy() # initial Hamiltonian
    h1 = h1.get_dense()
    if integration=="qtci": # its mesh has a power of two of points
        from ..qtcitk.densitymatrix_qtci import loop_exponent
        nk = 2**loop_exponent(h1,nk)
    h1.nk = nk # store the number of kpoints
    h1.temperature = T # and the smearing, which observables read it at
    h1.filling = h1.filling_nk = None # set by the caller at a held filling
    h1.simplex_filling = None # and after a loop with simplex weights
    h1.loop_terms = None # nor what a sum of loops left in the start
    h1.holds_filling = None # set by the caller too, which knows mu
    h1.integration = integration # how the density matrix is summed
    if mf is None: # no mean field given
        if load_mf: mf = load_cached_mf(h0) # MF.pkl, if it fits
        if mf is None: mf = random_hermitian_guess(v,h1.intra.shape,scale=unit)
    elif type(mf)==str:
        from ..meanfield import guess
        mf = guess(h0,mode=mf,coupling=coupling) # overwrite
    else: pass # assume that it is a valid mf
    mf = obj2mf(mf,h0) # convert to MF
    ii = 0
    fs.rmfile(stop_file) # remove stop file
    hop0 = hamiltonian2dict(h1) # create dictionary
    # the projection of the density matrix takes the mean over every site,
    # and "qtci" computes only the entries the mean field reads; the other
    # backends compute the onsite block of every site anyway
    qtci_onsite = dict()
    if project_dm is not None and integration=="qtci":
        qtci_onsite = dict(onsite_blocks=True)
    def f(mf,x=0.,h=h1):
      """Function to minimize; x is the unknown of fermi_level"""
#      print("Iteration #",ii) # Iteration
      # Shallow copy, not h1.copy() (== deepcopy): set_hoppings on the very
      # next line goes through multicell.set_dictionary, which REBINDS
      # h.intra and h.hopping to freshly .copy()d matrices -- so nothing
      # deep-copied here would have survived anyway. Deep-copying the whole
      # Hamiltonian *and its geometry* every iteration only to overwrite
      # intra/hopping immediately is O(N^2) of thrown-away memory traffic.
      # `data` gets its own dict so per-iteration caches are not shared.
      # Each iteration still returns a DISTINCT Hamiltonian object, so
      # nothing about aliasing changes (the non-plain solver branch below
      # keeps two SCF objects alive at once, and reusing one buffer would
      # have broken that). Residual: a callback_h that mutates h.geometry
      # in place would now leak across iterations -- this loop only ever
      # reads the geometry.
      h = copy(h1)
      h.data = dict(h1.data)
      hop = update_hamiltonian(hop0,mf) # add the mean field to the Hamiltonian
      set_hoppings(h,hop) # set the new hoppings in the Hamiltonian
      if callback_h is not None:
          h = callback_h(h) # callback for the Hamiltonian
      if fermi_level is not None: h = fermi_level.shift(h,x)
      t0 = time.perf_counter() # time
      if dm_and_fermi is not None: # one diagonalization for both
          dm,fermi = dm_and_fermi(h,v)
          if verbose>1: print("Fermi energy",fermi)
          h.fermi = fermi
          h.shift_fermi(-fermi) # the Hamiltonian at its Fermi level
      else:
          # get_dm itself decides which kwargs (e.g. tolerance) are safe
          # to forward to which backend, so this call never needs to know
          dm = get_dm(h,v,nk=nk,T=T,integration=integration,
                  tolerance=tolerance,
                  shell=getattr(fermi_level,"shell",None),
                  **qtci_onsite) # see BdGFermiLevel
      if callback_dm is not None:
          dm = callback_dm(dm) # callback for the density matrix
      t1 = time.perf_counter() # time
      # return the mean field, of the projected density matrix if the
      # constraints ask for it (mfconstrains.dm_projection)
      dm_mf = dm if project_dm is None else project_dm(dm)
      mf = get_mf(v,dm_mf,compute_cross=compute_cross,compute_dd=compute_dd,
              has_eh=h0.has_eh,compute_anomalous=compute_anomalous,
              compute_normal=compute_normal,non_hermitian=h0.non_hermitian)
      if callback_mf is not None:
          mf = callback_mf(mf) # callback for the mean field
      t2 = time.perf_counter() # time
      if verbose>1: print("Time in density matrix = ",t1-t0) # Difference
      if verbose>1: print("Time in the normal term = ",t2-t1) # Difference
      scf = SCF() # create object
      scf.hamiltonian = h # store
      scf.hamiltonian.V = v # store the interaction object
#      h.check() # check the Hamiltonian
      scf.hamiltonian0 = h0 # store
      scf.mf = mf # store mean field
      scf.dm = dm # store density matrix
      scf.v = v # store interaction
      scf.tol = maxerror # maximum error
      scf.energy_unit = unit # see convergence.charge_tol
      if fermi_level is not None: # the step of the chemical potential
          # the other solvers need a map of their vector alone, so the
          # adaptive gain of the step is only for the plain loop
          scf.x = x
          scf.x_next = fermi_level.step(x,dm,adaptive=(solver=="plain"))
          scf.charge_error = fermi_level.error
          # the step and the charge itself, |N-N0|, are both held to
          # maxerror (BdGFermiLevel.charge_miss)
          scf.fermi_residual = max(fermi_level.residual,
                  fermi_level.charge_miss(maxerror))
      return scf
    if solver=="plain":
      if mix is None: mix = 0.6 # default linear mixing, see mean_field_survey.md
      do_scf = True
      ite = 0 # start counter
      nsites = number_of_sites(h1) # the check is per site
      x = 0. # the unknown of fermi_level
      while do_scf:
        scf = f(mf,x) # new vector
        mfnew = scf.mf # new vector
        t0 = time.perf_counter() # time
        diff = diff_mf(mfnew,mf,nsites) # change per site
        if fermi_level is not None: # the charge is held as well
            diff = max(diff,scf.fermi_residual)
            x = scf.x_next # an already damped step
        mf = mix_mf(mfnew,mf,mix=mix) # mix mean field
        if callback_mf is not None: # redefine mean-field if necessary
            mf = callback_mf(mf) # callback for the mean field
        t1 = time.perf_counter() # time
        if verbose>1: print("Time in mixing",t1-t0)
        if verbose>0: 
            print("ERROR in the SCF cycle",ite,diff)
        if diff<maxerror: 
            scf = f(mfnew,x) # last iteration, with the unmixed mean field
            # the charge of this last density matrix is checked again: it
            # is computed at the next x, which a mean field that has
            # stopped moving leaves within the tolerance, and the loop
            # goes on otherwise
            if fermi_level is None or scf.fermi_residual<maxerror:
                scf.converged = True # converged
                scf.iterations, scf.residual = ite, diff # as reached
                if write: inout.save(scf.mf,mf_file) # save the mean field
                return scf
            x = scf.x_next
        if os.path.exists(stop_file): # stopped by hand, see manual_stop
            return manual_stop(scf,ite,diff)
        if maxiter is not None: # maximum number of iterations reached
            if ite>=maxiter:
                scf.converged = False # no convergence
                scf.iterations, scf.residual = ite, diff # for the error
                print("No convergence has been reached in",maxiter,"iterations, stopping")
                return scf # return
        ite += 1 # increase number of iterations
    else: # use different solvers
        scf = f(mf) # perform one iteration
        fmf2a_mf = get_mf2array(scf) # convert MF to array
        fa2mf_mf = get_array2mf(scf) # convert array to MF
        # with a fermi_level, its unknown is the last entry of the vector,
        # and the entry of the new vector is its step
        if fermi_level is None:
            fmf2a, fa2mf = fmf2a_mf, fa2mf_mf
            def fscf(a): return f(fa2mf(a))
            def fnew(scf1): return fmf2a(scf1.mf)
        else:
            def fmf2a(mf,x=0.): return np.append(fmf2a_mf(mf),x)
            def fa2mf(a): return fa2mf_mf(a[:-1])
            def fscf(a): return f(fa2mf(a),a[-1])
            def fnew(scf1): return fmf2a(scf1.mf,scf1.x_next)
        # the norm in which the solver holds the residual to maxerror, see below
        def norm(d):
            if solver=="broyden_mixing": return np.linalg.norm(d)
            return np.max(np.abs(d))
        def fsol(x): # define the function to solve
            scf1 = fscf(x) # compute function
            xn = fnew(scf1) # new vector
            diff = x - xn # difference vector
            if norm(diff)<best["residual"]: # false for a nan
                best["residual"],best["x"] = norm(diff),np.array(x)
            if verbose>0:
                print("ERROR",norm(diff))
                print()
            if os.path.exists(stop_file): # stopped by hand, see manual_stop
                raise _ManualStop(scf1,norm(diff))
            return x - xn # return vector
        x0 = fnew(scf) # initial guess
        best = dict(x=x0,residual=np.inf) # the iterate closest to a solution
        if mix is not None and solver not in ("broyden_mixing","linear"):
            # as densitydensity_jax warns for its own non-mixing solvers
            warnings.warn("mix=%r has no effect for solver=%r (only "
                    "solver=\"plain\", solver=\"linear\" and "
                    "solver=\"broyden_mixing\" use linear mixing)"%(mix,solver),stacklevel=2)
        # these methods do seem too efficient, but lets have them anyway.
        # Every loop is held to the same number, maxerror, but each one
        # measures the residual in its own norm. The scipy solvers stop
        # when the largest entry of fsol is below f_tol (the max-norm over
        # the real and imaginary parts of every entry), broyden_mixing when
        # the L2 norm of the same vector is below tol, and the plain loop
        # when diff_mf, the modulus of the change summed over the entries
        # and the directions and divided by the number of sites ns, is
        # below maxerror. So for one entry of an n x n matrix that changes
        # by delta the plain loop reads delta/ns and the other two delta,
        # and for every entry of nd directions changing by delta (real and
        # imaginary) the plain loop reads nd sqrt(2) delta n^2/ns, scipy
        # delta and broyden_mixing delta sqrt(2 nd) n. scf.converged says
        # that the loop met maxerror in its own norm, and scf.residual below
        # is in that norm too, so that the message of a loop that did not
        # converge compares the two. Before, krylov and anderson used the
        # scipy default (6e-6) and broyden1 and linear 100*maxerror, while
        # the loop was marked converged, so a BdG state stopped short of
        # its charge was told it had no gap
        # the scipy solvers stop at maxiter iterations of their own, and
        # raise NoConvergence there, and an iteration that diverges overflows
        # inside their line search (OverflowError). The iterate with the
        # smallest residual is kept in both cases, and the residual check
        # below then says the loop did not converge, as it does for the plain
        # loop and broyden_mixing. Without maxiter they ran up to scipy's
        # 100*(x.size+1) iterations whatever was asked
        sp_kwargs = dict(f_tol=maxerror/unit)
        if maxiter is not None: sp_kwargs["maxiter"] = maxiter
        from scipy.optimize import NoConvergence
        def run_scipy(solve,fun,x0,**kwargs):
            # in units of the hopping, scipy has steps of absolute size inside
            try: return unit*solve(lambda y: fun(unit*y)/unit,x0/unit,
                    **kwargs,**sp_kwargs)
            except (NoConvergence,OverflowError): return best["x"]
        try: # a STOP file ends the solver at the iterate it evaluates
            if solver=="krylov":
                from scipy.optimize import newton_krylov
                x = run_scipy(newton_krylov,fsol,x0,rdiff=1e-3) # use the solver
            elif solver=="anderson":
                from scipy.optimize import anderson
                x = run_scipy(anderson,fsol,x0) # use the solver
            elif solver=="broyden1":
                from scipy.optimize import broyden1
                x = run_scipy(broyden1,fsol,x0) # use the solver
            elif solver=="linear":
                # scipy's linearmixing steps x -> x - alpha*F(x) with the
                # Jacobian taken as -1/alpha, the convention of F(x)=g(x)-x.
                # fsol is x-g(x), whose Jacobian is close to +1, so with
                # scipy's default (positive) alpha every step went away from
                # the fixed point and the error grew until it overflowed.
                # alpha=-mix makes the step x + mix*(g(x)-x), the plain loop
                from scipy.optimize import linearmixing
                if mix is None: mix = 0.6 # as the plain loop
                x = run_scipy(linearmixing,fsol,x0,alpha=-mix)
            elif solver=="broyden_mixing":
                # regularized, limited-memory multisecant Broyden mixing
                # (arXiv:0801.3098) -- see scftk/broydenmixing.py's
                # module docstring for the algorithm. fsol(x)=x-F(x), so
                # F(x)=x-fsol(x) recovers the step_vec(x)->x_new convention
                # broyden_mixing_solve expects.
                from .broydenmixing import broyden_mixing_solve
                step_vec = lambda x: x - fsol(x)
                bm_kwargs = dict(tol=maxerror, verbose=verbose, unit=unit)
                if maxiter is not None: bm_kwargs["maxiter"] = maxiter
                # mix is the linear-mixing factor, which for this solver is
                # the one of its warm-up phase
                if mix is not None: bm_kwargs["lam"] = mix
                x, ite, converged = broyden_mixing_solve(step_vec, x0, **bm_kwargs)
                if not converged:
                    print("No convergence has been reached in",ite,
                            "iterations, stopping")
            else: # unrecognised solver
                raise ValueError("unknown solver; the accepted ones are 'plain', "
                        "'krylov', 'anderson', 'broyden1', 'linear' and "
                        "'broyden_mixing'")
        except _ManualStop as stop:
            return manual_stop(stop.scf,None,stop.residual)
        scf = fscf(x) # compute the SCF with the solution
        scf.residual = norm(x - fnew(scf)) # reached error
        if solver=="broyden_mixing":
            scf.converged = converged # store convergence flag
            scf.iterations = ite
        else: # the scipy solvers, stopped by maxiter or converged
            # the residual of the last evaluation, at the tolerance the
            # solver was given (fsol of x is evaluated once more above)
            scf.converged = bool(scf.residual<=maxerror)
        scf.error = maxerror # store the error
        if write: inout.save(scf.mf,mf_file) # save the mean field
        return scf # return the mean field


def get_mf2array(scf):
    """Function to transform the mean field in an array"""
    nt = len(scf.mf) # number of terms in the dictionary
    n = scf.mf[(0,0,0)].shape[0]
    def fmf2a(mf):
        #print(mf[(0,0,0)].real)
        out = [mf[key].real for key in mf] # to plain array
        out += [mf[key].imag for key in mf] # to plain array
        out = np.array(out)
#        print(out.shape)
        out = out.reshape(nt*n*n*2) # reshape
        return out
    return fmf2a # return function

def get_array2mf(scf):
    """Function to transform an array into a mean field"""
    ds = [key for key in scf.mf] # store keys
    nt = len(scf.mf) # number of terms in the dictionary
    n = scf.mf[(0,0,0)].shape[0] # size
    def fa2mf(a):
        a = a.copy().reshape((2*nt,n*n)) # reshape array
        mf =  dict()
        #print(a.shape)
        for i in range(len(ds)):
            d = ds[i]
            m = a[i,:] + 1j*a[i+nt,:] # get matrix
            mf[d] = m.reshape((n,n)) # store
        return mf
    return fa2mf # return function


@chemical_potential_names
@mean_field_names
def densitydensity(h,filling=0.5,fermi=None,verbose=0,use_jax=False,**kwargs):
    """Function for density-density interactions"""
    mu = fermi # the fixed chemical potential, None finds it from filling
    from ..checkclass import is_iterable
    if is_iterable(filling): # see VJinteraction's docstring
        raise NotImplementedError("A per-site (array) filling is only "
                "supported by VJinteraction (h.get_mean_field_hamiltonian "
                "with integration=\"ed\" or \"kpm\") for a spinful Hamiltonian; "
                "this density-density engine (Vinteraction, hubbard, SzSz, "
                "SxSx, SySy) "
                "takes a single scalar filling, got %r" % (filling,))
    if use_jax:
        require_hermitian(h,"use_jax=True")
        refuse_embedding(h,"use_jax=True")
        from .densitydensity_jax import densitydensity_jax
        return densitydensity_jax(h,filling=filling,fermi=mu,verbose=verbose,
                **kwargs)
    # one temperature for the Fermi level here and for the loop below
    T = loop_temperature(kwargs.get("T"),energy_unit(h,
            largest_coupling(density=[kwargs.get("v")])))
    kwargs["T"] = T
    integration = kwargs.get("integration","ed") # density-matrix backend
    integration = check_integration(integration)
    kwargs["integration"] = integration # canonical, for the loop below
    if integration!="ed": refuse_embedding(h,"integration=\""+integration+"\"")
    if integration=="qtci": require_hermitian(h,"integration=\"qtci\"")
    if integration=="triangle":
        from ..dmtk import simplexdm
        simplexdm.check_hamiltonian(h,"integration=\"triangle\"")
    h = h.get_multicell()
    h = h.get_dense()
    from ..spectrum import normal_fermi4filling
    def search(h,filling):
        """Fermi level that holds `filling` in h, with the count of the
        integration in use. T, because the density matrix below is built
        with the Fermi-Dirac weight at this same T: a Fermi level located
        by a T=0 eigenvalue count would hold a different number of
        electrons than `filling` asks for. For a Bogoliubov-de Gennes h
        each of them counts the normal state"""
        if integration=="qtci":
            # on the triangles of the reconstructed mesh get_dm_qtci
            # integrates on, which also keeps the eigenpairs for it
            from ..qtcitk.densitymatrix_qtci import get_fermi4filling_qtci
            return get_fermi4filling_qtci(h,filling,nk=h.nk,T=T,
                    tolerance=kwargs.get("tolerance",1e-6),keep_mesh=True)
        elif integration=="triangle":
            # on the simplices the density matrix is integrated on, where
            # the charge is a continuous function of the Fermi level, so
            # the density matrix holds exactly the requested filling. The
            # search keeps its mesh (band energies, eigenvectors and
            # simplices) for the density matrix of h shifted by this level,
            # which follows, see dmtk.simplexdm._last_search
            from ..dmtk import simplexdm
            return simplexdm.get_fermi4filling(h,filling,nk=h.nk,T=T,
                    keep_mesh=True)
        # a filling between two whole numbers of states is held as a
        # fractional charge (spectrum.get_fermi_energy_T). For a Nambu h
        # this search gives the compressibility alone, a difference of two
        # rounded counts, see spectrum.bdg_start
        else: return normal_fermi4filling(h,filling,nk=h.nk,T=T,
                fractional=not h.has_eh)
    # a Bogoliubov-de Gennes h at a filling: the Fermi level is found on
    # the charge of the paired state, as an offset from the one of the
    # normal state that the loop converges together with the mean field
    # (superscf.BdGFermiLevel)
    fermi_level = None
    if mu is None and h.has_eh:
        from .superscf import BdGFermiLevel
        from ..spectrum import bdg_start # holds the fraction, see there
        fermi_level = BdGFermiLevel(h,filling,search,T=T,
                start=lambda hh,f: bdg_start(hh,f,nk=hh.nk,T=T))
    # a normal Hamiltonian at a filling, with the density matrix of
    # exact diagonalization: the eigenvalues that give the density matrix
    # give the Fermi level too, so each iteration diagonalizes once and not
    # twice (the search, then the density matrix of the shifted h). The
    # spinful loop does the same, see scftk.spinspin
    dm_and_fermi = None
    if (mu is None and not h.has_eh and integration=="ed"
            and isinstance(kwargs.get("v",None),dict)):
        from ..densitymatrix import full_dm_accumulate_sparse_with_fermi
        def dm_and_fermi(h,v):
            ds = [(0,0,0)] + [d for d in v if tuple(d)!=(0,0,0)]
            pairs = dm_sparse_pairs(v,ds,h.intra.shape[0],
                    has_spin=h.has_spin)
            return full_dm_accumulate_sparse_with_fermi(h,pairs,filling,
                    nk=h.nk,delta=T,search_T=T)
    def callback_h(h):
        """Set the filling"""
        if fermi_level is not None: pass # shifted by fermi_level instead
        elif dm_and_fermi is not None: pass # shifted after its density matrix
        elif mu is None:
          fermi = search(h,filling)
          if verbose>1: print("Fermi energy",fermi)
          h.fermi = fermi
          h.shift_fermi(-fermi) # shift by the fermi energy
        else: h.shift_fermi(-mu) # shift by mu
        return h
    scf = generic_densitydensity(h,callback_h=callback_h,verbose=verbose,
            fermi_level=fermi_level,dm_and_fermi=dm_and_fermi,**kwargs)
    if fermi_level is not None: # the charge of the paired state, N-N0
        scf.charge_error = fermi_level.error
        scf.fermi_held = fermi_level.held # what held its offset, if any
    # Now compute the total energy
    h = scf.hamiltonian
    # scf.dm is user-visible, while the loop above only ever computed the
    # entries the mean field reads (see get_dm's sparse branch) -- a small
    # fraction of each off-diagonal direction's matrix for a large system,
    # and eventually of the onsite one too. Recompute it in full once here,
    # exactly as spinspin._run_anisotropic_scf does at the end of its own
    # loop; only for the paths that actually went sparse (a dense recompute
    # would defeat the point of any other integrator)
    ds = [(0,0,0)] + [d for d in scf.v if d!=(0,0,0)] # every direction
    # whether the loop held one filling or ran at a given chemical
    # potential, for the dressed responses (chitk.channelchi.holds_number);
    # with or without Nambu, and at T=0 too
    h.holds_filling = None if np.ndim(filling)>0 else (mu is None)
    from .superscf import record_loop_state
    record_loop_state(h,scf.tol) # a condensate or not, an energy cut or not
    if mu is None and not h.has_eh and T is not None and \
            (T>0. or integration!="ed"):
        # the filling the loop held, read back by the readouts
        # (temperaturetk.occupations), before scf.dm so that scf.dm is what
        # h.get_density_matrix gives. A loop of "ed" at T=0 rounds the
        # count, so it did not hold a fraction and keeps no filling
        h.filling,h.filling_nk = filling,h.nk
    if integration=="qtci": # for the readouts too, as the filling
        h.integration_tolerance = kwargs.get("tolerance",1e-6)
    if integration=="ed" and not h.has_eh:
        scf.dm = h.get_density_matrix(ds=ds,nk=h.nk,T=T)
    elif integration=="qtci":
        # get_dm_qtci left every entry the mean field does not read at
        # zero. Recomputed with the same construction, on the same mesh
        from ..qtcitk.densitymatrix_qtci import full_dm_qtci
        scf.dm = full_dm_qtci(h,ds,nk=h.nk,T=T,
                tolerance=kwargs.get("tolerance",1e-6))
    # integration="triangle" already computed every entry of every
    # direction in the last iteration, on the same simplices
    if not h.has_eh and integration in ("triangle","qtci"):
        # the filling the simplices count, which the points of the mesh do
        # not hold, and by which the readouts recognize the state of a
        # loop at a given chemical potential
        # (temperaturetk.occupations.loop_simplex, readout_nk)
        h.simplex_filling = float(np.trace(scf.dm[(0,0,0)]).real)/\
                electron_dimension(h)
    # the convergence contract: the returned density matrix holds the
    # requested charge to tol in total, see scftk/convergence.py
    from .convergence import record_charge, dm_charge, check_charge, mesh_size
    record_charge(scf, dm_charge(scf.dm, has_eh=h.has_eh),
            None if mu is not None else filling*electron_dimension(h),
            T=T, nkpoints=mesh_size(h.nk,h.dimensionality),
            engine="paired" if h.has_eh else
            "exact" if integration=="ed" else integration)
    if fermi_level is not None:
        check_charge(scf, fermi_level.cause(scf.tol),
                fermi_level.held_message())
    else: check_charge(scf)
    # the band energy of h, which is shifted by its Fermi level, so this is
    # the expectation value of H - mu N
    if integration=="qtci":
        # with the triangle weights at T=0 on the same reconstructed mesh
        # as scf.dm
        from ..qtcitk.densitymatrix_qtci import band_energy_qtci
        etot = band_energy_qtci(h,nk=h.nk,
                tolerance=kwargs.get("tolerance",1e-6))
        # scf.dm above and this energy reused the eigenpairs of the last
        # Fermi search, which are not needed past this point
        from ..qtcitk.densitymatrix_qtci import forget_search
        forget_search()
    elif integration=="triangle":
        # the band energy of the linear bands on the same simplices, with
        # the step at the Fermi level, as "ed" and "qtci" sum it
        from ..dmtk import simplexdm
        etot = simplexdm.band_energy(h,nk=h.nk)
    else:
        etot = loop_band_energy(h)
    if fermi_level is not None:
        # the change of the band energy made by the fill of the shell of a
        # gapless state, (1/2) Tr H (rho_filled - rho), zero when it does
        # not fill, so that the energy is the step band energy above
        # otherwise and continuous where the fill starts
        # (superscf.ShellFilling)
        etot += fermi_level.shell.correction
    if mu is None:
        # add back mu N with N the requested charge, filling times the
        # number of electron states (electron_dimension, not the
        # Nambu-doubled h.intra.shape[0]), for every integration. This is
        # the charge the density matrix holds: in a normal state to 1e-12
        # for "triangle" and to the interpolation tolerance for "qtci", and
        # in a superconductor to the tolerance of the loop, since its Fermi
        # level is found on the charge of the paired state
        # (superscf.BdGFermiLevel). So the energy is <H> at that charge.
        # When the step of the Fermi level gives up (a state without a gap
        # on the mesh) the charge is not held, and this is Omega + mu N0,
        # which differs from <H> by mu (N - N0), with N - N0 in
        # scf.charge_error.
        # Before, the Fermi level of a superconductor came from the normal
        # state, the paired state held another charge (0.606 instead of
        # 0.600 for U=-2 at filling 0.3 on the square lattice), and this
        # was Omega + mu N0 rather than <H> (future_development/
        # tetrahedron_density_matrix.md)
        etot += h.fermi*electron_dimension(h)*filling
    # the double counting of the mean field the loop used, after
    # compute_cross, compute_dd, compute_normal, compute_anomalous and the
    # constraints, normal and pairing parts (get_dc_energy_mf). Before,
    # this was the double counting of the full decoupling of the density
    # matrix, which put the energy off by the term a flag switched off
    # (7.08 for compute_dd=False on a 6-site chain), and by 2 E_c - <H>
    # with a constraint that removes what h0 keeps (0.43 for no_magnetism
    # in a Zeeman field of 0.5)
    if etot is not None: # None for an embedded cell, which has no energy
        etot = np.real(etot + get_dc_energy_mf(scf.mf,scf.dm,has_eh=h.has_eh))
    scf.total_energy = etot
    if fermi_level is not None: # the shift of the chemical potential of a
        fermi_level.shell.move_fermi(h) # filled shell, after the energy
        scf.shell = fermi_level.shell # its fill, fired, mu and correction
    record_loop_shift(h,mu) # after every shift of h, see obj2mf
    if verbose>1:
      print("##################")
      print("Total energy",etot)
      print("##################")
    return scf




@mean_field_names
def hubbard(h,U=1.0,constraints=[],**kwargs):
    """Wrapper to perform a Hubbard model calculation"""
    h = h.copy() # copy Hamiltonian
    h.turn_multicell() # multicell Hamiltonian
    U = obj2geometryarray(U,h.geometry) # redefine as array 
    reject_spinless_U(h,U) # the same refusal as Vinteraction
    n = len(h.geometry.r) # number of spinless sites
    if h.has_spin:
      zero = np.zeros((2*n,2*n),dtype=np.complex128)
      for i in range(n): zero[2*i,2*i+1] = U[i] # Hubbard interaction
    else: 
      zero = np.zeros((n,n),dtype=np.complex128)
      n = len(h.geometry.r) # number of spinless sites
      for i in range(n): zero[i,i] = U[i] # Hubbard interaction
    v = dict() # dictionary
    v[(0,0,0)] = zero 
    require_one_orbital_per_site(h,v)
    callback_mf = None
    from . import mfconstrains
    if constraints:
        def callback_mf(mf):
            """Put the constraints in the mean field if necessary"""
            mf = mfconstrains.enforce_constrains(mf,h,constraints)
            return mf
    if h.has_spin:
      # and the projection of the density matrix that no_net_moment needs
      return densitydensity(h,v=v,callback_mf=callback_mf,
              project_dm=mfconstrains.dm_projection(h,constraints),**kwargs)
    else:
      return densitydensity(h,v=v,compute_cross=False,
              callback_mf=callback_mf,**kwargs)


# The old scftypes.selfconsistency interface, which this function is now
# aliased to (scftypes.py: `from .meanfield import Vinteraction as
# selfconsistency`). None of these names exist in the current signature, so
# they used to travel down the call chain and be dropped in silence -- a
# call like selfconsistency(h,g=1.0,mode="U") ran with U=0, i.e. no
# interaction at all, while looking like a Hubbard calculation.
legacy_selfconsistency_kwargs = {
  "g": "the interaction strength: pass U= for the local Hubbard term, or "
       "V1=/V2=/V3=/Vr= for the intersite ones",
  "mode": "the interaction channel is now chosen by which of U/V1/V2/V3/Vr "
          "you pass, not by a mode string",
  "vfun": "a distance dependent interaction is now passed as Vr=f(r1,r2)",
  "vc": "the interaction strength: see U/V1/V2/V3/Vr",
  }


# The three refusals below are shared with the KPM engine
# (densitydensity_kpm.py), so that both spell them the same way.

def reject_leftover_kwargs(kwargs):
    """Raise on the keywords left over at the end of a mean-field call
    chain: nobody consumed them, and they used to be dropped in silence (a
    misspelled filling= would run with the default)"""
    if len(kwargs)>0:
        raise TypeError("unexpected keyword argument(s) "
          +str(sorted(kwargs))+" in the mean-field calculation; nothing "
          +"in the call chain consumes them, so they would be ignored")


def reject_legacy_kwargs(kwargs):
    """Refuse the keywords of the old scftypes.selfconsistency interface
    (see legacy_selfconsistency_kwargs), and return the keywords with the
    old spelling nkp of the k-mesh renamed to nk"""
    from ..utilities import rename_kwarg
    kwargs = rename_kwarg(kwargs,"nkp","nk") # the old spelling of the k-mesh
    legacy = [k for k in kwargs if k in legacy_selfconsistency_kwargs]
    if len(legacy)>0:
        msg = "".join(["\n  "+k+": "+legacy_selfconsistency_kwargs[k]
                        for k in sorted(legacy)])
        raise TypeError("keyword argument(s) "+str(sorted(legacy))+" belong "
          +"to the old scftypes.selfconsistency interface and have no "
          +"effect here -- a call that passes them silently runs with no "
          +"interaction at all. The current spellings are:"+msg)
    return kwargs


def reject_spinless_U(h,U):
    """Refuse a local Hubbard U (an array over the sites) on a spinless
    Hamiltonian: the on-site Hubbard term is the up-down density-density
    interaction, so it has no meaning without spin, and it used to be
    built and then quietly dropped"""
    if not h.has_spin and np.max(np.abs(U))>0.0:
        raise ValueError("a local Hubbard U requires the spin degree of "
          +"freedom (it is the interaction between the up and down "
          +"densities on the same site), but this Hamiltonian has "
          +"has_spin=False. Build it with g.get_hamiltonian(has_spin=True), "
          +"or use the intersite interactions V1/V2/V3/Vr, which are "
          +"defined for spinless fermions.")


@mean_field_names
def Vinteraction(h,V1=0.0,V2=0.0,V3=0.0,U=0.0,
        constraints=[],Vr=None,rcut=None,**kwargs):
    """Perform a mean-field calculation with density-density interactions
    - U, local Hubbard interaction, a number, a function of the position or
      one value per site
    - V1, first neighbor interaction
    - V2, second neighbor interaction
    - Vr, a function Vr(r1,r2) of two positions, and rcut its range: every
      pair of sites up to rcut interacts and none beyond it. rcut=None
      keeps every pair of a finite (0d) system and means 5.0 for a
      periodic one, see specialhopping.distance_cut_interaction

    The loop converges to the stationary point of the mean-field energy
    that its initial guess mf leads to, which may be a symmetric saddle
    when the guess keeps a symmetry; a state that breaks a symmetry needs
    a guess that breaks it, see VJinteraction. mf=None starts from a
    random Hermitian guess, which breaks the symmetries inside the cell.

    NOT the default engine behind Hamiltonian.get_mean_field_hamiltonian
    any more -- that now calls VJinteraction (scftk/spinspin.py),
    a superset that also supports J1/J2/J3/J1x/J1y/J1z exchange in the same
    SCF loop and is the one to build performance/feature work on going
    forward. Vinteraction is kept as-is: it is still exercised directly by
    a handful of tests (the qtci/solver/compute_cross/etc. kwargs below
    that VJinteraction does not accept, and the
    test_vjinteraction_reduces_to_vinteraction_with_only_V-style
    equivalence checks), so don't remove or extend it speculatively -- only
    touch it if a bug is found here specifically.

    integration: one of scftk.densitydensity.get_integration_names().
    "ed" (default) computes the density matrix at each SCF
    step by exact diagonalization on a k-mesh. "qtci" is "triangle" on a
    2^R x 2^R (2D) or 2^R x 2^R x 2^R (3D) mesh whose band energies and band projectors come from
    quantics cross interpolations (qutecipy) instead of a diagonalization
    at every point -- see scftk.densitydensity.get_dm and
    qtcitk.densitymatrix_qtci.get_dm_qtci; only 2D and 3D Hamiltonians
    are supported for "qtci". "triangle" integrates the Fermi step exactly
    over the bands interpolated linearly in the triangles (2D),
    tetrahedra (3D) or segments (1D) of the same k-mesh, the case where
    it pays being a metal at low temperature, see dmtk.simplexdm.
    VJinteraction does not support "qtci" or "triangle" (or
    solver=/compute_cross=/etc. below) at all -- call Vinteraction
    directly if you need them.

    WARNING: if the SCF loop does not converge (e.g. maxiter reached before
    maxerror is met), the SCF object returned here has .converged=False,
    and its .hamiltonian and .total_energy are whatever was reached at that
    point, NOT a meaningful self-consistent answer. The Hamiltonian-level
    entry points (get_mean_field_hamiltonian and its siblings) raise
    scftk.convergence.MeanFieldConvergenceError in that case instead of
    returning anything; when calling this function directly, always check
    .converged before trusting the result. This is easy to miss with
    solver="newton"/"fsolve"/"newton_krylov" (use_jax=True): those can stop
    after zero completed iterations if the very first Newton/GMRES step
    fails to find an improving direction (e.g. an unbiased spinful
    Hamiltonian with an unbroken continuous spin-rotation symmetry, which
    leaves the Jacobian singular along that direction), in which case the
    reported total_energy is essentially just the unmodified initial guess
    evaluated once, not a converged answer.
    """
    kwargs = reject_legacy_kwargs(kwargs)
    if kwargs.get("integration")=="ultracell": # a spinless ultracell
        return _ultracell_sparse_loop(h,V1=V1,V2=V2,V3=V3,U=U,
                constraints=constraints,Vr=Vr,rcut=rcut,**kwargs)
    h = h.get_multicell() # multicell Hamiltonian
    h = h.get_dense()
    # define the function
    nd = h.geometry.neighbor_distances() # distance to first neighbors
    from .. import specialhopping
    # every cell that holds a pair of the three shells, however far
    v = specialhopping.shell_interaction(h.geometry,[V1/2.,V2/2.,V3/2.],nd)
    vself = 0. # Vr(r_i,r_i), an onsite U
    if Vr is not None: # every pair within rcut, whole distance shells
      add_pair_interaction(v,h.geometry,Vr,rcut=rcut) # halved, as V1
      vself = take_self_pair(v)
    U = obj2geometryarray(U,h.geometry) # convert to array
    reject_spinless_U(h,U)
    if h.has_spin: U = U + vself # spinless: a one-body term, dropped
    if h.has_spin: #raise # not implemented
        for d in v: # the same coupling between every spin of the two sites
            n = v[d].shape[0]
            v[d] = np.kron(np.asarray(v[d],dtype=np.complex128),
                    np.ones((2,2)))
        for i in range(n):
            v[(0,0,0)][2*i,2*i+1] += U[i]/2. # add
            v[(0,0,0)][2*i+1,2*i] += U[i]/2. # add
    require_one_orbital_per_site(h,v)
    # Now put the constraints if necessary
    callback_mf = None
    from . import mfconstrains
    if constraints:
        def callback_mf(mf):
            """Put the constraints in the mean field if necessary"""
            mf = mfconstrains.enforce_constrains(mf,h,constraints)
            return mf
    # and the projection of the density matrix that no_net_moment needs
    return densitydensity(h,v=v,callback_mf=callback_mf,
            project_dm=mfconstrains.dm_projection(h,constraints),**kwargs)



def _ultracell_sparse_loop(h,integration=None,**kwargs):
    """integration="ultracell" for a spinless supercell, which the spinful
    engine (scftk.spinspin) does not take: the sparse loop of
    scftk.densitydensity_kpm, with the density matrix, the Fermi level and
    the band energy from the ultracell states (ultracelltk.meanfield.
    SparseBackend) instead of the KPM, so that no dense matrix of the
    supercell is built. nk and T default to those of this module's loop"""
    from .densitydensity_kpm import Vinteraction_kpm
    from ..ultracelltk.meanfield import SparseBackend, get_basis
    get_basis(h) # the supercell of an ultracell, Hermitian; a spinless
    # Hamiltonian has no Nambu, which goes through scftk.spinspin
    h = h.get_multicell()
    h.turn_sparse()
    kwargs.setdefault("nk",8) # the defaults of generic_densitydensity
    # densitydensity_kpm gives the backend the temperature of the loop
    backend = SparseBackend(nk=kwargs["nk"],T=kwargs.get("T"))
    return Vinteraction_kpm(h,backend=backend,**kwargs)


from ..meanfield import identify_symmetry_breaking

class SCF():
    def identify_symmetry_breaking(self,**kwargs):
        # the tolerance of the loop is an energy, and tol is in units of the
        # largest hopping
        from ..multicell import hopping_scale
        scale = hopping_scale(self.hamiltonian) or 1.
        kwargs.setdefault("tol",10*self.tol/scale)
        return identify_symmetry_breaking(self.hamiltonian,self.hamiltonian0,
                **kwargs)
    def order_parameter(self,name):
        from ..meanfield import order_parameter
        return order_parameter(self,name)





def require_one_orbital_per_site(h,v):
    """Refuse an interaction v written per site on a Hamiltonian with more
    orbitals than its geometry has sites. Without any interaction there is
    nothing to refuse"""
    if all(abs(m).max()==0. for m in v.values()): return # dense or sparse
    n = h.intra.shape[0]//2 if h.has_eh else h.intra.shape[0]
    for m in v.values():
        if m.shape==(n,n): continue
        raise ValueError("the interactions of the mean field are written per "
            "site, %d orbitals for this geometry, and the Hamiltonian has %d. "
            "Give the geometry one site per orbital"%(m.shape[0],n))


def obj2geometryarray(U,g):
    """Convert an interaction to an array with one value per site of g. It
    is a number, the same on every site, a callable of the position, or a
    list or array with one value per site"""
    if algebra.isnumber(U):
        return np.array([U for ir in g.r]) # same for all
    elif callable(U):
        return np.array([U(ir) for ir in g.r]) # call for each
    elif np.ndim(U)==1 and np.asarray(U).dtype.kind in "biufc":
        if len(U)==len(g.r): return np.array(U)
        raise ValueError("an interaction given as an array needs one value "
                "per site, got "+str(len(U))+" values for "+str(len(g.r))
                +" sites")
    else:
        raise TypeError("the interaction must be a number, a callable of "
                "the position or an array with one value per site")
