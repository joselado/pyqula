
import numpy as np
from .. import keywords
from copy import deepcopy
from scipy.sparse import issparse,csc_matrix
from ..superconductivity import get_eh_sector
from ..superconductivity import build_nambu_matrix



# different constraints for the meanfield calculation

def _get_entries(m,rows,cols):
    """The entries (rows[k],cols[k]) of a dense or sparse matrix"""
    return np.asarray(m[rows,cols]).ravel()


def _set_entries(m,rows,cols,values):
    """Return m with its entries (rows[k],cols[k]) set to values, all in
    one step. Setting them one at a time on a sparse matrix rebuilds it
    every time its pattern changes, which made these constraints
    quadratic in the number of sites"""
    if issparse(m):
        delta = values - _get_entries(m,rows,cols)
        delta = csc_matrix((delta,(rows,cols)),shape=m.shape)
        return (m + delta).asformat(m.format)
    m[rows,cols] = values
    return m


def _spin_indexes(m):
    """Indexes of the up and down orbital of every site"""
    i = np.arange(m.shape[0]//2) # number of orbitals
    return 2*i,2*i+1


def remove_onsite_spinful(m):
    up,dn = _spin_indexes(m)
    a,b = _get_entries(m,up,up),_get_entries(m,dn,dn)
    d = (a + b)/2. # average charge
    return _set_entries(m,np.concatenate([up,dn]),np.concatenate([up,dn]),
            np.concatenate([a-d,b-d]))


def remove_onsite_spinless(m):
    i = np.arange(m.shape[0]) # number of orbitals
    return _set_entries(m,i,i,np.zeros(len(i)))


def _spin_conjugate(m,s):
    """(1 x s) m (1 x s), with s a 2x2 Pauli matrix acting on the spin of
    every orbital, for a dense or a sparse m"""
    from scipy.sparse import identity,kron
    S = kron(identity(m.shape[0]//2,format="csc"),csc_matrix(s),format="csc")
    out = S @ m @ S
    if issparse(m): return out.asformat(m.format)
    return np.asarray(out)


_PAULI = [np.array([[0.,1.],[1.,0.]]),np.array([[0.,-1j],[1j,0.]]),
        np.array([[1.,0.],[0.,-1.]])]


def _spin_components(m):
    """The conjugations of m by the three Pauli matrices. Every 2x2 spin
    block b of m, the onsite block of an orbital as well as the block
    between two different orbitals or across a bond, is
    b0 + bx sx + by sy + bz sz, and the conjugation by s_i keeps the sign
    of b0 and b_i and flips the other two"""
    return [_spin_conjugate(m,s) for s in _PAULI]


# The removers act on every 2x2 spin block of a matrix, not only on the
# block of an orbital with itself: the spin-dependent Fock term of an
# intersite interaction sits on the block between two different orbitals,
# and on a cell with more than one site (the A-B bond of honeycomb) a
# remover of the diagonal blocks left it in place. They remove every spin
# part of the mean field, the Fock renormalization of a spin-orbit hopping
# included. Keeping Im(b_i) of every spin component in no_magnetism was
# tried and let a moment survive, since it also kept Im(b0), which is odd
# under time reversal (future_development/overnight_2026_12_01.md); the
# full time-reversal projection is the constraint "time_reversal" below
def remove_magnetism_spinful(m):
    """Keep only b0 of every spin block"""
    mx,my,mz = _spin_components(m)
    return (m + mx + my + mz)/4.


def remove_offplane_magnetism_spinful(m):
    """Remove bz of every spin block"""
    mx,my,mz = _spin_components(m)
    return (3.*m + mx + my - mz)/4.


def remove_inplane_magnetism_spinful(m):
    """Remove bx and by of every spin block"""
    return (m + _spin_conjugate(m,_PAULI[2]))/2.


def time_reversal_spinful(m):
    """The average of m with its time-reversed copy, (m + s_y m^* s_y)/2
    with s_y on every orbital, the time reversal i s_y K. Of every spin
    block b0 + b.s it keeps Re(b0) and i Im(b), the parts even under time
    reversal, and removes Im(b0) and Re(b). The map m -> s_y m^* s_y is
    an involution, so this is a projection"""
    return (m + _spin_conjugate(m.conj(),_PAULI[1]))/2.


def time_reversal_spinless(m):
    """The average of m with its time-reversed copy, the real part"""
    return (m + m.conj())/2.


def remove_net_moment_spinful(m):
    """Remove the site average of the spin part of the onsite blocks, the
    uniform exchange field. In the block [[a,c],[c',b]] of an orbital,
    (a-b)/2 is the exchange field along z and c, c' its in-plane part; the
    charge (a+b)/2 and every site-resolved part are kept"""
    up,dn = _spin_indexes(m)
    return _remove_net_moment(m,up,dn)


def _remove_net_moment(m,up,dn):
    """remove_net_moment_spinful on the onsite blocks of the orbitals with
    indexes up and dn. In the space of the four onsite entries of every
    orbital it subtracts the mean over the orbitals of a-b (split between
    a and b) and of c and c' separately, so it is a symmetric projection
    in the pairing sum_ij x_ij y_ij, and it acts in the same way on m and
    on its transpose"""
    a,b = _get_entries(m,up,up),_get_entries(m,dn,dn)
    c,cp = _get_entries(m,up,dn),_get_entries(m,dn,up)
    z = np.mean(a-b)/2. # the uniform field along z
    return _set_entries(m,np.concatenate([up,dn,up,dn]),
            np.concatenate([up,dn,dn,up]),
            np.concatenate([a-z,b+z,c-np.mean(c),cp-np.mean(cp)]))


def remove_spinless_sector(h,removef,alldirs=True):
    """Remove total charge renormalization.

    alldirs=True applies removef to EVERY direction of the mean-field
    dictionary, not just the onsite (0,0,0) block: with an intersite
    interaction the spin-dependent Fock term lives on the bonds, so a
    constraint that only rewrote (0,0,0) was a silent no-op there. It is
    False for the charge constraint, whose remover (remove_onsite_*) is
    about the onsite charge specifically -- applied to a bond it would
    delete the spin-independent part of the hopping renormalization (a
    bond/Kekule-type charge order), which is not what "no_charge" says."""
    if h.has_spin: # not the right function, always the case with Nambu
        raise ValueError("remove_spinless_sector is for spinless "
                "Hamiltonians, use the spinful version instead")
    def f(dd): # create function
        out = deepcopy(dd) # copy the dictionary
        for d in (out if alldirs else [(0,0,0)]): # loop over directions
            out[d] = removef(out[d]) # remove the sector
        return out # return dictionary
    return f # return function




def remove_spinful_sector(h,removef,alldirs=True,anomalousf=None):
    """Remove total charge renormalization.

    alldirs: see remove_spinless_sector's docstring -- every direction of
    the mean field, or only the onsite (0,0,0) block. The spin structure
    of a bond matrix is the same 2x2 block per pair of orbitals that the
    onsite one has, so the removers apply unchanged; and for a Nambu
    Hamiltonian the hole block is rebuilt from the (constrained) electron
    block at the SAME direction, which is the relation
    superconductivity.build_nambu_matrix already keeps at every
    direction (the hole Hamiltonian is -h*(-k), whose real-space hopping
    at d is -conj(t_d), not -conj(t_-d)). anomalousf, for a Nambu
    Hamiltonian, is applied to the two anomalous blocks, which are
    otherwise kept as they are."""
    has_eh = h.has_eh
    has_spin = h.has_spin
    def f(dd): # create function
        out = deepcopy(dd) # copy the dictionary
        for d in (out if alldirs else [(0,0,0)]): # loop over directions
            m = out[d] # matrix of this direction
            if not has_eh and has_spin: # spinful
                m = removef(m)
            elif has_eh and has_spin: # spinful
                m01 = get_eh_sector(m,i=0,j=1) # anomalous part
                m10 = get_eh_sector(m,i=1,j=0) # anomalous part
                m00 = get_eh_sector(m,i=0,j=0) # anomalous part
                m00 = removef(m00) # remove the sector
                if anomalousf is not None:
                    m01,m10 = anomalousf(m01),anomalousf(m10)
                m = build_nambu_matrix(m00,c12=m01,c21=m10) # rebuild the matrix
            else:
                raise NotImplementedError("this Hilbert space is not "
                        "implemented in the mean-field constrain")
            out[d] = m # set the new matrix
        return out # return dictionary
    return f # return function


def remove_charge(h):
    # alldirs=False: the onsite charge only, see remove_spinless_sector
    if h.has_spin:
        return remove_spinful_sector(h,remove_onsite_spinful,alldirs=False)
    else:
        return remove_spinless_sector(h,remove_onsite_spinless,alldirs=False)

# a spinless Hamiltonian has no magnetism to remove; these raised the
# NotImplementedError of remove_spinful_sector, which named neither the
# constrain nor the missing spin
def remove_magnetism(h):
    from ..check import require_spin
    require_spin(h,"the constrain 'no_magnetism'")
    return remove_spinful_sector(h,remove_magnetism_spinful)

def remove_inplane_magnetism(h):
    from ..check import require_spin
    require_spin(h,"the constrain 'no_inplane_magnetism'")
    return remove_spinful_sector(h,remove_inplane_magnetism_spinful)

def remove_offplane_magnetism(h):
    from ..check import require_spin
    require_spin(h,"the constrain 'no_offplane_magnetism'")
    return remove_spinful_sector(h,remove_offplane_magnetism_spinful)

def remove_net_moment(h):
    """The uniform exchange field of the onsite mean field, removed. This
    is the zero net moment of the ultra long-range method in a form that
    needs no Lagrange field: it removes the uniform exchange field, not the
    uniform moment itself, and the two agree for a uniform U and in linear
    response (future_development/ultra_long_range.md, decision 7). Only
    the onsite (0,0,0) block, alldirs=False, since a bond carries no
    moment of a site. The loops also remove the net moment of the density
    matrix before they build the mean field, see dm_projection, so that
    the energy is that of a functional for a U or a J that is not the same
    on every site"""
    from ..check import require_spin
    require_spin(h,"the constrain 'no_net_moment'")
    return remove_spinful_sector(h,remove_net_moment_spinful,alldirs=False)


def remove_net_moment_dm(dm,has_eh=False):
    """The density matrix with the net moment of its onsite blocks
    removed, a new dictionary; the charge, every site-resolved moment and
    every other entry are kept. With Nambu only the electron block is
    projected, at the indexes 4i and 4i+1 of the up and down electron of
    orbital i (sctk/reorder.py), since the mean field reads the electron
    and the anomalous blocks only (superscf.get_mf_bdg)"""
    m = dm[(0,0,0)]
    if has_eh:
        i = np.arange(m.shape[0]//4)
        up,dn = 4*i,4*i+1
    else: up,dn = _spin_indexes(m)
    out = dict(dm)
    m = m.copy() # _set_entries writes a dense matrix in place
    out[(0,0,0)] = _remove_net_moment(m,up,dn)
    return out


# The named constraints project the mean field, mf = P(K rho), with K the
# linear map from the density matrix to the mean field. That is the
# derivative of the interaction energy E_int[rho] = <K rho,rho>/2 at the
# projected point only when P and K commute. For no_net_moment they do
# not as soon as the onsite exchange coupling changes from site to site
# (a U that depends on the site, or a J whose sum over the neighbours
# does: an open chain, a flake), and the converged state was then the
# stationary point of no functional. So for no_net_moment the net moment
# is also removed from the density matrix before the mean field is built,
# mf = P K P rho. P is a symmetric projection in the pairing
# <MF> = sum_ij mf_ij dm_ij that the energy uses (_remove_net_moment), so
# this is the derivative of E_int[P rho], and the energy E_band - <MF>/2
# obeys Hellmann-Feynman. For a uniform coupling K P = P K, and the mean
# field is the one of before exactly. The other constraints project on
# channels the decoupling does not mix, they commute with K and need no
# projection of the density matrix
_DM_PROJECTIONS = {
        "no_net_moment": remove_net_moment_dm,
        }


def dm_projection(h,constraints):
    """The projection of the density matrix that goes with constraints,
    applied to the density matrix only where the mean field is built from
    it (never to the density matrix the loop returns), or None when no
    constraint of the list needs one. The density matrix it acts on has
    to hold the onsite block of every site, see onsite_spin_entries"""
    names = [c for c in constraints if c in _DM_PROJECTIONS]
    if not names: return None
    from ..check import require_spin
    require_spin(h,"the constrain '"+names[0]+"'")
    has_eh = h.has_eh
    def f(dm):
        for c in names: dm = _DM_PROJECTIONS[c](dm,has_eh=has_eh)
        return dm
    return f


def onsite_spin_entries(n,has_eh=False):
    """The (rows, cols) of the 2x2 onsite spin block of every orbital of a
    density matrix of dimension n (with Nambu, of its electrons). An
    engine that computes only the entries the mean field reads adds these
    when a dm_projection is on: the projection takes the mean over every
    site, also over the sites whose block the interaction does not read
    (a U that vanishes on some sites)"""
    if has_eh:
        i = np.arange(n//4)
        up,dn = 4*i,4*i+1
    else:
        i = np.arange(n//2)
        up,dn = 2*i,2*i+1
    rows = np.concatenate([up,up,dn,dn]).astype(np.int64)
    cols = np.concatenate([up,dn,up,dn]).astype(np.int64)
    return rows,cols


def project_time_reversal(h):
    """The time-reversal symmetric part of the mean field, at every
    direction: the average of the mean field with its time-reversed copy.
    For a spinful h the time reversal is i s_y K on every orbital, so each
    2x2 spin block keeps Re(b0) and i Im(b) (time_reversal_spinful), and
    for a spinless h it is K, so the mean field keeps its real part. The
    real-space matrix at a lattice vector R goes to itself, since the
    positions do not change, and the projection keeps a hopping at -R the
    Hermitian conjugate of the one at R.

    With Nambu, in the spinor (c_up, c_dn, c_dn^dag, -c_up^dag) of each
    site, the anomalous blocks transform with the same s_y (.)^* s_y as
    the electron block, so they are projected in the same way, and the
    hole block is rebuilt from the projected electron block. This fixes
    the gauge of the pairing: a time-reversal symmetric state is the one
    whose pairing is real in this gauge, such as a real s-wave gap, and
    a common phase of the pairing is removed together with any part odd
    under time reversal"""
    if h.has_spin:
        return remove_spinful_sector(h,time_reversal_spinful,
                anomalousf=time_reversal_spinful)
    return remove_spinless_sector(h,time_reversal_spinless)


def _no_normal_term(mf,h):
    from ..check import require_nambu
    require_nambu(h,"the constrain 'no_normal_term'")
    from ..sctk.extract import extract_anomalous_dict
    return extract_anomalous_dict(mf)

def _no_anomalous_term(mf,h):
    if not h.has_eh: return mf # no anomalous term to remove in the first place
    from ..sctk.extract import extract_normal_dict
    return extract_normal_dict(mf)


# the named constraints of constraints=, each a function (mf,h) -> mf
_CONSTRAINS = {
        "no_charge": lambda mf,h: remove_charge(h)(mf),
        "no_magnetism": lambda mf,h: remove_magnetism(h)(mf),
        "no_inplane_magnetism": lambda mf,h: remove_inplane_magnetism(h)(mf),
        "no_offplane_magnetism": lambda mf,h: remove_offplane_magnetism(h)(mf),
        "no_net_moment": lambda mf,h: remove_net_moment(h)(mf),
        "time_reversal": lambda mf,h: project_time_reversal(h)(mf),
        "no_normal_term": _no_normal_term,
        "no_anomalous_term": _no_anomalous_term,
        "no_SC": _no_anomalous_term,
        "no_superconductivity": _no_anomalous_term,
        }


def get_constrain_names():
    """The names that constraints= accepts, from the registry"""
    return list(_CONSTRAINS)


known_constrains = get_constrain_names()


@keywords.renamed_keywords(constrains='constraints')
def enforce_constrains(mf,h,constraints=[]):
    """Enforce every constrain of the list, by name (get_constrain_names()),
    on the mean field, and return it"""
    for c in constraints:
        if c not in _CONSTRAINS:
            raise ValueError("unknown mean-field constrain '"+str(c)
              +"'. Known constraints: "+str(get_constrain_names()))
        mf = _CONSTRAINS[c](mf,h)
    return mf




def _shifted(h):
    """The Hamiltonian that keeps the loop_shift of h: the crystal of an
    Embedding, which is shifted together with its cell"""
    from ..embedding import Embedding
    return h.H if isinstance(h,Embedding) else h


def get_loop_shift(h):
    """The sum of the chemical potentials that the mean-field loops which
    made h subtracted from its matrices, h.loop_shift, zero for a
    Hamiltonian from no loop"""
    return getattr(_shifted(h),"loop_shift",0.)


def record_loop_shift(h,mu=None):
    """Add to h.loop_shift the chemical potential of the loop that ends
    with h, after its last shift: mu, or h.fermi for a loop that searched
    it, when mu is None. h comes from a copy of the Hamiltonian of the
    loop, so it has the record of that one already. Of a chemical potential
    per site only the mean is recorded: the rest is the field that holds
    the filling of each site, and stays in h as a term"""
    if mu is None: mu = h.fermi
    _shifted(h).loop_shift = get_loop_shift(h) + float(np.mean(mu))
    from .loopmatrices import record_loop_matrices
    record_loop_matrices(h) # h is final here, see require_loop_state


def obj2mf(mf,h0=None):
    """A starting mean field as the dictionary of its matrices, {(n1,n2,n3):
    matrix}. A matrix is the one of the cell, and a dictionary, a name and
    None are returned as they are.

    A Hamiltonian, or an Embedding for a loop on an embedded cell, is the
    full one, so its mean field is what it adds to h0, the Hamiltonian of
    the loop. Without h0 its own matrices are returned.

    The output of a loop has its zero of energy at its own Fermi level,
    and this shift is not part of its mean field. h.loop_shift holds the
    shift of every loop that a Hamiltonian went through, so the ones that
    mf has and h0 does not are undone: all of them for a restart, whose
    mean field is then the converged one at any chemical potential, and
    none for a copy of h0 with a field added, also when h0 is itself the
    output of a loop."""
    from ..algebra import ismatrix
    from ..hamiltonians import Hamiltonian
    from ..embedding import Embedding
    if ismatrix(mf): return {(0,0,0):mf}
    if not isinstance(mf,(Hamiltonian,Embedding)):
        return mf # assume it is a valid dictionary
    if h0 is None: return mf.get_dict()
    shift = get_loop_shift(mf) - get_loop_shift(h0)
    mf = mf.copy()
    if shift!=0.: mf.shift_fermi(shift)
    if isinstance(h0,Embedding): # a single cell, with the defect in it
        from ..multihopping import MultiHopping
        cell = MultiHopping({(0,0,0):mf.get_dict()[(0,0,0)]})
        return (cell - MultiHopping(h0.get_dict())).get_dict()
    if h0.is_sparse: mf.turn_sparse() # the storage of the loop
    else: mf = mf.get_dense()
    return (mf - h0).get_dict()
