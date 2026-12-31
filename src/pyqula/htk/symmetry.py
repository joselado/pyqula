import numpy as np
from scipy.sparse import coo_matrix,diags
from ..multihopping import _max_abs
from ..superconductivity import time_reversal


def has_time_reversal_symmetry(h,tol=1e-10):
    """Check whether a Hamiltonian is time-reversal symmetric, up to tol
    times its largest hopping (largest_hopping) plus the rounding of the
    numbers that are compared, so that the answer does not depend on the unit
    of energy, on the size of the cell or on a strong onsite energy. The
    rounding is the one of each pair of sites, 1e-13 times the largest matrix
    element between the two, since time reversal and a rotation of the spin
    mix the components of a site and not two sites: an exchange field of 1e-7
    is seen next to an onsite energy of 1e5. The matrix elements of a
    Hamiltonian from a mean-field loop have an error, h.matrix_error, and a
    difference up to 10 times it is not a broken symmetry. For a loop this
    is 100 times its tolerance (scftk.superscf.loop_error), so a term that
    breaks time reversal by less than 1e-3 is not seen after a loop at
    tol=1e-5, and one of 0.1 is not seen at tol=1e-3. Within about one
    percent of a magnetic transition the noise can be larger than this, and
    a paramagnetic state then counts as broken

    The time-reversal operator is complex conjugation K for a spinless
    Hamiltonian and i sigma_y K for a spinful one. A Nambu Hamiltonian
    uses the basis (c_up, c_dn, c_dn^dag, -c_up^dag), in which the hole
    spinor transforms like the electron one, so there it is
    tau_0 i sigma_y K, which is time_reversal applied to the whole matrix.

    A superconductor counts as time-reversal symmetric when this holds up
    to a global phase of the pairing, since Delta = e^{i phi} Delta_0 with
    a symmetric Delta_0 is the same state in another gauge. That phase is
    removed first, see _remove_pairing_phase."""
    f = time_reversal if h.has_spin else np.conjugate
    limit = tol*largest_hopping(h) + energy_error(h)
    if h.has_eh: h = _remove_pairing_phase(h)
    h1 = h.copy()
    h1.modify_hamiltonian_matrices(f) # apply time reversal
    (hops,hops1) = [x.get_multihopping().get_dict() for x in (h,h1)]
    return all(_equal_matrices(m,hops1[d],_orbitals_per_site(h),limit)
            for (d,m) in hops.items())


def _equal_matrices(m,m1,nb,limit,rounding=1e-13):
    """Whether two matrices are equal up to limit, plus rounding times the
    largest element of m between the same two sites, with nb orbitals each"""
    (m,d) = (coo_matrix(m),coo_matrix(m-m1))
    n = m.shape[0]//nb # number of sites
    def pairs(x): return (x.row//nb).astype(np.int64)*n + x.col//nb
    (keys,at) = np.unique(np.concatenate([pairs(m),pairs(d)]),
            return_inverse=True)
    size = np.zeros(len(keys)) # largest element of m of each pair of sites
    np.maximum.at(size,at[:m.nnz],np.abs(m.data))
    return bool(np.all(np.abs(d.data)<=limit + rounding*size[at[m.nnz:]]))


def _orbitals_per_site(h):
    """The orbitals of a site, with its spin and Nambu components, or 1 when
    the sites do not have the same number"""
    (n,ns) = (h.intra.shape[0],len(h.geometry.r))
    return n//ns if n%ns==0 else 1


def _largest_element(h):
    """Largest matrix element of h without its trace, which is only the
    origin of the energies"""
    from scipy.sparse import identity
    d = dict(h.get_multihopping().get_dict())
    m = d[(0,0,0)]
    n = m.shape[0]
    d[(0,0,0)] = m - m.diagonal().sum()/n*identity(n,format="csc")
    return max(_max_abs(m) for m in d.values())


def _remove_pairing_phase(h):
    """Return a copy of a Nambu Hamiltonian with the global phase of its
    pairing gauged away.

    If Delta = e^{i phi} Delta_0 with Delta_0 time-reversal symmetric,
    then T Delta T^-1 = e^{-2i phi} Delta, so the projection of the
    time-reversed electron-hole block onto the original one gives
    z = e^{-2i phi}. The gauge transformation
    U = diag(w on electrons, w^* on holes) with w^4 = z multiplies the
    electron-hole block by w^2 = e^{-i phi}, leaving Delta_0 (either root
    does, up to a sign). A pairing that is not symmetric in any gauge gives
    a z that does not make T Delta T^-1 = z Delta hold, and the check on the
    returned copy then fails, as it should."""
    n = h.intra.shape[0] # dimension of the Nambu matrices
    ise = np.array([i%4<2 for i in range(n)]) # electron components
    pe = diags(ise.astype(float)) # projector on the electrons
    ph = diags((~ise).astype(float)) # projector on the holes
    ha = h.copy()
    ha.modify_hamiltonian_matrices(lambda m: pe@m@ph) # pairing only
    hta = h.copy()
    hta.modify_hamiltonian_matrices(lambda m: pe@time_reversal(m)@ph)
    a = ha.get_multihopping() # electron-hole block
    ta = hta.get_multihopping() # its time-reversed partner
    a2 = a.dot(a).real
    if a2==0.: return h # no pairing, nothing to gauge away
    z = a.dot(ta)/a2 # e^{-2i phi} for a pairing with a global phase
    if np.abs(z)<1e-7: return h # not symmetric in any gauge
    w = np.sqrt(np.sqrt(z/np.abs(z))) # w^2 = e^{-i phi}
    u = diags(np.where(ise,w,np.conjugate(w))) # gauge transformation
    ud = diags(np.where(ise,np.conjugate(w),w)) # its inverse
    h1 = h.copy()
    h1.modify_hamiltonian_matrices(lambda m: u@m@ud)
    return h1



def largest_hopping(h):
    """Largest matrix element of h between two sites, or between two cells,
    the scale of its band energies. The terms inside one site (an onsite
    energy, an exchange field, an onsite spin-orbit coupling, an s-wave
    pairing) do not enter, since a strong potential on a few sites says
    nothing about the bands of the other ones. Without any hopping it is
    the largest onsite term, without the mean onsite energy. A hopping that is
    only rounding, as in h-h, counts as none"""
    hops = h.get_multihopping().get_dict()
    nb = _orbitals_per_site(h)
    def between_sites(d,m): # largest element of m that joins two sites
        if tuple(d)!=(0,0,0): return _max_abs(m)
        m = coo_matrix(m)
        return np.max(np.abs(m.data[m.row//nb!=m.col//nb]),initial=0.)
    rounding = 1e-12*max(_max_abs(m) for m in hops.values())
    s = max(between_sites(d,m) for (d,m) in hops.items())
    if s<=rounding: s = _largest_element(h) # no hopping
    return float(s) if s>rounding else 0.


def energy_error(h):
    """The size below which a difference between matrix elements of h can be
    the error of the mean-field loop it comes from, 10 times h.matrix_error,
    and zero for a Hamiltonian built from its terms. A real term of this
    size that breaks a symmetry cannot be told apart from that error"""
    return 10*(getattr(h,"matrix_error",None) or 0.) # absent on older pickles
