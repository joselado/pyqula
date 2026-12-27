import numpy as np
from scipy.sparse import coo_matrix,diags
from ..multihopping import _max_abs
from ..superconductivity import time_reversal


def has_time_reversal_symmetry(h,tol=1e-10):
    """Check whether a Hamiltonian is time-reversal symmetric, up to tol
    times its largest matrix element, so that the answer does not depend on
    the unit of energy or on the size of the cell. The matrix elements of a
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
    limit = tol*_largest_element(h) + energy_error(h)
    if h.has_eh: h = _remove_pairing_phase(h)
    return _tr_residual(h,f)<=limit


def _largest_element(h):
    """Largest matrix element of h without its trace, which is only the
    origin of the energies"""
    from scipy.sparse import identity
    d = dict(h.get_multihopping().get_dict())
    m = d[(0,0,0)]
    n = m.shape[0]
    d[(0,0,0)] = m - m.diagonal().sum()/n*identity(n,format="csc")
    return max(_max_abs(m) for m in d.values())


def _tr_residual(h,f):
    """Largest matrix element of H - T H T^-1, with T H T^-1 given by f
    acting on every hopping matrix"""
    h1 = h.copy()
    h1.modify_hamiltonian_matrices(f) # apply time reversal
    dd = h.get_multihopping() - h1.get_multihopping() # difference
    return max(_max_abs(m) for m in dd.get_dict().values())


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
    (n,ns) = (h.intra.shape[0],len(h.geometry.r))
    nb = n//ns if n%ns==0 else 1 # orbitals per site, spin and Nambu included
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
