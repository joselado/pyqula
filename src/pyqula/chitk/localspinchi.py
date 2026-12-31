"""The spin response of the local spin operators of every site, built from
the matrix elements of the sites directly.

chitk.chiAB takes each operator as a dense matrix of the whole unit cell,
one per site and per spin component, and transforms each of them into the
band basis. That is general, any operator goes through it, and it is the
cost of a large cell: with N sites it holds 3N matrices of size 2N x 2N and
does one O(N^3) transform for each. The spin operator of a site is not a
general matrix, it acts on the two spin orbitals of that site only,

    S^a_i = 1/2 sum_{ss'} c^dag_{is} sigma^a_{ss'} c_{is'} ,

so its matrix element between two Bloch states is a product of their
amplitudes on that site,

    <m,k| S^a_i |n,k+q> = 1/2 sum_{ss'} u*_m(is) sigma^a_{ss'} u_n(is') ,

and the response is the contraction of these over the pairs of states,

    chi_{(a,i),(b,j)}(q,w) = 1/Nk sum_k sum_{mn} g_mn(w) X_{mn,(a,i)} X*_{mn,(b,j)} ,

with g_mn(w) the Lindhard factor of chitk.chiAB.lindhard_pair divided by
(e_m - e_n - w + i delta). This is the same sum chitk.chiAB.chiAB_q does
with mode="matrix" for the operators (Sx,Sy,Sz)/2, in the same sign
convention, with the same k-mesh, temperature default and treatment of the
degenerate pairs, so the two agree to roundoff; what changes is that only
the pairs that contribute are kept and each frequency is one matrix
product.

When the Hamiltonian is the same for the two spins and does not mix them,
the response is the same for the three components and has no elements
between different ones, chi_{(a,i),(b,j)} = delta_ab chi^zz_ij, and chi^zz
is half of the bubble of one spin species. The bands are then diagonalized
for one spin only and one N x N block is contracted instead of a 3N x 3N
one. That is the case of a spinon mean field without a Zeeman field
(spinon.SpinonHamiltonian), which is what this module was written for.
A vertex with the same block for the three components and none between
them (the exchange of a spinon mean field) then dresses that block alone.

When the Hamiltonian does not mix the two spins but is different for
them (a Zeeman field along z), S_z is conserved and every Bloch state is
pure up or pure down. A pair of two up or two down states has only an S_z
matrix element, and a pair of an up and a down state only S_x and S_y, with
S_y = -i S_x when the state at k is the up one and S_y = i S_x when it is
the down one. So the bands of the two spins are diagonalized apart and
four N x N blocks are contracted, C^{ss'}_ij = sum over the pairs of a
state of spin s at k and one of spin s' at k+q, with
X = conj(u_s(i)) u_s'(i), and

    chi^zz = (C^uu + C^dd)/4 , chi^xx = chi^yy = (C^ud + C^du)/4 ,
    chi^xy = -chi^yx = i (C^ud - C^du)/4 ,

with no element between z and x or y. When the Hamiltonian depends on the
spin along one direction n that is not z (a Zeeman field along n), the
same holds in the spin frame where n is the z axis: the Bloch matrix is
rotated to that frame with one 2 x 2 matrix U on the spin of every site,
the four blocks are contracted there, and the response is rotated back,
chi_ab = sum_cd R_ac R_bd chi'_cd, with U^dag sigma_a U = sum_b R_ab sigma_b.
So the cost does not depend on the direction of the field. Only a
Hamiltonian with more than one spin direction (a Rashba coupling, a field
that turns from site to site) takes the general route; a spin-orbit
coupling along one direction, as the Kane-Mele one, is collinear.

The local response, q=None, is the average over the q of the k-mesh.
k + q is then a point of the same mesh, since H(k) is periodic in the
reduced k, so every point of the mesh is diagonalized once and the states
at k + q are taken from it.

The layout of the result is the one of chitk.rpa.chi_ops_RPA with the
operators (Sx,Sy,Sz)/2: the index of component a on site i is a*N + i.
"""

import numpy as np

from .. import algebra
from ..temperaturetk.defaults import kubo_temperature
from ..topologytk.green import scaled_energy
from .chiAB import _q_vector, degenerate_tol, frequencies_and_broadening

# entries of the matrix elements held at once, which bounds the memory of
# the contraction to about 16 bytes times this
_CHUNK_ENTRIES = 2**24
# entries of the Bloch matrices diagonalized in one call, about 64 MB
_BATCH_ENTRIES = 2**22


def is_spin_degenerate(h, tol=1e-10):
    """True if the Hamiltonian is the same for the two spins and has no
    matrix element between them: every hopping matrix is the Kronecker
    product of an orbital matrix and the identity in spin."""
    for m in h.get_multihopping().get_dict().values():
        m = np.asarray(algebra.todense(m))
        if np.max(np.abs(m[0::2, 1::2])) > tol: return False
        if np.max(np.abs(m[1::2, 0::2])) > tol: return False
        if np.max(np.abs(m[0::2, 0::2] - m[1::2, 1::2])) > tol: return False
    return True


def _require_normal_spinful(h):
    from .. import check
    check.require_spin(h, "the spin response of the local spin operators")
    check.require_hermitian(h, "the spin response of the local spin "
            "operators")
    if h.has_eh:
        raise NotImplementedError("the spin response of the local spin "
                "operators is not implemented for a Hamiltonian with the "
                "electron-hole (Nambu) degree of freedom")


def _site_list(sites, n):
    """The sites whose spin operators are computed, every one by default"""
    if sites is None: return np.arange(n)
    sites = np.atleast_1d(np.asarray(sites))
    if sites.ndim != 1 or not np.issubdtype(sites.dtype, np.integer):
        raise TypeError("sites must be a list of site indices; got "
                +repr(sites))
    if len(sites) == 0 or np.min(sites) < 0 or np.max(sites) >= n:
        raise ValueError("sites must be indices of the %d sites of the "
                "Hamiltonian (0 to %d); got %s" % (n, n-1, sites.tolist()))
    return sites


def _pair_factors(e1, e2, T, delta, tol):
    """The Lindhard factor and energy difference of every pair of a state
    of energy e1 (at k) and one of energy e2 (at k+q), as
    chitk.chiAB.lindhard_pair gives them for one pair. e1 and e2 hold the
    states in their last index, and a batch of k-points before it. tol is
    chitk.chiAB.degenerate_tol of the Hamiltonian."""
    from .gridchi import lindhard_factors # a step and f'=0 at T=0
    return lindhard_factors(e1, e2, T, delta, tol=tol)


def _accumulate(out, X, fac, de, energies, delta, scale=1.):
    """Add to out[w] the contraction of the matrix elements X, of shape
    (...,M) with one entry of fac and de for each of the leading indices,
    over the pairs whose factor is not negligible
    (gridchi.contributing_pairs). Two states with the same occupation have
    a factor that is exactly zero and are dropped also at delta=0, where a
    frequency equal to their energy difference would otherwise give 0/0. A
    degenerate pair keeps the static term f'(e) at delta=0, at the energy
    zero only (gridchi.lindhard_terms).

    With few operators, M^2 up to a few times the number of energies, the
    products X_i X_j^* of every pair are formed once and every energy
    comes from one matrix product, as in chitk.gridchi. A loop over the
    energies would spend its time in the calls and not in the sum there:
    2 ms per k-point for 200 energies on a cell of one site. With many
    operators that array would be the large one, and each energy is one
    matrix product of the pairs instead."""
    from .gridchi import contributing_pairs, lindhard_terms
    keep = contributing_pairs(fac, delta)
    if not np.any(keep): return
    Xs = X[keep] # (pairs, M)
    Xc = Xs.conj()
    f, d = scale*fac[keep], de[keep]
    m, nw = Xs.shape[1], len(energies)
    if m*m <= 4*nw: # few operators
        step = max(1, _CHUNK_ENTRIES//max(nw, m*m))
        for p in range(0, len(f), step):
            sl = slice(p, p + step)
            D = lindhard_terms(f[sl, None], d[sl, None], energies[None, :],
                               delta)
            Y = (Xs[sl, :, None]*Xc[sl, None, :]).reshape(-1, m*m)
            out += (D.T@Y).reshape(nw, m, m)
        return
    XT = Xs.T
    for w in range(nw):
        out[w] += (XT*lindhard_terms(f, d, energies[w], delta))@Xc


def _pair_chunks(nk, n1, entries):
    """Slices (of the k-points, of the states at k) that cover the pairs
    of a batch of nk k-points with n1 states at k, where one state at k
    brings `entries` matrix elements: whole k-points, as many as fit
    _BATCH_ENTRIES and at least one, while a k-point fits _CHUNK_ENTRIES,
    and blocks of the states of one k-point when it does not. So a small
    cell goes many k-points at a time, and a large one a k-point at a
    time, since there the sum over the pairs is the cost and a larger
    batch only takes more memory"""
    rows = max(1, _CHUNK_ENTRIES//entries)
    if rows >= n1:
        step = max(1, (_BATCH_ENTRIES//entries)//n1)
        for i in range(0, nk, step): yield slice(i, i + step), slice(None)
    else:
        for k in range(nk):
            for i in range(0, n1, rows):
                yield slice(k, k + 1), slice(i, i + rows)


def _conserves_sz(h, tol=1e-10):
    """True if no hopping matrix has an element between the two spins, so
    that S_z is conserved and every Bloch state is pure up or pure down"""
    for m in h.get_multihopping().get_dict().values():
        m = np.asarray(algebra.todense(m))
        if np.max(np.abs(m[0::2, 1::2])) > tol: return False
        if np.max(np.abs(m[1::2, 0::2])) > tol: return False
    return True


def _spin_vectors(m):
    """The coefficients of sigma_x, sigma_y and sigma_z of every 2 x 2
    spin block of the matrix m, as an array (3, number of blocks)"""
    m = np.asarray(algebra.todense(m))
    ud, du = m[0::2, 1::2], m[1::2, 0::2]
    return np.array([(ud + du)/2., 1j*(ud - du)/2.,
                     (m[0::2, 0::2] - m[1::2, 1::2])/2.]).reshape(3, -1)


def _spin_axis(h, tol=1e-10):
    """The unit vector n when every hopping matrix depends on the spin
    through n.sigma alone, each 2 x 2 spin block being a + b n.sigma with
    complex a and b, or None when there is no dependence on the spin or
    more than one direction. Two passes over the hopping matrices, one
    matrix at a time, so that the memory is a few copies of a single
    matrix: the direction with most weight first, then what is left
    outside it."""
    hoppings = list(h.get_multihopping().get_dict().values())
    weight, largest = np.zeros((3, 3)), 0.
    for m in hoppings:
        b = _spin_vectors(m)
        # real and imaginary parts are vectors too: Re(b b^dag) adds both
        weight += (b@b.conj().T).real
        largest = max(largest, np.max(np.abs(b)))
    if largest <= tol: return None # no dependence on the spin
    n = np.linalg.eigh(weight)[1][:, 2]
    for m in hoppings:
        b = _spin_vectors(m)
        b -= np.outer(n, n@b)
        if np.max(np.abs(b)) > tol: return None # a second direction
    return n


# the three ways of building the bubble, see the module docstring
_DEGENERATE, _COLLINEAR, _SPINFUL = "degenerate", "collinear", "spinful"

_SIGMA = [np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]),
          np.array([[1., 0.], [0., -1.]])]


def _frame(n):
    """The spin frame (U, R) where the direction n is the z axis: the
    columns of U are the spinors along n and against it, so that
    U^dag n.sigma U = sigma_z, and R is the rotation of the spin
    operators, U^dag sigma_a U = sum_b R[a,b] sigma_b"""
    U = np.linalg.eigh(sum(ni*s for ni, s in zip(n, _SIGMA)))[1][:, ::-1]
    R = np.array([[np.trace(U.conj().T@a@U@b).real/2. for b in _SIGMA]
                  for a in _SIGMA])
    return U, R


def _route_frame(h):
    """The route of h and the spin frame its bubble is built in: None for
    the basis of h itself, or the (U, R) of _frame for a collinear
    Hamiltonian whose direction is not z. The direction is looked for
    once, and only when the two cheaper checks fail."""
    if is_spin_degenerate(h): return _DEGENERATE, None
    if _conserves_sz(h): return _COLLINEAR, None
    n = _spin_axis(h)
    if n is None: return _SPINFUL, None
    return _COLLINEAR, _frame(n)


def _route(h): return _route_frame(h)[0]


def _to_frame(m, U):
    """The matrix m, or a batch of them, with the spin of every site in
    the frame of U"""
    n = m.shape[-1]//2
    return np.einsum("sa,...iajb,bt->...isjt", U.conj().T,
                     m.reshape(m.shape[:-2] + (n, 2, n, 2)), U
                     ).reshape(m.shape)


def _to_lab(chi, R):
    """The response of (Sx,Sy,Sz), one 3M x 3M matrix per energy, from
    the one in the spin frame of R: chi_ab = sum_cd R_ac R_bd chi'_cd"""
    m = chi.shape[-1]//3
    c = np.einsum("ac,wcidj->waidj", R, chi.reshape(-1, 3, m, 3, m))
    return np.einsum("bd,waidj->waibj", R, c).reshape(chi.shape)


def _raising_part(chi):
    """chi^{+-} = chi^xx + chi^yy - i chi^xy + i chi^yx, M x M per energy,
    from the response of (Sx,Sy,Sz): S^+ = Sx + i Sy on the first index
    and S^- on the second"""
    m = chi.shape[-1]//3
    x, y = slice(0, m), slice(m, 2*m)
    return chi[:, x, x] + chi[:, y, y] - 1j*chi[:, x, y] + 1j*chi[:, y, x]


def _k_step(h):
    """k-points whose Bloch matrices are diagonalized in one call"""
    return max(1, _BATCH_ENTRIES//h.intra.shape[0]**2)


def _bands(hk, ks, route, sites, frame=None):
    """The Bloch states at the k-points ks that a route needs, as a list
    of (energies, amplitudes on the given sites), with the k-point as the
    first index of both: the bands of one spin for the degenerate route
    and of the up and the down spin for the collinear one, with amplitudes
    of shape (k, state, site), and the full states for the spinful one,
    with amplitudes of shape (k, state, site, spin). With a frame (see
    _frame) the Bloch matrices are taken to it first. The k-points are
    diagonalized in one call."""
    m = np.array([np.asarray(algebra.todense(hk(k))) for k in ks],
                 dtype=np.complex128)
    if frame is not None: m = _to_frame(m, frame[0])
    if route == _SPINFUL:
        e, u = np.linalg.eigh(m)
        n = m.shape[-1]//2
        u = np.swapaxes(u, 1, 2).reshape(len(m), 2*n, n, 2)
        return [(e, u[:, :, sites])]
    if route == _DEGENERATE: blocks = [m[:, 0::2, 0::2]]
    else: blocks = [m[:, 0::2, 0::2], m[:, 1::2, 1::2]]
    out = []
    for b in blocks:
        e, u = np.linalg.eigh(b)
        out.append((e, np.swapaxes(u, 1, 2)[:, :, sites]))
    return out


def _add_product(out, b1, b2, energies, delta, T, tol, scale):
    """Add to out[w] the contraction of X = conj(u1(i)) u2(i), site by
    site, over the pairs of a state of b1 = (e1, u1) at k and a state of
    b2 = (e2, u2) at k+q, for a batch of k-points, with amplitudes of
    shape (k, state, site)"""
    (e1, u1), (e2, u2) = b1, b2
    fac, de = _pair_factors(e1, e2, T, delta, tol)
    u1c = np.conj(u1)
    for sk, s1 in _pair_chunks(u1.shape[0], u1.shape[1],
                               u2.shape[1]*u1.shape[2]):
        X = u1c[sk, s1][:, :, None, :]*u2[sk][:, None, :, :]
        _accumulate(out, X, fac[sk, s1], de[sk, s1], energies, delta,
                    scale=scale)


def _add_spinful(out, b1, b2, energies, delta, T, tol, raising=False):
    """Add to out[w] the full (Sx,Sy,Sz) contraction over the pairs of a
    state of b1 at k and a state of b2 at k+q, for a batch of k-points,
    with amplitudes of shape (k, state, site, spin), or with raising=True
    the contraction of S^+ = Sx + i Sy alone, whose matrix element is
    conj(u_up) u_down"""
    (e1, u1), (e2, u2) = b1, b2
    fac, de = _pair_factors(e1, e2, T, delta, tol)
    u1c = np.conj(u1)
    ncol = 1 if raising else 3
    for sk, s1 in _pair_chunks(u1.shape[0], u1.shape[1],
                               u2.shape[1]*ncol*u1.shape[2]):
        c, v = u1c[sk, s1][:, :, None], u2[sk][:, None]
        ud = c[..., 0]*v[..., 1]
        if raising: X = ud # S^+ of every site
        else:
            uu = c[..., 0]*v[..., 0]
            du = c[..., 1]*v[..., 0]
            dd = c[..., 1]*v[..., 1]
            X = np.concatenate([(ud + du)/2., 1j*(du - ud)/2.,
                                (uu - dd)/2.], axis=-1) # Sx, Sy, Sz
        _accumulate(out, X, fac[sk, s1], de[sk, s1], energies, delta)


def _zeros(route, ne, m, raising=False):
    """The bubble of a route before its first k-point: chi^zz, (energies,
    M, M), for the degenerate route, the four blocks C^uu, C^dd, C^ud and
    C^du over 4, (4, energies, M, M), for the collinear one, and the full
    (energies, 3M, 3M) response for the spinful one. With raising=True it
    is chi^{+-}, (energies, M, M), on every route."""
    if raising or route == _DEGENERATE: shape = (ne, m, m)
    elif route == _COLLINEAR: shape = (4, ne, m, m)
    else: shape = (ne, 3*m, 3*m)
    return np.zeros(shape, dtype=np.complex128)


def _add_k(acc, route, b1, b2, energies, delta, T, tol, raising=False):
    """Add to the bubble acc of a route the pairs of the states b1 at k
    and b2 at k+q, for a batch of k-points, see _bands. With raising=True
    only chi^{+-} is built:
    twice chi^zz on the degenerate route and C^ud on the collinear one."""
    if route == _DEGENERATE:
        # two spin species, each with (1/2)^2 from the two spin operators
        _add_product(acc, b1[0], b2[0], energies, delta, T, tol,
                     scale=1. if raising else 0.5)
    elif route == _COLLINEAR:
        (up1, dn1), (up2, dn2) = b1, b2
        if raising: # an up state at k and a down one at k+q
            _add_product(acc, up1, dn2, energies, delta, T, tol,
                         scale=1.)
            return
        for c, pair in enumerate([(up1, up2), (dn1, dn2), (up1, dn2),
                                  (dn1, up2)]):
            _add_product(acc[c], pair[0], pair[1], energies, delta, T, tol,
                         scale=0.25)
    else:
        _add_spinful(acc, b1[0], b2[0], energies, delta, T, tol, raising)


def _spin_matrix(route, acc, m, frame=None):
    """The response of (Sx,Sy,Sz)/2, one 3M x 3M matrix per energy, from
    the bubble of a route (module docstring), rotated back from the spin
    frame the bubble was built in when there is one (see _frame)"""
    if route == _SPINFUL: return acc
    chi = np.zeros((acc.shape[-3], 3*m, 3*m), dtype=np.complex128)
    x, y, z = slice(0, m), slice(m, 2*m), slice(2*m, 3*m)
    if route == _DEGENERATE:
        for s in (x, y, z): chi[:, s, s] = acc
        return chi
    uu, dd, ud, du = acc # each over 4
    chi[:, z, z] = uu + dd
    chi[:, x, x] = ud + du
    chi[:, y, y] = ud + du
    chi[:, x, y] = 1j*(ud - du)
    chi[:, y, x] = -1j*(ud - du)
    if frame is not None: chi = _to_lab(chi, frame[1])
    return chi


def _bubble_at_q(h, route, q, energies, nk, delta, T, sites, raising=False,
                 frame=None):
    """The bubble of a route at the momentum q, a running sum over the
    k-mesh, batch by batch, see _zeros, in the spin frame given (see
    _frame)"""
    hk = h.get_hk_gen()
    ks = np.array(h.geometry.get_kmesh(nk=nk), dtype=np.float64)
    tol = degenerate_tol(h)
    acc = _zeros(route, len(energies), len(sites), raising)
    step = _k_step(h)
    for i in range(0, len(ks), step):
        kb = ks[i:i+step]
        _add_k(acc, route, _bands(hk, kb, route, sites, frame),
               _bands(hk, kb + q, route, sites, frame), energies, delta, T,
               tol, raising)
    acc /= len(ks)
    return acc


def _bubbles_on_mesh(h, route, energies, nk, delta, T, sites,
                     raising=False, frame=None):
    """Yield (q, bubble of a route at q) for every q of the k-mesh, with
    every point of the mesh diagonalized once: H(k) is periodic in the
    reduced k, so the states at k+q are those of the point of the mesh
    that k+q is, up to a vector of the reciprocal lattice"""
    from ..kpointstk.kmesh import nk_per_direction
    hk = h.get_hk_gen()
    ks = np.array(h.geometry.get_kmesh(nk=nk), dtype=np.float64)
    N = np.ones(3, dtype=int) # points of the mesh in each direction
    dim = h.geometry.dimensionality
    if dim > 0 and len(ks) > 1: N[:dim] = nk_per_direction(nk, dim)
    # the mesh is k = n/N, and its point n is found from one integer
    n = np.round(ks*N).astype(int) % N
    def key(n): return (n[:, 0]*N[1] + n[:, 1])*N[2] + n[:, 2]
    tol = degenerate_tol(h)
    index = np.empty(len(ks), dtype=int)
    index[key(n)] = np.arange(len(ks))
    step = _k_step(h)
    parts = [_bands(hk, ks[i:i+step], route, sites, frame)
             for i in range(0, len(ks), step)]
    bands = [tuple(np.concatenate([p[b][c] for p in parts]) for c in (0, 1))
             for b in range(len(parts[0]))]
    for iq, q in enumerate(ks):
        kq = index[key((n + n[iq]) % N)] # the point of the mesh that k+q is
        acc = _zeros(route, len(energies), len(sites), raising)
        _add_k(acc, route, bands, [(e[kq], u[kq]) for (e, u) in bands],
               energies, delta, T, tol, raising)
        acc /= len(ks)
        yield q, acc


def _common_block(Vq, m):
    """The M x M block of a vertex Vq (3M x 3M) that is the same for the
    three spin components and has nothing between them, or None when Vq
    is not of that form"""
    b = Vq[:m, :m]
    for a in range(3):
        for c in range(3):
            block = Vq[a*m:(a+1)*m, c*m:(c+1)*m]
            if a == c and not np.array_equal(block, b): return None
            if a != c and np.any(block != 0.): return None
    return b


def _dyson(chi, Vq):
    """chi (1 - Vq chi)^-1 at every energy, written into a new array"""
    iden = np.identity(chi.shape[-1], dtype=np.complex128)
    out = np.empty(chi.shape, dtype=np.complex128)
    for w, c in enumerate(chi):
        # X = c (1 - Vq c)^-1 solves (1 - Vq c)^T X^T = c^T
        out[w] = np.linalg.solve((iden - Vq@c).T, c.T).T
    return out


def _dressed(h, route, acc, V, q, m, frame=None):
    """The response of (Sx,Sy,Sz)/2 at q from the bubble of a route,
    dressed with the real-space vertex V when it is given. A degenerate
    bubble and a vertex with one block for the three components are
    dressed block by block, which is the same result"""
    if V is None: return _spin_matrix(route, acc, m, frame)
    from .rpa import interaction_at_q
    Vq = np.asarray(interaction_at_q(V, h, q))
    if route == _DEGENERATE:
        b = _common_block(Vq, m)
        if b is not None: return _spin_matrix(route, _dyson(acc, b), m)
    return _dyson(_spin_matrix(route, acc, m, frame), Vq)


def _arguments(h, energies, delta, T, sites):
    """The checked arguments of the bubble with their defaults, those of
    chitk.chiAB.chiAB_q, its route and its spin frame (see _route_frame)"""
    _require_normal_spinful(h)
    energies, delta = frequencies_and_broadening(h, energies, delta)
    T = kubo_temperature(T, delta) # T=None is T=delta, as chiAB_q
    sites = _site_list(sites, len(h.geometry.r))
    return (energies, delta, T, sites) + _route_frame(h)


def bare_spin_chi_on_mesh(h, energies=None, nk=60,
                          delta=None, T=None, sites=None):
    """Yield (q, chi0) for every q of the k-mesh, with chi0 the bare
    response of bare_spin_chi at q, for a caller that dresses each q on its
    own before the average of the local response. Every point of the mesh
    is diagonalized once (module docstring). The arguments are those of
    bare_spin_chi."""
    energies, delta, T, sites, route, frame = _arguments(h, energies, delta,
                                                         T, sites)
    for q, acc in _bubbles_on_mesh(h, route, energies, nk, delta, T, sites,
                                   frame=frame):
        yield q, _spin_matrix(route, acc, len(sites), frame)


def raising_channel_closes(h):
    """True if h conserves S_z in the basis it is written in: it is the
    same for the two spins, or it depends on the spin along z alone. Then
    S^+ takes an up state to a down one and nothing else, so chi^{+-} is a
    block of the response on its own, and a vertex W that is the same for
    the three spin components and has nothing between them dresses that
    block alone, as W/2: with S^+ = Sx + i Sy the operators (S^+, S^-) are
    T (Sx, Sy) with T T^dag = 2, so the vertex between them is W/2."""
    route, frame = _route_frame(h)
    return route != _SPINFUL and frame is None


def bare_raising_chi_on_mesh(h, energies=None, nk=60,
                             delta=None, T=None, sites=None):
    """Yield (q, chi^{+-}) for every q of the k-mesh, with chi^{+-} the bare
    transverse response of bare_raising_chi at q, for a caller that dresses
    each q on its own before the average of the local response. Every point
    of the mesh is diagonalized once (module docstring). The arguments are
    those of bare_spin_chi."""
    energies, delta, T, sites, route, frame = _arguments(h, energies, delta,
                                                         T, sites)
    raising = frame is None
    for q, acc in _bubbles_on_mesh(h, route, energies, nk, delta, T, sites,
                                   raising=raising, frame=frame):
        if raising: yield q, acc
        else:
            yield q, _raising_part(_spin_matrix(route, acc, len(sites),
                                                frame))


def bare_raising_chi(h, q=None, energies=None, nk=60,
                     delta=None, T=None, sites=None):
    """Return (energies,chi): the bare transverse response
    chi^{+-} = chi^xx + chi^yy - i chi^xy + i chi^yx of the spin operators
    of the sites, one M x M matrix per energy, with S^+ = Sx + i Sy on the
    first index and S^- on the second. It is the combination of the blocks
    of bare_spin_chi, built from the matrix element of S^+ alone, which is
    a third of the columns of (Sx,Sy,Sz). The arguments are those of
    bare_spin_chi. In a rotated spin frame (see _frame) S^+ of the lab is
    not the matrix element of one pair of spins, so the four blocks of the
    collinear route are built and combined after the rotation back."""
    if q is None: # the local response
        energies, delta = frequencies_and_broadening(h, energies, delta)
        acc, nq = 0., 0
        for qi, a in bare_raising_chi_on_mesh(h, energies=energies, nk=nk,
                                              delta=delta, T=T, sites=sites):
            acc = acc + a
            nq += 1
        return energies, acc/nq
    energies, delta, T, sites, route, frame = _arguments(h, energies, delta,
                                                         T, sites)
    raising = frame is None
    acc = _bubble_at_q(h, route, _q_vector(q), energies,
                       nk, delta, T, sites, raising=raising, frame=frame)
    if raising: return energies, acc
    return energies, _raising_part(_spin_matrix(route, acc, len(sites),
                                                frame))


def bare_spin_chi(h, q=None, energies=None, nk=60,
                  delta=None, T=None, sites=None):
    """Return (energies,chi0): the non-interacting response of the spin
    operators (Sx,Sy,Sz)/2 of every site, one 3N x 3N matrix per energy,
    in the layout and sign convention of chitk.rpa.chi_ops_RPA.

    q is the momentum of the response in units of the reciprocal lattice
    vectors; q=None is the local response, the average over the q of the
    k-mesh, whose cost grows as the square of the number of k-points
    (every pair of a k and a q of the mesh is contracted at every energy).
    The defaults are those of chitk.chiAB.chiAB_q: 100 energies from -3 to 3
    and delta=0.1, in units of the largest hopping. T is the temperature of the occupations, equal to delta when
    not given, as in chitk.chiAB.chiAB_q. See the module docstring for the
    formula and for the faster routes of a Hamiltonian that does not mix
    the two spins. With delta=0 the bubble is evaluated on the real axis:
    a pair of zero factor (two states with the same occupation) is left
    out, so an energy equal to its energy difference is finite, a
    degenerate pair gives its static term f'(e) at zero energy and nothing
    at any other, the limit delta -> 0, and an energy equal to the
    difference of a pair that does contribute is a pole, where the result
    is not finite.

    sites restricts the response to the spin operators of those sites (a
    list of site indices, in that order): one 3M x 3M matrix per energy
    for M sites, with component a of the i-th site of the list at index
    a*M + i. The states of the whole Hamiltonian still enter the bubble.
    Default: every site."""
    return spin_chi(h, V=None, q=q, energies=energies, nk=nk, delta=delta,
                    T=T, sites=sites)


def spin_chi(h, V=None, q=None, energies=None, nk=60,
             delta=None, T=None, sites=None):
    """Return (energies,chi): the response of the spin operators
    (Sx,Sy,Sz)/2 of every site, dressed with the site-basis vertex V as
    chi0 (1 - V(q) chi0)^-1, the summation chitk.rpa.chi_ops_RPA does.

    V is a real-space vertex {(n1,n2,n3): 3N x 3N matrix}, the one
    chitk.spinchi._full_spin_U builds, or None for the bare response. The
    other arguments are those of bare_spin_chi. With q=None every q of the
    mesh is dressed on its own before the average, which is the local
    response (chitk.rpa._local_rpa_response). With sites given (see
    bare_spin_chi) the response is the one of those sites only, and V is
    in their layout, 3M x 3M."""
    energies, delta, T, sites, route, frame = _arguments(h, energies, delta,
                                                         T, sites)
    m = len(sites)
    if q is None: # the local response, every q dressed on its own
        out, nq = None, 0
        for qi, acc in _bubbles_on_mesh(h, route, energies, nk, delta, T,
                                        sites, frame=frame):
            # a new array at each q
            chi = _dressed(h, route, acc, V, qi, m, frame)
            if out is None: out = chi
            else: out += chi
            nq += 1
        out /= nq
        return energies, out
    q = _q_vector(q) # three components, the ones not given zero
    acc = _bubble_at_q(h, route, q, energies, nk, delta, T, sites,
                       frame=frame)
    return energies, _dressed(h, route, acc, V, q, m, frame)


def static_kernel_eigenvalues(h, V, q, nk=60, delta=None, T=None):
    """Return the eigenvalues, in increasing order of their real part, of
    the static kernel 1 - V(q) chi0(q,0) of the site-basis spin RPA.

    The dressed response is chi0 times the inverse of this kernel, so an
    eigenvalue that reaches zero is a static response that diverges, and
    a negative one means that the state the bands were computed on is
    unstable towards magnetic order at this q. delta is the broadening of
    the bubble, which the static limit wants small, by default 1e-3 times
    the largest hopping."""
    if q is None:
        raise ValueError("the static kernel is a quantity of one momentum, "
                "q=None was given; pass q in units of the reciprocal "
                "lattice vectors")
    if delta is None: delta = scaled_energy(h, 1e-3)
    energies, delta, T, sites, route, frame = _arguments(h, [0.0], delta, T,
                                                         None)
    n = len(sites)
    q = _q_vector(q) # three components, the ones not given zero
    acc = _bubble_at_q(h, route, q, energies, nk, delta, T, sites,
                       frame=frame)
    from .rpa import interaction_at_q
    Vq = np.asarray(interaction_at_q(V, h, q))
    b = _common_block(Vq, n) if route == _DEGENERATE else None
    if b is not None: # the eigenvalues of one block, once per component
        ev = np.repeat(np.linalg.eigvals(np.identity(n) - b@acc[0]), 3)
    else:
        chi = _spin_matrix(route, acc, n, frame)
        ev = np.linalg.eigvals(np.identity(3*n) - Vq@chi[0])
    return ev[np.argsort(ev.real)]
