"""Eigenvalues of a point-group operation on the occupied states, and the
invariants they give

At a momentum k that the operation maps onto itself up to a reciprocal
lattice vector, k' = k + G, the Bloch Hamiltonian of pyqula has no
intracell phases, so H(k') = H(k) exactly, and the matrix P(k) of
symmetrytk.pointgroup commutes with H(k). Its eigenvalues on the occupied
states are then the symmetry labels of the bands at k, which is what the
invariants below are built from.

C. Fang, M. J. Gilbert and B. A. Bernevig, Bulk topological invariants in
noninteracting point group symmetric insulators, Phys. Rev. B 86, 115112
(2012), arXiv:1207.5767 (the Chern number modulo n, read from the TeX
source: eqs. ChernC2, ChernC4, ChernC3 and ChernC6)
L. Fu and C. L. Kane, Topological insulators with inversion symmetry,
Phys. Rev. B 76, 045302 (2007), cond-mat/0611341 (the parity Z2)

The rotations are about the z axis, counterclockwise for n>0, so their
eigenvalues give the Chern number of the Cartesian orientation. The Chern
number modulo n is returned with the sign of h.get_chern(), which follows the
order of the lattice vectors: on a left-handed pair, (a1 x a2).z < 0, the
sign is flipped.
"""
import numpy as np
from ..check import require_hermitian
from ..algebra import todense
from ..htk.symmetry import energy_error
from ..kpointstk.kmesh import mesh_valleys
from ..superconductivity import time_reversal_dense

from ..symmetrytk.pointgroup import (SymmetryOperation, CompiledSymmetry,
                                     compile_symmetry)

_FRACTIONS = (0., 1/2, 1/3, 2/3, 1/4, 3/4, 1/6, 5/6)


def rotation_operation(n, center=(0., 0., 0.)):
    """The counterclockwise rotation by 2 pi/n about the z axis through
    center, as a SymmetryOperation"""
    a = 2*np.pi/n
    R = np.array([[np.cos(a), -np.sin(a), 0.],
                  [np.sin(a), np.cos(a), 0.],
                  [0., 0., 1.]])
    return SymmetryOperation(R, center=center, name="C"+str(n))


def inversion_operation(center=(0., 0., 0.)):
    """The inversion r -> 2 center - r, as a SymmetryOperation"""
    return SymmetryOperation(-np.eye(3), center=center, name="I")


def compile_operation(h, op):
    """A CompiledSymmetry of h for op, which is a SymmetryOperation or an
    already compiled one; raises if op is not a symmetry of h"""
    if getattr(getattr(op, "op", op), "time_reversal", False):
        raise ValueError("the eigenvalues of an operation require a unitary one, "
          +"and this one contains time reversal")
    if isinstance(op, CompiledSymmetry): return op
    if not isinstance(op, SymmetryOperation):
        raise TypeError("the operation must be a SymmetryOperation or a "
          +"CompiledSymmetry from symmetrytk.pointgroup, got "
          +type(op).__name__)
    c = compile_symmetry(h, op, noise=energy_error(h))
    if c is None:
        raise ValueError("the operation "+op.name+" about the center "
          +str(op.center.tolist())+" is not a symmetry of this "
          +"Hamiltonian; check the center, or that no term breaks it")
    return c


def invariant_momenta(h, op):
    """The momenta, in fractional coordinates, that op maps onto themselves
    up to a reciprocal lattice vector, among the fractions 0, 1/2, 1/3, 2/3,
    1/4, 3/4, 1/6 and 5/6 of each reciprocal lattice vector. They are found
    from the operation itself rather than from a table, so they follow the
    lattice vectors of the geometry"""
    c = compile_operation(h, op)
    dim = h.dimensionality
    out = []
    for f in np.ndindex(*([len(_FRACTIONS)]*dim)):
        k = np.zeros(3)
        k[:dim] = [_FRACTIONS[i] for i in f]
        d = c.k_image(k) - k
        if np.max(np.abs(d - np.round(d))) < 1e-8: out.append(k)
    return out


def _first_symmetry(h, ops):
    """The first of ops that is a symmetry of h, compiled, or None. One that
    h keeps exactly goes before the ones kept up to the error of its
    mean-field loop (energy_error)"""
    for noise in sorted({0., energy_error(h)}):
        for op in ops:
            c = compile_symmetry(h, op, noise=noise)
            if c is not None: return c
    return None


def _largest_rotation(h, orders, center):
    """The first order n of orders whose rotation C_n about center is a
    symmetry of h, see _first_symmetry, or None"""
    ops = [rotation_operation(n, center) for n in orders]
    c = _first_symmetry(h, ops)
    if c is None: return None
    return next(n for (n, op) in zip(orders, ops) if op is c.op)


def _rotations(h, n, center):
    """The rotations of h about center with an order that divides n, as a
    dictionary from the order to the compiled operation, C_n first; raises
    if one of them is not a symmetry"""
    return {m: compile_operation(h, rotation_operation(m, center))
            for m in (6, 4, 3, 2) if n % m == 0}


def _images(hk_gen, c, k):
    """H(k) taken by every power of the operation c except the identity, as
    pairs (momentum, matrix), and an empty list for an operation without a
    finite order"""
    R, q = c.op.matrix, np.array(k, dtype=float)
    m, power, out = _dense(hk_gen(q)), R, []
    while not np.allclose(power, np.eye(3), atol=1e-6):
        if len(out) == 48: return [] # a rotation by an arbitrary angle
        P, q = c.orbital_operator(q)
        m = P@m@P.conj().T
        out.append((q, m))
        power = R@power
    return out


def _dense(m): return np.array(todense(m), dtype=complex)


def _norm(m): return np.linalg.norm(m, 2) # the largest shift of a level


def _breaking_term(h, c, ks, time_reversal=False):
    """Norm of the term of h that breaks the group of the operation c, the
    largest one of g H g^-1 - H over the momenta ks and the elements g. With
    time_reversal=True the group has time reversal T too, and the norm for T
    is added, since |gT H (gT)^-1 - H| <= |T H T^-1 - H| + |g H g^-1 - H|"""
    hk_gen = h.get_hk_gen()
    r = max(_norm(m - _dense(hk_gen(q)))
            for k in ks for (q, m) in _images(hk_gen, c, k))
    if not time_reversal: return r
    T = time_reversal_dense if h.has_spin else np.conjugate
    return r + max(_norm(T(_dense(hk_gen(-k))) - _dense(hk_gen(k)))
                   for k in ks)


def _require_open_gap(h, ops, nocc, time_reversal=False):
    """Raise unless the invariant read from the symmetry labels of the lowest
    nocc states is the one of h. ops are the operations that were used, the
    first one generates the group. Nothing is asked when h keeps all of them
    exactly, and the rest is for a Hamiltonian that keeps them only up to the
    error of its mean-field loop.

    The labels are those of the symmetrized Hamiltonian H_s, the average of
    g H g^-1 over the group, so H_s - H is the average of g H g^-1 - H and
    its norm is at most r, the largest norm of those differences. On the way
    H + t (H_s - H) from h to H_s no level moves by more than r, by Weyl's
    inequality. So a direct gap larger than 2r over the Brillouin zone stays
    open on the whole way, and an invariant cannot change without closing
    it. A smaller gap can be inverted by the symmetrization: a sublattice
    mass above the spin-orbit gap at K makes a trivial insulator, and the
    labels, which do not see K, give the topological one."""
    if energy_error(h) == 0.: return
    if all(compile_symmetry(h, c.op) is not None for c in ops): return
    c = ops[0]
    dim, n = h.dimensionality, 12 # with the points at 1/2, 1/3, 1/4 and 1/6
    if nocc >= h.intra.shape[0]: return # no level above
    ks = np.zeros((n**dim, 3))
    ks[:, :dim] = np.array(list(np.ndindex(*([n]*dim))))/n
    r = _breaking_term(h, c, ks, time_reversal=time_reversal)
    gap = _smallest_direct_gap(h, nocc, ks, n)
    if gap <= 2*r:
        raise ValueError("this Hamiltonian keeps the operation "+c.op.name
          +" about the center "+str(c.op.center.tolist())+" only up to a "
          +"term of size "+str(r)+", and its smallest direct gap in the "
          +"Brillouin zone is "+str(gap)+". The invariant needs a gap "
          +"larger than twice that term, otherwise the symmetric state can "
          +"be in another phase. If the term is the error of the mean field "
          +"(h.matrix_error="+str(h.matrix_error)+"), use a smaller tol; "
          +"if it is in the model, compute the invariant from the whole "
          +"Brillouin zone, as h.get_chern() does")


def _smallest_direct_gap(h, nocc, ks, n):
    """Smallest direct gap above the lowest nocc bands over the Brillouin
    zone. ks is the mesh of n points per direction, in the order of
    np.ndindex. A local minimization starts in every valley of the mesh and
    at every momentum with the coordinates 0, 1/2, 1/3 and 2/3, among them K
    and K', where a small mass opens a cone narrower than the mesh"""
    from scipy.optimize import minimize
    dim, hk_gen = h.dimensionality, h.get_hk_gen()
    def gap(q):
        k = np.zeros(3)
        k[:dim] = q
        es = np.linalg.eigvalsh(_dense(hk_gen(k)))
        return float(es[nocc] - es[nocc-1])
    gaps = np.array([gap(k[:dim]) for k in ks])
    special = np.all(np.isin(np.round(ks*n), [0, n//2, n//3, 2*n//3]), axis=1)
    starts = set(mesh_valleys(gaps, n, dim)) | set(np.flatnonzero(special))
    simplex = np.vstack([np.zeros(dim), np.eye(dim)])/(2*n)
    out = np.min(gaps)
    for i in sorted(starts):
        q = ks[i, :dim]
        out = min(out, minimize(gap, q, method="Nelder-Mead",
            options={"xatol":1e-9, "fatol":1e-12, "maxiter":400,
                     "initial_simplex":q + simplex}).fun)
    return float(out)


def symmetry_eigenvalues(h, op, k, nocc=None, tol=1e-6):
    """Eigenvalues of the operation op on the occupied states at the
    momentum k, the states below zero energy or the lowest nocc

    op: a SymmetryOperation (see rotation_operation, inversion_operation)
        or a CompiledSymmetry, verified against h
    k: fractional momentum, which op has to map onto itself up to a
        reciprocal lattice vector (see invariant_momenta)

    Returns a complex array sorted by phase. For a spinful Hamiltonian the
    rotation acts on the spin too, so a C_n has eigenvalues with
    lambda^n=-1. The operation is given by its 3x3 matrix, which fixes
    the spin rotation only up to a sign, and the sign taken is that of the
    rotation by an angle between -pi and pi: the matrix of a rotation by
    4 pi/3 gives the eigenvalues of the rotation by -2 pi/3, minus the
    squares of those of C3. A rotation by exactly pi takes its axis with
    the first nonzero component positive (SymmetryOperation.spin_matrix),
    so its labels do not depend on how its matrix was built. Use the
    rotations of rotation_operation, of angle 2 pi/n, for labels that
    follow the powers of one C_n.
    Raises if the occupied states do not span a representation
    of the operation, which happens when the gap closes at k or when nocc
    cuts through a degenerate multiplet. A Hamiltonian from a mean-field
    loop keeps the operation only up to the error of its matrix elements
    (energy_error). Then the labels are those of H(k) averaged over the
    powers of the operation, and the gap at k has to be larger than twice
    the term that breaks the operation there."""
    require_hermitian(h, "the symmetry eigenvalue of the occupied states")
    c = compile_operation(h, op)
    dim = h.dimensionality
    kv = np.zeros(3)
    kv[:dim] = np.array(k, dtype=float)[:dim]
    d = c.k_image(kv) - kv
    if np.max(np.abs(d - np.round(d))) > 1e-8:
        raise ValueError("the operation "+c.op.name+" maps the momentum "
          +str(kv[:dim].tolist())+" onto "+str(c.k_image(kv)[:dim].tolist())
          +", which is not the same momentum, so it has no eigenvalues "
          +"there; use one of invariant_momenta(h,op)")
    hk = _dense(h.get_hk_gen()(kv))
    es = np.linalg.eigvalsh(hk)
    if nocc is None: n = int(np.sum(es < 0.))
    else:
        if not 0 < nocc <= len(es):
            raise ValueError("nocc must be between 1 and the "+str(len(es))
              +" states of the Hamiltonian, got "+str(nocc))
        n = nocc
    if n == 0:
        raise ValueError("there are no occupied states at the momentum "
          +str(kv[:dim].tolist())+"; shift the Fermi level to zero or pass nocc")
    labels, err = _labels(c, hk, kv, n)
    if err <= tol: return labels
    # A Hamiltonian from a mean-field loop keeps the operation only up to the
    # error of its matrix elements. Its labels are then those of H(k) averaged
    # over the powers of the operation, which keeps it exactly. The average
    # moves H(k), and so every level, by at most r, the largest norm of the
    # differences it averages, so the lowest states are still the occupied
    # ones, without a crossing on the way, when the gap at k is above 2r.
    images = []
    if energy_error(h) > 0.: images = [m for (_, m) in _images(h.get_hk_gen(), c, kv)]
    if images:
        r = max(_norm(m - hk) for m in images)
        gap = es[n] - es[n-1] if n < len(es) else np.inf
        if gap > 2*r:
            average = (hk + sum(images))/(len(images)+1)
            labels, err = _labels(c, average, kv, n)
            if err <= tol: return labels
        else:
            raise ValueError("the gap at the momentum "+str(kv[:dim].tolist())
              +" is "+str(gap)+", and this Hamiltonian keeps "+c.op.name
              +" there only up to a term of size "+str(r)+". The gap has to "
              +"be larger than twice that term for the occupied states to "
              +"have labels; use a smaller tol in the mean field "
              +"(h.matrix_error="+str(h.matrix_error)+")")
    raise ValueError("the occupied states at the momentum "
      +str(kv[:dim].tolist())+" are not mapped onto themselves by "
      +c.op.name+" (error "+str(err)+"), so the gap closes there or "
      +"nocc cuts a degenerate multiplet")


def _labels(c, hk, k, n):
    """Eigenvalues of the operation c on the lowest n states of the matrix hk
    at the momentum k, sorted by phase, and how far the operation takes those
    states out of the space they span"""
    U = np.linalg.eigh(hk)[1][:, :n]
    P, _ = c.orbital_operator(k)
    A = U.conj().T@P@U # the operation in the occupied states
    ev = np.linalg.eigvals(A)
    return ev[np.argsort(np.angle(ev))], np.max(np.abs(P@U - U@A))


def chern_mod_n(h, n=None, center=(0., 0., 0.), nocc=None):
    """Chern number modulo n of a two-dimensional insulator with a C_n
    rotation about the z axis, from the rotation eigenvalues of the
    occupied states at the rotation-invariant momenta (Fang, Gilbert and
    Bernevig, arXiv:1207.5767):

        (-1)^C     = prod zeta(Gamma) zeta(X) zeta(Y) zeta(M)   (C2)
        i^C        = prod (-1)^F xi(Gamma) xi(M) zeta(Y)        (C4)
        e^{2 pi i C/3} = prod (-1)^F theta(Gamma) theta(K) theta(K')  (C3)
        e^{i pi C/3}   = prod (-1)^F eta(Gamma) theta(K) zeta(M)      (C6)

    with the product over the occupied bands, zeta, theta, xi and eta the
    eigenvalues of C2, C3, C4 and C6, and F=1 for a spinful Hamiltonian.

    n: 2, 3, 4 or 6; by default the largest of them that is a symmetry. In a
        mean-field state an exact one goes before a larger one that holds
        only up to the error of the loop
    center: a point of the rotation axis, in Cartesian coordinates

    Returns an integer between 0 and n-1. It has the sign convention of
    h.get_chern(), so a Chern number -1 gives n-1, and like h.get_chern() it
    changes sign when a1 and a2 are exchanged."""
    if h.dimensionality != 2:
        raise ValueError("the Chern number modulo n needs a two-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality))
    if n is None:
        n = _largest_rotation(h, (6, 4, 3, 2), center)
        if n is None:
            raise ValueError("this Hamiltonian has no C2, C3, C4 or C6 "
              +"rotation about the z axis through "+str(list(center))
              +"; pass the center of the rotation")
    if n not in (2, 3, 4, 6):
        raise ValueError("n must be one of 2, 3, 4 or 6, got "+str(n))
    ops = _rotations(h, n, center)
    def fixed(m): # momenta fixed by C_m, Gamma first
        return invariant_momenta(h, ops[m])
    gamma = np.zeros(3)
    def is_in(k, ks): return any(np.allclose(k, q) for q in ks)
    if n == 2:
        points = [(2, k) for k in fixed(2)]
        expected = 4
    elif n == 3:
        points = [(3, k) for k in fixed(3)]
        expected = 3
    elif n == 4:
        k4, k2 = fixed(4), fixed(2)
        m = [k for k in k4 if not np.allclose(k, gamma)]
        y = [k for k in k2 if not is_in(k, k4)]
        points = [(4, gamma)] + [(4, k) for k in m] + [(2, y[0])]
        expected = 3 if (len(k4), len(k2)) == (2, 4) else -1
    else:
        k3, k2 = fixed(3), fixed(2)
        kk = [k for k in k3 if not np.allclose(k, gamma)]
        mm = [k for k in k2 if not np.allclose(k, gamma)]
        points = [(6, gamma), (3, kk[0]), (2, mm[0])]
        expected = 3 if (len(fixed(6)), len(k3), len(k2)) == (1, 3, 4) else -1
    if len(points) != expected:
        raise ValueError("found "+str(len(points))+" momenta invariant "
          +"under the rotations of C"+str(n)+" instead of the expected "
          +"ones; the rotation does not act on the lattice as a C"+str(n))
    val = 1.0 + 0j
    counts = {}
    for (m, k) in points:
        ev = symmetry_eigenvalues(h, ops[m], k, nocc=nocc)
        counts[tuple(np.round(k[:2], 4))] = len(ev)
        val *= np.prod(ev)
    _check_filling(counts)
    _require_open_gap(h, list(ops.values()), len(ev))
    if h.has_spin and n != 2: # (-1)^F once per occupied band
        val *= (-1)**len(ev)
    # the rotation is counterclockwise in Cartesian space, so the eigenvalues
    # give the Chern number of the Cartesian orientation, while get_chern
    # follows the order of a1 and a2
    g = h.geometry
    orientation = np.sign(np.cross(g.a1, g.a2)[2])
    x = orientation*np.angle(val)/(2*np.pi)*n # C modulo n, up to roundoff
    if abs(x - np.round(x)) > 1e-4:
        raise ValueError("the product of the rotation eigenvalues is "
          +str(val)+", not an n-th root of unity, so the occupied states "
          +"are not an insulator with this rotation")
    return int(np.round(x)) % n


def _check_filling(counts):
    """Raise unless the number of occupied states is the same at every
    momentum, which a metal breaks"""
    if len(set(counts.values())) != 1:
        raise ValueError("the number of occupied states changes between "
          +"the invariant momenta ("+", ".join(str(list(k))+": "+str(n)
          for (k, n) in counts.items())+"), so the Fermi level crosses a "
          +"band and this is not an insulator")


def inversion_centers(h):
    """Candidate inversion centers: an inversion maps the first site onto
    some site j in the cell R, so its center is the midpoint of r_0 and
    r_j + R, with R in -1, 0, 1 along each lattice vector"""
    g = h.geometry
    dim = h.dimensionality
    vecs = [np.array(v) for v in (g.a1, g.a2, g.a3)[:dim]]
    out = []
    for rj in g.r:
        for R in np.ndindex(*([3]*dim)):
            shift = sum([(R[i]-1)*vecs[i] for i in range(dim)], np.zeros(3))
            out.append((np.array(g.r[0]) + np.array(rj) + shift)/2.)
    return out


def _find_inversion(h, center):
    """The compiled inversion of h, about center or, if center is None,
    about the first candidate of inversion_centers that is a symmetry"""
    if center is not None:
        return compile_operation(h, inversion_operation(center))
    c = _first_symmetry(h, [inversion_operation(r) for r in inversion_centers(h)])
    if c is not None: return c
    raise ValueError("no inversion center was found among the midpoints of "
      +"the first site and its images, so this Hamiltonian has no inversion "
      +"symmetry")


def _parity_counts(h, c, nocc):
    """(n_+, n_-) at each time-reversal-invariant momentum, as a dict"""
    dim = h.dimensionality
    out = {}
    for n in np.ndindex(*([2]*dim)):
        k = np.array(n)/2.
        xi = symmetry_eigenvalues(h, c, k, nocc=nocc)
        if np.max(np.abs(xi - np.round(xi.real))) > 1e-4:
            raise ValueError("the inversion eigenvalues at "+str(k.tolist())
              +" are not +1 or -1: "+str(xi))
        out[n] = (int(np.sum(xi.real > 0.)), int(np.sum(xi.real < 0.)))
    _check_filling({n: sum(v) for (n, v) in out.items()})
    return out


def z4_indicator(h, center=None, nocc=None):
    """Z4 symmetry indicator of a three-dimensional insulator with
    inversion, from the numbers n_+ and n_- of occupied states with parity
    +1 and -1 at the eight time-reversal-invariant momenta K.

    With time reversal and spin (class AII; Khalaf, Po, Vishwanath and
    Watanabe, arXiv:1711.11589, eq. defk1 of the TeX source),

        kappa_1 = (1/4) sum_K (n_+ - n_-)  mod 4,

    where every state of a Kramers pair is counted. kappa_1 = nu_0 mod 2,
    so 1 and 3 are strong topological insulators, and kappa_1 = 2 with all
    the Z2 indices zero is the higher-order topological insulator with
    helical hinge modes, for instance two copies of a strong one.

    Without time reversal (class A, the space group P-1 with magnetism),

        z_4 = (1/2) sum_K (n_+ - n_-)  mod 4,

    which gives the axion angle theta = pi z_4/2 mod 2 pi (Turner, Zhang,
    Mong and Vishwanath, arXiv:1010.4335, eq. magnetoelectric of the TeX
    source). Since z_4 = -sum_K n_- mod 4, the parity constraint of an
    insulator in that paper (eq. constraint, an even total number of
    occupied states of parity -1) makes z_4 even; an odd z_4 means that the
    gap closes somewhere, for instance at Weyl points away from the
    time-reversal-invariant momenta, and this raises. With zero Chern
    numbers, z_4 = 2 is the axion insulator, with chiral hinge modes. Note that for the same time-reversal-symmetric insulator
    z_4 = 2 kappa_1, so the two numbers are not the same quantity.

    The value depends on the inversion center when a weak index is not zero,
    unlike parity_z2. Moving the center by half a lattice vector a_i swaps
    n_+ and n_- at the four momenta with n_i = 1, which changes kappa_1 by
    2 nu_i modulo 4 (and z_4 by twice the Chern number of the plane of
    those four momenta, modulo 4). So for a weak or a strong phase with a
    nonzero weak index only kappa_1 modulo 2, the strong index nu_0, is a
    property of the phase, and kappa_1 = 2 is read as a second-order
    insulator only when every Z2 index is zero, where those centers give the
    same value.

    center: the inversion center, in Cartesian coordinates. By default the
        first one found among the candidates of parity_z2, so with a
        nonzero weak index the value follows that choice

    Returns kappa_1 for a spinful Hamiltonian with time reversal, and z_4
    otherwise, an integer between 0 and 3."""
    if h.dimensionality != 3:
        raise ValueError("the Z4 indicator needs a three-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality)+"; use parity_z2 in two dimensions")
    c = _find_inversion(h, center)
    counts = _parity_counts(h, c, nocc)
    s = sum(p - m for (p, m) in counts.values())
    kramers = h.has_spin and h.has_time_reversal_symmetry()
    _require_open_gap(h, [c], sum(counts[(0, 0, 0)]), time_reversal=kramers)
    if kramers: # kappa_1
        if s % 4 != 0:
            raise ValueError("the sum of n_+ - n_- over the time-reversal-"
              +"invariant momenta is "+str(s)+", not a multiple of 4, so the "
              +"occupied states are not Kramers pairs")
        return (s//4) % 4
    if (s//2) % 2 != 0:
        raise ValueError("z_4 = "+str((s//2) % 4)+" is odd: the total "
          +"number of occupied states of parity -1 at the time-reversal-"
          +"invariant momenta is odd, which no insulator has, so the gap "
          +"closes somewhere else in the Brillouin zone, for instance at Weyl "
          +"points")
    return (s//2) % 4


def parity_z2(h, center=None, nocc=None):
    """Z2 invariant of a time-reversal-symmetric insulator with inversion,
    from the parities of the occupied states at the time-reversal-invariant
    momenta (Fu and Kane, cond-mat/0611341): with n_- the number of
    occupied states of parity -1 at a momentum Gamma_i, even because of the
    Kramers pairs, delta_i = (-1)^(n_-/2), and (-1)^nu = prod_i delta_i.

    center: the inversion center, in Cartesian coordinates. By default it is
        searched among the midpoints of the first site and its images; the
        result does not depend on which inversion center is used, since
        moving the center by half a lattice vector flips the parities at an
        even number of the momenta in each product

    Returns nu (0 or 1) in two dimensions, and the strong and weak indices
    nu0, (nu1, nu2, nu3) in three, in the format of z2_invariant_3d."""
    from ..check import require_spin
    require_spin(h, "the parity Z2 invariant")
    dim = h.dimensionality
    if dim not in (2, 3):
        raise ValueError("the parity Z2 invariant needs a two- or "
          +"three-dimensional Hamiltonian, and this one has dimensionality "
          +str(dim))
    if not h.has_time_reversal_symmetry():
        raise ValueError("the parity Z2 invariant needs time-reversal "
          +"symmetry, which this Hamiltonian breaks; use chern_mod_n or "
          +"the Chern number instead")
    c = _find_inversion(h, center)
    delta = {}
    counts = {}
    for n in np.ndindex(*([2]*dim)):
        k = np.array(n)/2.
        xi = symmetry_eigenvalues(h, c, k, nocc=nocc)
        counts[tuple(k[:dim])] = len(xi)
        if np.max(np.abs(xi - np.round(xi.real))) > 1e-4:
            raise ValueError("the inversion eigenvalues at "+str(k.tolist())
              +" are not +1 or -1: "+str(xi))
        nm = int(np.sum(xi.real < 0.))
        if nm % 2 != 0:
            raise ValueError("the number of occupied states of parity -1 "
              +"at "+str(k.tolist())+" is odd, so the occupied states are "
              +"not Kramers pairs")
        delta[n] = (-1)**(nm//2)
    _check_filling(counts)
    _require_open_gap(h, [c], counts[(0.,)*dim], time_reversal=True)
    nu = int(np.prod(list(delta.values())) < 0)
    if dim == 2: return nu
    weak = tuple(int(np.prod([d for (n, d) in delta.items() if n[i] == 1]) < 0)
                 for i in range(3))
    return (nu, weak)


def _rotation_count(h, m, k, op, nocc):
    """Number of occupied states at k with each eigenvalue
    e^{2 pi i (p-1)/m} of the rotation op, C_m, as an array indexed by p-1"""
    ev = symmetry_eigenvalues(h, op, k, nocc=nocc)
    x = np.angle(ev)/(2*np.pi/m)
    if np.max(np.abs(x - np.round(x))) > 1e-4:
        raise ValueError("the C"+str(m)+" eigenvalues at "+str(list(k[:2]))
          +" are not m-th roots of unity: "+str(ev))
    p = np.round(x).astype(int) % m
    return np.array([np.sum(p == i) for i in range(m)])


def corner_charge(h, n=None, center=(0., 0., 0.), nocc=None):
    """Fractional charge bound to each corner of a C_n-symmetric flake of a
    two-dimensional insulator with time reversal and without spin, in units
    of |e| and modulo 1, from the rotation invariants of the occupied bands
    (Benalcazar, Li and Hughes, arXiv:1809.02142, eq. CornerIndices of the
    TeX source of the main text):

        Q4 = e/4 ([X1] + 2 [M1^(4)] + 3 [M2^(4)])
        Q2 = e/4 (-[X1] - [Y1] + [M1^(2)])
        Q6 = e/4 [M1^(2)] + e/6 [K1^(3)]

    with [Pi_p] = #Pi_p - #Gamma_p, the number of occupied bands with the
    eigenvalue e^{2 pi i (p-1)/n} at the momentum Pi minus the same number at
    Gamma. These Q are electronic charges in units of e<0, so the charge
    returned here, the total of the electrons and the ions, is -Q/e modulo 1.

    The flake is built from whole unit cells centered on the rotation axis,
    so center has to be the center of the unit cell, the Wyckoff position
    1a, and a different choice of unit cell gives a different corner charge.
    The formulas need a vanishing polarization, which is checked from the
    C2 eigenvalues and raises otherwise, since then the edges carry a charge
    that grows with their length. The C3 case is not built: its index uses
    an eigenvalue that is not real, so it depends on which of the two
    valleys is K.

    n: 2, 4 or 6; by default the largest of them that is a symmetry, where an
        exact one goes before one that holds only up to the error of the
        mean-field loop"""
    if h.dimensionality != 2:
        raise ValueError("the corner charge needs a two-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality))
    if h.has_spin:
        raise ValueError("the corner charge formulas hold for a spinless "
          +"Hamiltonian, where a 2 pi rotation is the identity; this one is "
          +"spinful")
    if not h.has_time_reversal_symmetry():
        raise ValueError("the corner charge needs time-reversal symmetry, "
          +"a real Hamiltonian, which this one breaks")
    if n is None:
        n = _largest_rotation(h, (6, 4, 2), center)
        if n is None:
            raise ValueError("this Hamiltonian has no C2, C4 or C6 rotation "
              +"about the z axis through "+str(list(center))
              +"; pass the center of the unit cell")
    if n == 3:
        raise NotImplementedError("the corner charge of a C3-symmetric "
          +"insulator is not built, since its index depends on which valley "
          +"is K; use n=6 when the lattice also has C6")
    if n not in (2, 4, 6):
        raise ValueError("n must be one of 2, 4 or 6, got "+str(n))
    ops = _rotations(h, n, center)
    gamma = np.zeros(3)
    def fixed(m):
        return [k for k in invariant_momenta(h, ops[m])
                if not np.allclose(k, gamma)]
    def count(m, k): return _rotation_count(h, m, k, ops[m], nocc)
    k2 = fixed(2) # the three momenta with C2 other than Gamma
    c2g = count(2, gamma)
    c2 = [count(2, k) for k in k2]
    counts = {(0., 0.): int(np.sum(c2g))}
    for (k, c) in zip(k2, c2): counts[tuple(np.round(k[:2], 4))] = int(np.sum(c))
    if n == 6: # the C6 index uses K too, so its filling is checked as well
        K = fixed(3)[0]
        c3k = count(3, K)
        counts[tuple(np.round(K[:2], 4))] = int(np.sum(c3k))
    _check_filling(counts)
    _require_open_gap(h, list(ops.values()), counts[(0., 0.)],
                      time_reversal=True)
    for (k, c) in zip(k2, c2): # (-1)^{2 p} = prod zeta(X)/zeta(Gamma)
        if (c[1] - c2g[1]) % 2 != 0:
            raise ValueError("the polarization of the occupied bands is not "
              +"zero (the C2 eigenvalues at "+str(list(k[:2]))+" and at Gamma "
              +"differ by an odd number of signs), so the edges are charged "
              +"and the corner charge is not defined")
    if n == 2:
        inv = [c[0] - c2g[0] for c in c2] # [Pi_1] at the three momenta
        M = [i for (i, k) in enumerate(k2) if np.allclose(k[:2], [.5, .5])][0]
        XY = [i for i in range(3) if i != M]
        q = (-inv[XY[0]] - inv[XY[1]] + inv[M])/4.
    elif n == 4:
        k4 = fixed(4)
        X = [k for k in k2 if not any(np.allclose(k, q) for q in k4)][0]
        cg4, cm4 = count(4, gamma), count(4, k4[0])
        x1 = count(2, X)[0] - c2g[0]
        q = (x1 + 2*(cm4[0] - cg4[0]) + 3*(cm4[1] - cg4[1]))/4.
    else:
        m1 = c2[0][0] - c2g[0]
        k1 = c3k[0] - count(3, gamma)[0]
        q = m1/4. + k1/6.
    return float((-q) % 1.)
