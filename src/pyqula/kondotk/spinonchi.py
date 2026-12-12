"""Dynamical spin susceptibility of the slave-rotor mean field of an
Anderson lattice (scftk/andersonlattice.py), for the f orbitals, the
conduction orbitals and the cross terms.

In the slave rotor the f electron is f_s = s_s e^{-i theta}. The rotor
carries the charge and the spinon carries the spin, so the spin of the f
orbital is the spin of its spinon,

    S_f = f^dag sigma f / 2 = s^dag sigma s / 2 ,

since e^{i theta} e^{-i theta} = 1. In the mean field the spinons and the
conduction electrons are free fermions, with the hybridization t conj(X)
and the f hopping tff conj(X_a) X_b, and that is the Hamiltonian h of the
loop. So the spin response of every orbital is the bubble of h, with no
factor X or Z on the vertex: unlike the f spectral function, it is not
suppressed by Z, and a decoupled orbital (Z = 0) keeps a free moment. The
bubble is the one of chitk.localspinchi, in its sign convention,

    chi_ij(q,w) = 1/Nk sum_k sum_mn (f_m - f_n)
        <m,k|A_i|n,k+q> <n,k+q|B_j|m,k> / (e_m - e_n - w + i delta) ,

with (A, B) = (S^z, S^z) for chi^zz and (S^+, S^-) for chi^{+-}, the
response in which S^+ creates the excitation, the same response as
KondoLatticeHamiltonian.get_moment_spinchi (which arXiv:2302.09701 writes
with the commutator <[S^-(t), S^+(0)]>). The static response is negative,
and the spectral weight at positive frequency is +Im chi/pi. With the two
spins the same, chi^{+-} = 2 chi^zz.

The zero-frequency weight. A pair of two degenerate levels, for instance
the two spins of a spinon level that holds one fermion (an odd number of
electrons in a cluster, or a decoupled orbital), has f_m = f_n and gives
nothing to the sum above, while it holds the Curie term of the free
moment in the isothermal static response. Two levels at the same Bloch
momentum, every pair in a finite system and the pairs (k, k) of a mesh,
which enter q = 0, are taken as degenerate when both have a width below
the scale eta = min(delta, T) and their energies differ by less than eta:
below delta the frequency does not resolve them, and below T they are a
free moment. Two levels at different k are taken as degenerate only when
their energies agree to chiAB.DEGENERATE_TOL, as in chitk.localspinchi;
the others stay in the sum above, broadened by delta. The weight is

    C_ij = T/Nk sum_{degenerate pairs} (f_n - f_m)/(e_m - e_n)
           <m|A_i|n> <n|B_j|m> ,

which is f(1 - f) <m|A_i|n><n|B_j|m> for an exact degeneracy, the weight
of a delta(w) in the spin correlation function. By default it is put in
chi as the Lorentzian -C i delta/(T (i delta - w)), as chitk.localspinchi
does, so chi is the one of chitk.localspinchi except for the pairs of one
momentum split by less than eta. With curie=True it is returned apart and
chi does not hold it; then chi(0) - C/T is the isothermal static
response of a finite system, or at q = 0, up to the smoothing by delta of
the pairs between eta and delta. C is the weight of a free moment in a
finite system, and at q = 0 that of the total spin, which is conserved.
In the local response (q=None) of a periodic metal it is a weight of
order 1/Nk, from the pairs of the mesh that happen to be degenerate, such
as k and -k. The local response of a metal is the isothermal one only
with delta well below T and an nk large enough that the spacing of the
levels at the Fermi level is below delta. Since the constraint holds on
average, a spinon level with one fermion has the four states of two
independent spins, so C of an isolated orbital is 1/8 for chi^zz, half of
the 1/4 of a free spin 1/2.

The widths. A bath under the orbitals, gamma_c on the conduction orbitals
and gamma_f on the f orbitals as in kondotk.rotorspectrum, gives the
spinon the width Z gamma_f, since the bath couples to f = s e^{-i theta}.
The Green function of h is then G(z) = (z - h + i W)^-1, with W the
diagonal of the widths, the exact one of a flat bath, and the bubble is

    chi_AB(w) = int de f(e) { Tr[rho(e) A G(e - w + i delta) B]
                            + Tr[G^dag(e + w + i delta) A rho(e) B] } ,

rho(e) = i (G(e) - G(e)^dag)/(2 pi), which is the sum above when W = 0.
With the modes of h - i W, G = sum_n R_n L_n/(z - lam_n), every term is
an integral of f(e) over two poles, which is a difference of digamma
functions,

    int de f(e) / (e - z) = psi(1/2 + i z/(2 pi T)) - i pi/2 + const ,

for z below the real axis, and its conjugate above it. A mode with a
width above eta has no Curie weight: its free moment is a quasi-elastic
peak of width of order Z gamma_f in chi, which chi(0) resolves only with
delta well below Z gamma_f (with delta = Z gamma_f about half of it is
lost). At an exceptional point of h - i W, where two modes coalesce, the
modes are not a basis; there the bubble is the average of the ones with
the widths scaled by 1 + 1e-4 and 1 - 1e-4, which is analytic in the
widths, to an error of order 1e-8.

The cost. Every pair of a mode at k and a mode at k + q is summed, so the
response at one q costs Nk, and the local one (q=None), every pair of
points of the mesh, Nk^2, in numpy arrays: about a minute at nk=60 in 2D
for a cell of one site.

The residual interaction U'(q) of kondotk.momentchi dresses chi^{+-} of
the f orbitals in the random phase approximation; it calls
momentchi.moment_spinchi on h with the temperature of the loop, which
keeps the degenerate pairs of chitk.localspinchi."""
import numpy as np
from scipy.special import digamma, expit

from .. import algebra
from ..chitk.chiAB import DEGENERATE_TOL
from . import pairs as pairstk
from .rotorspectrum import get_anderson_pairs

# the 2 x 2 spin matrices (up, down) of the operators A and B of a component
_SZ = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
_SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128) # c^dag_up c_dn
_SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
COMPONENTS = {"zz": (_SZ, _SZ), "+-": (_SP, _SM)}
ORBITALS = ("f", "c", "both")
COINCIDE = 1e-6 # |a - b|/(2 pi T) below which int f/((e-a)(e-b)) is the
           # derivative of int f/(e-a)
EXCEPTIONAL = 1e6 # condition number of the modes above which h - i W is
           # taken to be at an exceptional point
EXCEPTIONAL_SHIFT = 1e-4 # the relative shift of the widths there
_CHUNK = 2**21 # entries (pairs times energies) of the kernels held at once


def _check_option(name, value, names):
    if value not in names:
        raise ValueError("%s must be one of %s; got %r" % (name,
                ", ".join(repr(x) for x in names), value))


def _selected_sites(pairs, site, orbitals):
    """The sites of the geometry whose spin operators are computed: the f
    orbitals of the selected pairs, their conduction orbitals, or both, the
    f orbitals first"""
    sel = pairstk.select_sites(site, len(pairs))
    f = [pairs[s][1] for s in sel]
    c = [pairs[s][0] for s in sel]
    return np.array({"f": f, "c": c, "both": f + c}[orbitals], dtype=int)


def spinon_widths(h, pairs, gamma_c, gamma_f):
    """The width of every spin orbital of h, from the widths gamma_c of the
    conduction orbitals and gamma_f of the f orbitals, with the spinon
    taking Z gamma_f, as kondotk.rotorspectrum.rotor_spectral_function
    does. None when no orbital has a width."""
    width = pairstk.orbital_widths(h, pairs, gamma_c, gamma_f)
    if width is None: return None
    width = width.copy()
    for m, (c, f) in enumerate(pairs):
        width[[2*f, 2*f+1]] *= abs(h.rotor[m])**2
    return width if np.any(width > 0.0) else None


def _kpoints(h, q, nk):
    """The k-points of the bubble and the k + q of each, None for the local
    response of a periodic system (every pair of points of the mesh)"""
    if h.dimensionality == 0: return np.zeros((1, 3)), np.zeros((1, 3))
    ks = np.array(h.geometry.get_kmesh(nk=nk), dtype=np.float64)
    if q is None: return ks, None
    return ks, ks + np.array(q, dtype=np.float64)


def _bloch(h, ks):
    hk = h.get_hk_gen()
    return [np.asarray(algebra.todense(hk(k)), dtype=np.complex128)
            for k in ks]


# ---------------------------------------------------------------------
# the integrals of the Fermi function over two poles
# ---------------------------------------------------------------------

def _trigamma(x):
    """psi'(x) for complex x with Re x >= 1/2: the recurrence up to
    Re x >= 10 and the asymptotic series there"""
    x = np.array(x, dtype=np.complex128)
    out = np.zeros(x.shape, dtype=np.complex128)
    for i in range(10):
        small = x.real < 10.0
        if not np.any(small): break
        out = out + np.where(small, 1.0/x**2, 0.0)
        x = np.where(small, x + 1.0, x)
    y = 1.0/x
    y2 = y*y
    out += y + y2/2. + y*y2*(1./6. - y2*(1./30. - y2*(1./42. - y2/30.)))
    return out


def _J(z, upper, T):
    """int de f(e)/(e - z) up to a real constant, for z above the real
    axis (upper=True) or below it, a real z being taken just below"""
    x = z/(2.*np.pi*T)
    if upper: return digamma(0.5 - 1j*x) + 0.5j*np.pi
    return digamma(0.5 + 1j*x) - 0.5j*np.pi


def _dJ(z, upper, T):
    x = z/(2.*np.pi*T)
    if upper: return -1j/(2.*np.pi*T)*_trigamma(0.5 - 1j*x)
    return 1j/(2.*np.pi*T)*_trigamma(0.5 + 1j*x)


def _two_poles(a, Ja, b, Jb, upper, T):
    """int de f(e)/((e - a)(e - b)) = (J(a) - J(b))/(a - b), broadcast,
    with the derivative of J where a and b coincide; upper is the side of
    a and b when they are on the same one, None otherwise"""
    d = a - b
    if upper is None: return (Ja - Jb)/d
    close = np.abs(d) < COINCIDE*2.*np.pi*T
    out = (Ja - Jb)/np.where(close, 1.0, d)
    if np.any(close):
        mid = np.broadcast_to(0.5*(a + b), d.shape)[close]
        out[close] = _dJ(mid, upper, T)
    return out


# ---------------------------------------------------------------------
# the modes of h - i W
# ---------------------------------------------------------------------

def _route(h):
    from ..chitk import localspinchi
    if localspinchi.is_spin_degenerate(h): return "degenerate"
    if localspinchi._conserves_sz(h): return "collinear"
    return "spinful"


def _eig(m, w):
    """The modes of the block m - i diag(w): (lam, R, L, condition number),
    from eigh when the block has no width"""
    if not np.any(w > 0.0):
        lam, R = np.linalg.eigh(m)
        return lam.astype(np.complex128), R, np.conjugate(R).T, 1.0
    lam, R = np.linalg.eig(m - 1j*np.diag(w))
    return lam, R, np.linalg.inv(R), np.linalg.cond(R)


def _modes(m, width, route, sites):
    """The modes of the Bloch matrix m - i diag(width), block by block: a
    list of (lam, R, L, spins), with R[s, i, n] the amplitude of the right
    vector n on the spin s of the site i of sites, L[s, n, i] the one of
    the left vector and spins the spin components the block has, and the
    largest condition number of the right vectors. One block of one spin,
    used for the two spins, when h is the same for both; the two spins
    apart when it conserves S_z; the whole matrix otherwise."""
    out, cond = [], 1.0
    def put(lam, R, L, s):
        r, l = R[sites, :], L[:, sites]
        zr, zl = np.zeros_like(r), np.zeros_like(l)
        out.append((lam, np.stack([r, zr] if s == 0 else [zr, r]),
                np.stack([l, zl] if s == 0 else [zl, l]), (s,)))
    if route in ("degenerate", "collinear"):
        for s in (0, 1):
            if s == 0 or route == "collinear":
                lam, R, L, c = _eig(m[s::2, s::2], width[s::2])
                cond = max(cond, c)
            put(lam, R, L, s)
    else:
        lam, R, L, cond = _eig(m, width)
        out.append((lam, np.stack([R[2*sites, :], R[2*sites+1, :]]),
                np.stack([L[:, 2*sites], L[:, 2*sites+1]]), (0, 1)))
    return out, cond


def _side(h, ks, width, route, sites):
    """The modes of every k-point of ks, block by block, joined along the
    modes: a list of (lam, R, L, spins, k index), and the largest
    condition number"""
    blocks, cond = None, 1.0
    for ik, m in enumerate(_bloch(h, ks)):
        b, c = _modes(m, width, route, sites)
        cond = max(cond, c)
        if blocks is None: blocks = [[] for x in b]
        for j, x in enumerate(b): blocks[j].append(x)
    out = []
    for bl in blocks:
        out.append((np.concatenate([x[0] for x in bl]),
                np.concatenate([x[1] for x in bl], axis=2),
                np.concatenate([x[2] for x in bl], axis=1), bl[0][3],
                np.concatenate([np.full(len(x[0]), i) for i, x in
                    enumerate(bl)])))
    return out, cond


class _Poles():
    """The poles of one side of the bubble and the integrals of the Fermi
    function that only depend on them"""
    def __init__(self, block, energies, delta, T):
        self.lam, self.R, self.L, self.spins, self.k = block
        self.spins = list(self.spins)
        lam, w = self.lam[:, None], energies[None, :]
        self.Rd = np.conjugate(np.swapaxes(self.R, 1, 2))
        self.Ld = np.conjugate(np.swapaxes(self.L, 1, 2))
        self.J, self.Jc = _J(self.lam, False, T), \
                _J(np.conjugate(self.lam), True, T)
        # the pole of G(e - w + i delta) and the one of G^dag(e + w + i delta)
        self.lo, self.up = lam + w - 1j*delta, np.conjugate(lam) - w + 1j*delta
        self.Jlo, self.Jup = _J(self.lo, False, T), _J(self.up, True, T)
        self.occ = expit(-self.lam.real/T)

    def part(self, sl):
        """The poles of the slice sl, as an object with the same names"""
        out = _Poles.__new__(_Poles)
        out.spins = self.spins
        for name in ("lam", "R", "L", "Rd", "Ld", "J", "Jc", "lo", "up",
                "Jlo", "Jup", "occ", "k"):
            x = getattr(self, name)
            out.__dict__[name] = x[:, :, sl] if name in ("R", "Ld") else \
                    x[:, sl] if name in ("L", "Rd") else x[sl]
        return out


def _elements(X, o, Y):
    """<x_n| O_i |y_m> for every n, m and site i, with X[s, n, i] the
    rows, Y[s, i, m] the columns and o the spin matrix of O"""
    return np.einsum("sni,st,tim->nmi", X, o, Y)


def _add_pairs(out, C, p1, p2, A, B, energies, delta, T, eta, same):
    """Add to out[w] the bubble of every pair of a pole of p1 (at k) and
    a pole of p2 (at k + q), see the module docstring, and to C the weight
    of the degenerate pairs: those below eta when the two poles are at the
    same Bloch momentum (same[n, m] True), and the exact degeneracies of
    chitk.localspinchi otherwise"""
    (l1, l2) = (p1.lam[:, None], p2.lam[None, :])
    Ea, Fa = _elements(p1.L, A, p2.R), np.swapaxes(_elements(p2.L, B, p1.R),
            0, 1)
    Eb, Fb = _elements(p1.Rd, A, p2.R), np.swapaxes(_elements(p2.L, B,
            p1.Ld), 0, 1)
    Ec, Fc = _elements(p1.Rd, A, p2.Ld), np.swapaxes(_elements(p2.Rd, B,
            p1.Ld), 0, 1)
    # the degenerate pairs, two levels without width at the same energy
    de = (l1 - l2).real
    sharp = (-l1.imag < eta) & (-l2.imag < eta)
    exact = np.abs(de) < DEGENERATE_TOL
    low = sharp & np.where(same, np.abs(de) < eta, exact)
    if np.any(low):
        f1, f2 = p1.occ[:, None], p2.occ[None, :]
        wC = np.where(exact, f1*(1.0 - f1),
                T*(f2 - f1)/np.where(exact, 1.0, de))
        C += np.einsum("nm,nmi,nmj->ij", np.where(low, wC, 0.0), Ea, Fa)
    keep = ~low
    if not np.any(keep): return
    n1 = p1.lam[:, None, None]
    m2 = p2.lam[None, :, None]
    lo, up = p2.lo[None, :, :], p1.up[:, None, :]
    Jlo, Jup = p2.Jlo[None, :, :], p1.Jup[:, None, :]
    K1 = _two_poles(n1, p1.J[:, None, None], lo, Jlo, False, T)
    K2 = _two_poles(np.conjugate(n1), p1.Jc[:, None, None], lo, Jlo, None, T)
    K3 = _two_poles(up, Jup, m2, p2.J[None, :, None], None, T)
    K4 = _two_poles(up, Jup, np.conjugate(m2), p2.Jc[None, :, None], True, T)
    c = 1j/(2.*np.pi)*keep[:, :, None]
    nw, M = len(energies), Ea.shape[-1]
    for E, F, K in ((Ea, Fa, c*K1), (Eb, Fb, c*(K3 - K2)), (Ec, Fc, -c*K4)):
        Y = (E[:, :, :, None]*F[:, :, None, :]).reshape(-1, M*M)
        out += (K.reshape(-1, nw).T@Y).reshape(nw, M, M)


def _couples(A, B, s1, s2):
    """True if the operators A (from the spins s1 to s2) and B (back) can
    connect a block of the spins s1 with one of the spins s2"""
    return np.any(A[np.ix_(s1, s2)] != 0) and np.any(B[np.ix_(s2, s1)] != 0)


def width_bubble(h, sites, component, width=None, q=None, energies=None,
        nk=60, delta=0.05, T=None, _shifted=False):
    """The bubble of h with the widths W of its orbitals (one per spin
    orbital, or None), chi^zz or chi^{+-} of the given sites, M x M per
    energy, without the degenerate pairs, and their weight C (module
    docstring), with eta = min(delta, T) for the pairs of one momentum. Returns (chi, C)."""
    A, B = COMPONENTS[component]
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    norb = h.intra.shape[0]
    W = np.zeros(norb) if width is None else np.asarray(width, dtype=float)
    eta = min(delta, T)
    route = _route(h)
    ks, kq = _kpoints(h, q, nk)
    side1, cond = _side(h, ks, W, route, sites)
    if kq is None: side2 = side1
    else:
        side2, c2 = _side(h, kq, W, route, sites)
        cond = max(cond, c2)
    if cond > EXCEPTIONAL and np.any(W > 0.0) and not _shifted:
        # an exceptional point: the average of the two sides of it
        args = dict(q=q, energies=energies, nk=nk, delta=delta, T=T,
                _shifted=True)
        x1, C1 = width_bubble(h, sites, component,
                W*(1.0 + EXCEPTIONAL_SHIFT), **args)
        x2, C2 = width_bubble(h, sites, component,
                W*(1.0 - EXCEPTIONAL_SHIFT), **args)
        return (x1 + x2)/2., (C1 + C2)/2.
    M = len(sites)
    out = np.zeros((len(energies), M, M), dtype=np.complex128)
    C = np.zeros((M, M), dtype=np.complex128)
    nw = len(energies)
    # the pairs of one Bloch momentum: every pair in 0D and at q = 0
    at_zero = h.dimensionality == 0 or (q is not None and np.allclose(
            np.asarray(q, dtype=float), np.round(np.asarray(q, dtype=float))))
    poles1 = [_Poles(b, energies, delta, T) for b in side1]
    poles2 = poles1 if kq is None else \
            [_Poles(b, energies, delta, T) for b in side2]
    for p1 in poles1:
        for p2 in poles2:
            if not _couples(A, B, p1.spins, p2.spins): continue
            if kq is not None: # the pairs of the same k, k by k
                for ik in range(len(ks)):
                    _add_pairs(out, C, p1.part(p1.k == ik),
                            p2.part(p2.k == ik), A, B, energies, delta, T,
                            eta, at_zero)
                continue
            # every pair of points of the mesh, in pieces of the k side
            step = max(1, _CHUNK//(len(p2.lam)*nw))
            for i in range(0, len(p1.lam), step):
                sl = slice(i, i + step)
                _add_pairs(out, C, p1.part(sl), p2, A, B, energies, delta,
                        T, eta, p1.k[sl][:, None] == p2.k[None, :])
    Nk = len(ks)
    norm = Nk**2 if kq is None else Nk
    return out/norm, C/norm


def _check_rpa_stability(h, U, q, nk, delta, T, fsites):
    """Raise if 1 - U chi^{+-}(q, 0) has an eigenvalue with a real part
    that is not positive at a q of the response, the static kernel of the
    RPA dressing of momentchi.moment_spinchi"""
    from ..chitk import localspinchi
    from .momentchi import _residual_at_q
    nf = len(fsites)
    if q is not None or h.dimensionality == 0:
        q0 = np.zeros(3) if q is None else np.array(q, dtype=float)
        bubbles = [(q0, localspinchi.bare_raising_chi(h, q=q0,
                energies=[0.0], nk=nk, delta=delta, T=T, sites=fsites)[1])]
    else:
        bubbles = localspinchi.bare_raising_chi_on_mesh(h, energies=[0.0],
                nk=nk, delta=delta, T=T, sites=fsites)
    for qi, chi in bubbles:
        ev = np.linalg.eigvals(np.identity(nf) - _residual_at_q(U, qi, nf)
                @chi[0])
        if np.min(ev.real) <= 0.0:
            raise ValueError("the residual interaction U makes the mean "
                    "field unstable: 1 - U chi(q, 0) has the eigenvalue "
                    "%.4g at q = %s, so the RPA response is not the one of "
                    "this state; use a smaller |U|" % (np.min(ev.real),
                    np.round(qi, 6).tolist()))


def spinon_spinchi(h, q=None, energies=np.linspace(0.0, 4.0, 200),
        component="+-", orbitals="f", site=None, U=None, nk=60, delta=0.05,
        T=None, gamma_c=0.0, gamma_f=0.0, curie=False):
    """Dynamical spin susceptibility of the slave-rotor mean field of an
    Anderson lattice, the bubble of the spinons and the conduction
    electrons (see the module docstring for the formula and the sign
    convention).

    h: the Hamiltonian returned by
        AndersonLatticeHamiltonian.get_mean_field_hamiltonian.
    q: momentum in units of the reciprocal lattice vectors. None is the
        local response, the average over the q of the k-mesh, whose cost
        grows as Nk^2. A finite (0D) system has no momentum, and q is
        ignored.
    energies: frequencies.
    component: "+-", the transverse response with S^+ on the first index
        and S^- on the second, as KondoLatticeHamiltonian.get_moment_spinchi,
        or "zz". With the two spins the same, "+-" is twice "zz".
    orbitals: "f" for the f orbitals, "c" for the conduction orbitals of
        the pairs, "both" for the two, the f orbitals first, so that the
        cross terms are the off-diagonal blocks.
    site: index of a moment (a Kondo pair), or a list of them; all of them
        by default.
    U: the residual interaction U'(q) of KondoLatticeHamiltonian.
        get_moment_spinchi, dressed in the random phase approximation;
        only for component="+-" and orbitals="f", without widths and
        without curie. It raises when 1 - U chi(q, 0) is not positive at
        a q of the response, where the mean field is unstable.
    nk: k-mesh of the bubble for each periodic direction.
    delta: broadening of the frequency.
    T: temperature of the occupations, that of the loop by default. This
        differs from KondoLatticeHamiltonian.get_moment_spinchi, whose T
        is delta by default.
    gamma_c, gamma_f: width of the conduction orbitals of the pairs and of
        the f orbitals, a number or one per moment, as in
        get_composite_spectral_function: a flat bath under the orbitals,
        which gives the spinon the width Z gamma_f. A width below
        min(delta, T) is not resolved and the level counts as without
        width; above it, delta should be well below Z gamma_f to resolve
        the quasi-elastic peak of a moment.
    curie: if True, the zero-frequency weight C of the degenerate pairs
        (levels of one momentum closer than min(delta, T), and exact
        degeneracies between different k) is returned apart and taken out
        of chi.

    Returns (energies, chi), chi of shape (number of energies, M, M), with
    M the number of orbitals selected, with the zero-frequency weight as a
    Lorentzian of width delta, so that chi(0) is the isothermal static
    response. With curie=True returns (energies, chi, C), with C the M x M
    zero-frequency weight that chi does not hold; the isothermal static
    response is then chi(0) - C/T. The spectral weight at positive
    frequency is +Im chi/pi."""
    what = "the spin susceptibility of the slave-rotor mean field"
    pairs = get_anderson_pairs(h, what)
    pairstk.get_pairs(h, what) # spinful, no Nambu
    _check_option("component", component, tuple(COMPONENTS))
    _check_option("orbitals", orbitals, ORBITALS)
    if not delta > 0.0:
        raise ValueError("delta must be positive, the broadening of the "
                "frequency; got "+str(delta))
    if T is None: T = h.temperature
    if not T > 0.0:
        raise ValueError("T, the temperature of the occupations, must be "
                "positive; got "+str(T))
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    width = spinon_widths(h, pairs, gamma_c, gamma_f)
    sites = _selected_sites(pairs, site, orbitals)
    if U is not None:
        if component != "+-" or orbitals != "f" or width is not None \
                or curie:
            raise NotImplementedError("the residual interaction U dresses "
                    "the transverse response of the f orbitals without "
                    "widths and with the zero-frequency weight in chi: "
                    "component='+-', orbitals='f', gamma_c=gamma_f=0 and "
                    "curie=False; got component=%r, orbitals=%r, %s and "
                    "curie=%r" % (component, orbitals, "widths" if width
                    is not None else "no widths", curie))
        from . import momentchi
        fsites = [f for (c, f) in pairs]
        _check_rpa_stability(h, U, q, nk, delta, T, fsites)
        es, chi = momentchi.moment_spinchi(h, q=q, energies=energies, U=U,
                nk=nk, delta=delta, T=T)
        sel = pairstk.select_sites(site, len(pairs))
        return es, chi[:, sel][:, :, sel]
    chi, C = width_bubble(h, sites, component, width, q=q,
            energies=energies, nk=nk, delta=delta, T=T)
    if curie: return energies, chi, C
    # the zero-frequency weight as the Lorentzian of chitk.localspinchi
    lor = 1j*delta/(T*(1j*delta - energies))
    return energies, chi - C[None, :, :]*lor[:, None, None]
