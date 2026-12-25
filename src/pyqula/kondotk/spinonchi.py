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

The static part. With the broadening alone the sum above, called L(w)
from here on, is not the isothermal static response at w = 0. A pair of
levels at a distance d = e_m - e_n has the isothermal response
F = (f_m - f_n)/d, the derivative of the Fermi function when d = 0, and
L(0) holds only F d/(d + i delta) of it. The two degenerate spin states
of a spinon level that holds one fermion (an odd number of electrons in a
cluster, or a decoupled orbital) give nothing at all, while they hold the
Curie term of the free moment. The reason is that the broadening lets the
density matrix relax at the rate delta to the equilibrium without the
field. The populations relax to the equilibrium in the field, which is
the isothermal response X = 1/Nk sum_k sum_mn F <m|A_i|n><n|B_j|m>, so
the response of a relaxing system is

    L(w) + [X - L(w)] i delta/(i delta - w) ,

which is F (d + i delta)/(d - w + i delta) for a pair, the pole of the sum
above, and F i delta/(i delta - w), the Lorentzian of a free moment, for
d = 0. A constant rate also gives every pair a tail 1/w in Im chi, and the
spin weight, the integral of Im chi/(pi (1 - exp(-w/T))) over w, then
grows with the logarithm of the largest frequency. The relaxation acts at
the thermal frequencies, so it is cut at G = 5 T,

    chi(w) = L(w) + [X - L(w)] i delta/(i delta - w) i G/(i G - w) .

This is the response for every pair, with no threshold that says which
levels are degenerate:

- chi(0) = X, the derivative of the magnetization in a field at the fields
  of the converged mean field, for every delta, on the k-mesh used.
- The poles are on the side of the ones of L, so chi is causal.
- At large w it is L(w) up to 1/w^2, so the integral of Im chi^{+-}/pi over
  w is minus the magnetization of the orbital, as for L.
- Im chi(w)/w at w = 0 goes to the sum over the pairs of -pi F delta(d)
  for delta -> 0 on a dense k-mesh, the rate of the nuclear relaxation.
- It depends on the energies and not on the momenta, so a unit cell and a
  supercell of the same crystal give the same chi, on the mesh of the same
  Bloch states, and chi(q) goes to the one at q = 0.

A line at w = d well above delta is the one of L up to order delta/d. The
number 5 is a choice. For the chain with U=4, V=0.8 and fermi=-1.2, the
spin weight of chi^{+-} of the f orbital at q = 1/4 (nk=400, |w| < 20) is

    T      delta   G = 3 T   5 T     10 T    exact <S^- S^+>
    0.05   0.05    0.277     0.287   0.306   0.267
    0.05   0.01    0.270     0.272   0.276   0.267
    0.01   0.05    0.310     0.329   0.365   0.313

and Im chi/w at w = 0 has a factor 1 + delta/G: at T=0.05 it is 31, 28
and 26 for delta=0.05, and 45, 44 and 43 for delta=0.01, where the limit
delta -> 0 is 55. So chi(0) does not depend on G, and at a finite frequency
of order T the choice matters when delta is not below T.

The weight C. With curie=True the two parts are returned apart: chi is
then L(w), and C = T (L(0) - X), so chi(0) - C/T is the isothermal static
response. For a pair of degenerate levels C is f(1 - f)
<m|A_i|n><n|B_j|m>, the weight of a delta(w) in the spin correlation
function, and a pair at a distance d well above delta adds only the
fraction delta^2/d^2 of its static response. In a finite system, with
delta well below the spacing of the levels, C is the weight of a free
moment, and at q = 0 that of the total spin, which is conserved. In a
metal it also holds the pairs of levels at the Fermi level closer than
about delta, and goes to zero with delta when the k-mesh is dense. Since
the constraint holds on average, a spinon level with one fermion has the
four states of two independent spins, so C of an isolated orbital is 1/8
for chi^zz, half of the 1/4 of a free spin 1/2.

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

for z below the real axis, and its conjugate above it. With widths L is
this bubble and X the same one at w = 0 and delta = 0. The free moment is
then a quasi-elastic peak of width of order Z gamma_f, and delta should be
well below it for its shape to be the one of the widths. At an exceptional
point of h - i W, where two modes coalesce, the modes are not a basis;
there L and X are the average of the ones with the widths scaled by
1 + 1e-4 and 1 - 1e-4. L and X are analytic in the widths, so the error is
of second order: 5e-9 at most, for values up to 1, for two orbitals with a
hybridization 0.5 and a difference of the widths of 1, with T = 0.05 and 1
and delta = 0.05 and 0.4.

The cost. Every pair of a mode at k and a mode at k + q is summed, so the
response at one q costs Nk, and the local one (q=None), every pair of
points of the mesh, Nk^2, in numpy arrays: about a minute at nk=60 in 2D
for a cell of one site.

The residual interaction U'(q) of kondotk.momentchi dresses chi^{+-} of
the f orbitals in the random phase approximation. The response that it
dresses is the chi(w) above at every q, so U=0 and U=None are the same
number, and the mean field is unstable where 1 - U' X(q) is not
positive. There L and X come from chitk.localspinchi."""
import numpy as np
from scipy.special import digamma

from .. import algebra
from ..chitk.chiAB import _q_vector
from . import pairs as pairstk
from .rotorspectrum import get_anderson_pairs
from .thermal import trigamma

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
THERMAL_CUTOFF = 5.0 # the cutoff G of the relaxation over T, see the
           # module docstring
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

def _J(z, upper, T):
    """int de f(e)/(e - z) up to a real constant, for z above the real
    axis (upper=True) or below it, a real z being taken just below"""
    x = z/(2.*np.pi*T)
    if upper: return digamma(0.5 - 1j*x) + 0.5j*np.pi
    return digamma(0.5 + 1j*x) - 0.5j*np.pi


def _dJ(z, upper, T):
    x = z/(2.*np.pi*T)
    if upper: return -1j/(2.*np.pi*T)*trigamma(0.5 - 1j*x)
    return 1j/(2.*np.pi*T)*trigamma(0.5 + 1j*x)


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

    def part(self, sl):
        """The poles of the slice sl, as an object with the same names"""
        out = _Poles.__new__(_Poles)
        out.spins = self.spins
        for name in ("lam", "R", "L", "Rd", "Ld", "J", "Jc", "lo", "up",
                "Jlo", "Jup", "k"):
            x = getattr(self, name)
            out.__dict__[name] = x[:, :, sl] if name in ("R", "Ld") else \
                    x[:, sl] if name in ("L", "Rd") else x[sl]
        return out


def _elements(X, o, Y):
    """<x_n| O_i |y_m> for every n, m and site i, with X[s, n, i] the
    rows, Y[s, i, m] the columns and o the spin matrix of O"""
    return np.einsum("sni,st,tim->nmi", X, o, Y)


def _add_pairs(out, X, p1, p2, A, B, energies, delta, T):
    """Add to out[w] the bubble of every pair of a pole of p1 (at k) and
    a pole of p2 (at k + q), and to X their isothermal static response, see
    the module docstring"""
    (l1, l2) = (p1.lam[:, None], p2.lam[None, :])
    Ea, Fa = _elements(p1.L, A, p2.R), np.swapaxes(_elements(p2.L, B, p1.R),
            0, 1)
    Eb, Fb = _elements(p1.Rd, A, p2.R), np.swapaxes(_elements(p2.L, B,
            p1.Ld), 0, 1)
    Ec, Fc = _elements(p1.Rd, A, p2.Ld), np.swapaxes(_elements(p2.Rd, B,
            p1.Ld), 0, 1)
    # the static response: the terms below at w = 0 and delta = 0, K2 = K3
    S1 = _two_poles(l1, p1.J[:, None], l2, p2.J[None, :], False, T)
    S4 = _two_poles(np.conjugate(l1), p1.Jc[:, None], np.conjugate(l2),
            p2.Jc[None, :], True, T)
    c = 1j/(2.*np.pi)
    for E, F, K in ((Ea, Fa, S1), (Ec, Fc, -S4)):
        X += c*np.einsum("nm,nmi,nmj->ij", K, E, F)
    n1 = p1.lam[:, None, None]
    m2 = p2.lam[None, :, None]
    lo, up = p2.lo[None, :, :], p1.up[:, None, :]
    Jlo, Jup = p2.Jlo[None, :, :], p1.Jup[:, None, :]
    K1 = _two_poles(n1, p1.J[:, None, None], lo, Jlo, False, T)
    K2 = _two_poles(np.conjugate(n1), p1.Jc[:, None, None], lo, Jlo, None, T)
    K3 = _two_poles(up, Jup, m2, p2.J[None, :, None], None, T)
    K4 = _two_poles(up, Jup, np.conjugate(m2), p2.Jc[None, :, None], True, T)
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
    """The two parts of the response of h with the widths W of its orbitals
    (one per spin orbital, or None), chi^zz or chi^{+-} of the given sites:
    the bubble L of every pair of levels, M x M per energy, and the
    isothermal static response X, M x M (module docstring). Returns
    (L, X)."""
    A, B = COMPONENTS[component]
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    norb = h.intra.shape[0]
    W = np.zeros(norb) if width is None else np.asarray(width, dtype=float)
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
        L1, X1 = width_bubble(h, sites, component,
                W*(1.0 + EXCEPTIONAL_SHIFT), **args)
        L2, X2 = width_bubble(h, sites, component,
                W*(1.0 - EXCEPTIONAL_SHIFT), **args)
        return (L1 + L2)/2., (X1 + X2)/2.
    M = len(sites)
    out = np.zeros((len(energies), M, M), dtype=np.complex128)
    X = np.zeros((M, M), dtype=np.complex128)
    nw = len(energies)
    poles1 = [_Poles(b, energies, delta, T) for b in side1]
    poles2 = poles1 if kq is None else \
            [_Poles(b, energies, delta, T) for b in side2]
    for p1 in poles1:
        for p2 in poles2:
            if not _couples(A, B, p1.spins, p2.spins): continue
            if kq is not None: # the pairs of one k, k by k
                for ik in range(len(ks)):
                    _add_pairs(out, X, p1.part(p1.k == ik),
                            p2.part(p2.k == ik), A, B, energies, delta, T)
                continue
            # every pair of points of the mesh, in pieces of the k side
            step = max(1, _CHUNK//(len(p2.lam)*nw))
            for i in range(0, len(p1.lam), step):
                sl = slice(i, i + step)
                _add_pairs(out, X, p1.part(sl), p2, A, B, energies, delta,
                        T)
    Nk = len(ks)
    norm = Nk**2 if kq is None else Nk
    return out/norm, X/norm


def _relaxed(L, X, energies, delta, T):
    """The response from the bubble L, one matrix per energy, and the
    isothermal static response X (module docstring)"""
    g = THERMAL_CUTOFF*T
    a = 1j*delta/(1j*delta - energies)*1j*g/(1j*g - energies)
    return L + (X[None] - L)*a[:, None, None]


def _relaxed_rpa(h, U, q, energies, nk, delta, T, fsites):
    """The transverse response of the f orbitals dressed with the residual
    interaction U, with the bare one of _relaxed at every q. L and X come
    from chitk.localspinchi, which diagonalizes every point of the mesh
    once: X is its response at zero frequency and delta=0. There the
    exactly degenerate pairs enter at zero frequency only, so the response
    at any other one, 1e-30, is the one without them, and their Lorentzian
    is taken out of the bubble."""
    from ..chitk import localspinchi as lsc
    from .momentchi import rpa_response
    kw = dict(nk=nk, T=T, sites=fsites)
    static = dict(energies=[0.0, 1e-30], delta=0.0, **kw)
    dynamic = dict(energies=energies, delta=delta, **kw)
    lor = (1j*delta/(1j*delta - energies))[:, None, None]
    def bubble(chi, X):
        return _relaxed(chi - (X[0] - X[1])[None]*lor, X[0], energies,
                delta, T)
    def at_q(raising):
        f = lsc.bare_raising_chi if raising else lsc.bare_spin_chi
        return bubble(f(h, q=q, **dynamic)[1], f(h, q=q, **static)[1])
    def on_mesh(raising):
        f = lsc.bare_raising_chi_on_mesh if raising else \
                lsc.bare_spin_chi_on_mesh
        for (qi, chi), (qi, X) in zip(f(h, **dynamic), f(h, **static)):
            yield qi, bubble(chi, X)
    return rpa_response(h, U, q, len(fsites), at_q, on_mesh)


def _check_rpa_stability(h, U, q, nk, T, fsites):
    """Raise if 1 - U chi^{+-}(q, 0), with the isothermal static response
    of the bubble, has an eigenvalue with a real part that is not positive
    at a q of the response"""
    from ..chitk import localspinchi
    from .momentchi import _residual_at_q
    nf = len(fsites)
    args = dict(energies=[0.0], nk=nk, delta=0.0, T=T, sites=fsites)
    if q is not None or h.dimensionality == 0:
        q0 = np.zeros(3) if q is None else np.array(q, dtype=float)
        bubbles = [(q0, localspinchi.bare_raising_chi(h, q=q0, **args)[1])]
    else:
        bubbles = localspinchi.bare_raising_chi_on_mesh(h, **args)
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
        a q of the response, where the mean field is unstable. U=0 is the
        response without U.
    nk: k-mesh of the bubble for each periodic direction.
    delta: broadening of the frequency.
    T: temperature of the occupations, that of the loop by default, as
        in KondoLatticeHamiltonian.get_moment_spinchi.
    gamma_c, gamma_f: width of the conduction orbitals of the pairs and of
        the f orbitals, a number or one per moment, as in
        get_composite_spectral_function: a flat bath under the orbitals,
        which gives the spinon the width Z gamma_f. delta should be well
        below Z gamma_f to resolve the quasi-elastic peak of a moment.
    curie: if True, the two parts of the response are returned apart: chi
        is the bubble broadened by delta alone, and C the weight at zero
        frequency that it misses, the Curie weight of a free moment.

    Returns (energies, chi), chi of shape (number of energies, M, M), with
    M the number of orbitals selected. chi(0) is the isothermal static
    response for every delta. With curie=True returns (energies, chi, C),
    with C an M x M matrix, and the isothermal static response is
    chi(0) - C/T. The spectral weight at positive frequency is
    +Im chi/pi. At a frequency below delta, and of order T, the line shape
    is resolved only with delta below T (module docstring)."""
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
    if q is not None: q = _q_vector(q) # three components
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
        fsites = [f for (c, f) in pairs]
        _check_rpa_stability(h, U, q, nk, T, fsites)
        chi = _relaxed_rpa(h, U, q, energies, nk, delta, T, fsites)
        sel = pairstk.select_sites(site, len(pairs))
        return energies, chi[:, sel][:, :, sel]
    ws = np.append(energies, 0.0) # the last one for the weight C
    L, X = width_bubble(h, sites, component, width, q=q, energies=ws, nk=nk,
            delta=delta, T=T)
    if curie: return energies, L[:-1], T*(L[-1] - X)
    return energies, _relaxed(L[:-1], X, energies, delta, T)
