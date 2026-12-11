"""SCF engine behind AndersonLatticeHamiltonian (see ../andersonlattice.py
for the public class): the single-site slave-rotor mean field of Florens
and Georges, arXiv:cond-mat/0404334 (Phys. Rev. B 70, 035114), Sec. III.A,
"Anderson impurity model", taken to a lattice of localized orbitals.

The model is an Anderson lattice,

    H = H_c + sum_m [ ef_m n_f,m + (U_m/2) (n_f,m - 1)^2 ]
            + sum_b [ t_b f^dag_m c_{c,R} + h.c. ]
            + sum_{m m' R} tff_{m m' R} f^dag_{m,0} f_{m',R} ,

with H_c the conduction electrons, one localized spinful orbital f_m per
moment, a hybridization t_b on every bond b = (c, m, R) between the
orbital m of the cell 0 and the conduction site c of the cell R, and a
hopping tff between the f orbitals, which can be zero. The
Hubbard term is written around half filling of the orbital, so that ef = 0
is the point of particle-hole symmetry; with the usual form
eps_d n_f + U n_up n_dn, ef = eps_d + U/2.

The f electron is f_s = s_s e^{-i theta}, a spinon times the lowering
operator of a rotor whose angular momentum L counts the charge,
L = n_s - 1, and (U/2)(n_f - 1)^2 = (U/2) L^2 (kondotk/rotor.py). The
simplest mean field decouples the spinons from the rotors, which gives two
problems. The spinons with the conduction electrons are free fermions,

    H_s = H_c + sum_m (ef_m + lam_m) n_s,m
              + sum_b [ t_b conj(X_m) s^dag_m c_{c,R} + h.c. ]
              + sum tff conj(X_m) X_m' s^dag_{m,0} s_{m',R} ,

with X_m = <e^{-i theta_m}>, so the hybridization is renormalized by the
rotor, the f hopping by the rotors of its two ends, and Z_m = |X_m|^2 is
the weight of the quasiparticle. Every rotor is on its own, with

    H_theta,m = (U_m/2) L^2 + h_m L + A_m e^{-i theta} + conj(A_m) e^{i theta},
    A_m = sum_b conj(t_b) sum_s <c^dag_{c,R,s} s_m,s>
          + sum tff_{m' m} conj(X_m') sum_s <s^dag_{m',s} s_{m,s}> ,

the second sum over the f hoppings into m, h_m = -lam_m, and the
constraint is held on average, <n_s,m> = 1 + <L>_m. These are Eq.
Heff_f_AIM, Heff_rotor_AIM and Veff_AIM to h_AIM of the paper, for N = 2
and with K cos(theta) written as A e^{-i theta} + h.c. (K = 2A for a real
A); the f hopping is decoupled in the same way, as the hopping of the
Hubbard model in Sec. IV of the paper, with the rotors of its two ends
taken apart. In general every hopping a^dag_i a_j that touches an f
orbital is renormalized in H_s by conj(phi_i) phi_j, with phi = X on the
f orbitals and 1 on the conduction ones, and A_m is the sum of
t_ij <a^dag_i a_j> conj(phi_i) over the hoppings into m. The decoupling
leaves the constant -2 Re(A_m X_m) per moment, which counts every
hopping once per rotor at its ends.

With an f hopping and V = 0 this is the single-site rotor mean field of
the Hubbard model, with its Mott transition where X vanishes: for a
uniform X at T = 0, A = e_kin conj(X), with e_kin the kinetic energy of
the bare f band per site, and the perturbative rotor gives
U_c = 4 |e_kin|, 16/pi for a half-filled chain with hopping 1.

At large U the rotor is perturbative, X_m = -4 conj(A_m)/U_m, so the
hybridization of the spinons is t conj(X) = -(4|t|^2/U) sum_s <c^dag s>,
which is the field of the Kondo lattice mean field (scftk/kondolattice.py),
V = -(J/2) sum_s <c^dag f>, with J = 8 |t|^2/U: the Coqblin-Schrieffer
coupling of the Schrieffer-Wolff transformation of the symmetric Anderson
model, which for N = 2 is the J of J S.s. The spinon bands then go to those
of the Kondo lattice, and the f electron keeps a weight Z = 16|A|^2/U^2 of
them; the rest of its weight is in the Hubbard bands
(kondotk/rotorspectrum.py).

The multipliers. For fixed fields (X, A) the function

    G(lam, mu) = Omega_band(lam, mu) + sum_m [ F_theta,m(h_m = -lam_m) - lam_m ]
                 + mu N ,

with Omega_band the grand potential of the spinon bands and F_theta,m the
free energy of the rotor, is concave in (lam, mu): both are free energies
of a Hamiltonian linear in the multiplier. Its derivative in lam_m is
n_s,m - 1 - <L>_m, and in mu it is N - n_band. Its maximum holds every
constraint and, with a held number, the number of electrons, and it is
found by the damped Newton search of scftk.kondolattice.hold_occupations,
with the response d<L>/dh of the rotor added to the Hessian. The number
counted by the bands, conduction electrons and spinons, is the number of
electrons, since n_s = n_f.

A moment with U = 0 has no rotor: X = 1, lam = 0 and no constraint, which
is the bare hybridization of the Anderson lattice without interaction."""
import numpy as np

from .convergence import record_charge, check_charge, dm_charge
from .kondolattice import field_residual, constraint_levels, \
        constraint_function, constraint_hessian, exact_chemical_potential, \
        band_grand_potential, onsite_bonds, function_bonds, _minus, \
        free_moments, _f_weight, DAMP_MIN, NEWTON_STEPS
from ..kondotk.rotor import rotor_state
from ..multihopping import MultiHopping


SEARCH_START = 1e-4 # the largest tol of the search of the multipliers
DECAY = 1e-2 # a loop that stops with every X below DECAY times the largest
           # X of the loop, and an error that did not fall by half in its
           # last 10 iterations, reports a field that decays
ACCELERATION_DEPTH = 5 # the past iterations of the Anderson acceleration of
           # the fields X and A, 0 for plain linear mixing


class FieldAcceleration():
    """Anderson acceleration (Walker and Ni, SIAM J. Numer. Anal. 49, 1715)
    of the fixed point x = F(x) of the fields, with the depth of the module
    constant ACCELERATION_DEPTH and the linear mixing mix as its damping:

        x' = x + mix g - (dX + mix dG) gamma ,  g = F(x) - x ,

    with dX and dG the differences of the last iterates and residuals, and
    gamma the least squares solution of dG gamma = g. With no past iterates
    it is linear mixing. The past is dropped when the residual grows by more
    than RESTART, since the secants taken across a jump fit neither side.
    scale divides every component, so that X and A count the same in the
    least squares.

    X = 0 is a fixed point of every moment, the atomic limit, also where it
    is unstable, and a secant step can land on it: from a seed X = 1 the
    first iterates fall fast towards a small Z, and their line crosses
    zero. A step can also turn the phase of X, which is a gauge, so that a
    seed would not keep its phase. So for a moment whose X moves away from
    the linear mixing x + mix g by more than half of the size of the
    latter, X and A take the linear mixing, and the other moments keep the
    accelerated step: every X keeps at least half of the size of its
    linear step and turns its phase by less than 30 degrees. A field that
    decays towards X = 0 then decays as with linear mixing, and the loop
    reports it (see DECAY), while the moments that do not decay are still
    accelerated (an open chain where some orbitals decouple).

    parts: for every moment of X, the indices of its components in the
    vector, the two of X and the two of A."""
    RESTART = 4.0

    def __init__(self, mix, scale, parts=None):
        self.mix, self.scale = mix, scale
        self.parts = parts
        self.xs, self.gs = [], []

    def __call__(self, x, fx):
        new = self.step(x, fx)
        if self.parts is not None and len(self.parts):
            linear = x + self.mix*(fx - x)
            X = lambda v: v[self.parts[:, 0]] + 1j*v[self.parts[:, 1]]
            far = np.abs(X(new) - X(linear)) > 0.5*np.abs(X(linear))
            out = self.parts[far].ravel()
            new[out] = linear[out]
        return new

    def step(self, x, fx):
        x, g = x/self.scale, (fx - x)/self.scale
        if len(self.gs) and np.linalg.norm(g) > \
                self.RESTART*np.linalg.norm(self.gs[-1]):
            self.xs, self.gs = [], []
        self.xs.append(x)
        self.gs.append(g)
        self.xs = self.xs[-(ACCELERATION_DEPTH + 1):]
        self.gs = self.gs[-(ACCELERATION_DEPTH + 1):]
        new = x + self.mix*g
        if len(self.gs) > 1:
            dX = np.diff(np.array(self.xs), axis=0).T
            dG = np.diff(np.array(self.gs), axis=0).T
            gamma = np.linalg.lstsq(dG, g, rcond=1e-10)[0]
            new = new - (dX + self.mix*dG)@gamma
        return new*self.scale


class AndersonLatticeSCF():
    """Result of anderson_lattice_mean_field: .hamiltonian (the spinon
    mean field), .converged, .total_energy (the grand potential per unit
    cell, or the free energy Omega + mu N with a held number), .rotor (X_m
    = <e^{-i theta_m}>, one per moment), .quasiparticle_weight (Z_m =
    |X_m|^2), .rotor_coupling (A_m), .f_occupation (<n_f,m>),
    .constraint_lambda (lam_m), .hubbard_U (U_m), .f_level (ef_m),
    .anderson_bonds (the bonds (c, m, R, t_b)), .conduction_electrons and
    .electrons (per unit cell, without and with the f electrons)."""
    pass


def anderson_bonds(h0, pairs, V, rcut=None):
    """The hybridization bonds (c, m, R, t_b) of V: a number is the onsite
    hybridization of every moment with the conduction site of its pair,
    and a function V(rc, rm) of the position of a conduction site and of
    the site of the moment gives every bond up to rcut, with a complex
    amplitude allowed (scftk.kondolattice.function_bonds)."""
    if not callable(V):
        if np.ndim(V) != 0 or not np.isfinite(V):
            raise ValueError("the hybridization V must be a finite number "
                    "or a function V(rc, rm) of two positions; got "+repr(V))
        if rcut is not None:
            raise ValueError("rcut is the range of a hybridization given as "
                    "a function V(rc, rm); with a number V the hybridization "
                    "is onsite and has no range, so leave rcut out; got "
                    "rcut="+str(rcut))
        if V == 0.0: return [] # no hybridization
        return [(c, m, R, complex(V)) for (c, m, R, x) in
                onsite_bonds(pairs, 1.0)]
    def checked(rc, rm):
        x = V(rc, rm)
        if np.ndim(x) != 0 or not np.isfinite(x):
            raise ValueError("the hybridization V(rc, rm) must be a finite "
                    "number; got %r for rc=%s, rm=%s" % (x, rc, rm))
        return x
    g = h0.geometry
    fs = {fi for (ci, fi) in pairs}
    cs = [i for i in range(len(g.r)) if i not in fs] # the conduction sites
    where = {c: i for i, c in enumerate(cs)}
    local = [(where[ci], fi) for (ci, fi) in pairs]
    cells = [g.a1, g.a2, g.a3][:g.dimensionality]
    bonds = function_bonds(local, np.array(g.r)[cs], cells, checked,
            rcut=rcut, amplitude=True)
    return [(cs[c], m, R, tb) for (c, m, R, tb) in bonds]


def f_hoppings(h0, pairs, tff, rcut=None):
    """The hoppings between the f orbitals of tff, as bonds (m', m, R, t)
    with t the element [f_m, f_m'] of the hopping of direction R, the
    amplitude of t f^dag_{m,0} f_{m',R}: a number is the hopping between
    every two moments at the smallest distance between moments, the first
    neighbors, and a function tff(ra, rb) of the positions of two moments
    gives the amplitude of f^dag(ra) f(rb) for every pair up to rcut, with
    tff(rb, ra) = conj(tff(ra, rb)) so that the Hamiltonian is Hermitian.
    The position of a moment is the one of its conduction site."""
    g = h0.geometry
    cells = [g.a1, g.a2, g.a3][:g.dimensionality]
    r = np.array(g.r)[[ci for (ci, fi) in pairs]] # where the moments sit
    local = [(m, m) for m in range(len(pairs))]
    if not callable(tff):
        if np.ndim(tff) != 0 or not np.isfinite(tff):
            raise ValueError("the f hopping tff must be a finite number or a "
                    "function tff(ra, rb) of two positions; got "+repr(tff))
        if tff == 0.0 or len(pairs) == 0: return []
        # the smallest distance between two moments, in neighboring cells too
        # every cell within the length of the shortest lattice vector, an
        # upper bound of that distance, also for a skewed cell
        shifts = [np.zeros(3)]
        if len(cells):
            A = np.array(cells, dtype=float)
            span = np.max(np.linalg.norm(r[:, None, :] - r[None, :, :],
                axis=2))
            reach = np.min(np.linalg.norm(A, axis=1)) + span
            nc = int(np.ceil(reach*np.max(np.linalg.norm(np.linalg.pinv(A),
                axis=0)))) + 1
            for n in np.ndindex(*([2*nc + 1]*len(cells))):
                shifts.append((np.array(n) - nc)@A)
        dist = [np.linalg.norm(r[:, None, :] + R - r[None, :, :], axis=2)
                for R in shifts]
        dist = np.concatenate([d.ravel() for d in dist])
        dist = dist[dist > 1e-6]
        if len(dist) == 0: return []
        d1, t0 = float(np.min(dist)), tff
        fun = lambda ra, rb: t0 if abs(np.linalg.norm(ra - rb) - d1) < 1e-6 \
                else 0.0
        rcut = d1
    else: fun = tff
    def element(rc, rm): # [f(rm), f(rc)]
        if np.linalg.norm(rc - rm) < 1e-6: return 0.0 # the orbital itself
        x = fun(rm, rc)
        if np.ndim(x) != 0 or not np.isfinite(x):
            raise ValueError("the f hopping tff(ra, rb) must be a finite "
                    "number; got %r for ra=%s, rb=%s" % (x, rm, rc))
        if abs(fun(rc, rm) - np.conjugate(x)) > 1e-12*(1. + abs(x)):
            raise ValueError("the f hopping must be Hermitian, "
                    "tff(rb, ra) = conj(tff(ra, rb)); got tff(ra, rb)=%r and "
                    "tff(rb, ra)=%r for ra=%s, rb=%s" % (x, fun(rc, rm), rm,
                        rc))
        return x
    return function_bonds(local, r, cells, element, rcut=rcut,
            amplitude=True)


def per_moment(x, n, name, what):
    """A number for every moment, or one per moment"""
    x = np.asarray(x)
    if x.ndim == 0: x = np.full(n, x)
    if x.shape != (n,) or not np.all(np.isfinite(x)) \
            or np.any(np.imag(x) != 0.0):
        raise ValueError("%s, %s, must be a real number or one per moment "
                "(%d here); got %r" % (name, what, n, x))
    return np.real(x).astype(np.float64)


def _seed(mf, n):
    """The starting X (one per moment) and lam, from mf=(X, lam) or the
    defaults X = 1, the value without interaction, and lam = 0"""
    if mf is None: return np.ones(n, dtype=np.complex128), np.zeros(n)
    X, lam = mf
    out = []
    for (x, name, dtype) in ((X, "X", np.complex128),
            (lam, "lam", np.float64)):
        x = np.asarray(x, dtype=dtype)
        if x.ndim == 0: x = np.full(n, x, dtype=dtype)
        if x.shape != (n,) or not np.all(np.isfinite(x)):
            raise ValueError("the seed mf=(X, lam) needs one finite %s per "
                    "moment, %d of them here, or a number for all; got %r"
                    % (name, n, x))
        out.append(x.copy())
    return tuple(out)


def split_f_hoppings(hop, forb):
    """Split the hoppings of the Hamiltonian before the loop into the ones
    that do not touch an f orbital, with the onsite block of every orbital
    (a level, a Zeeman field: f^dag_a f_b = s^dag_a s_b), and the ones
    that do, which carry the rotors: a hopping f^dag_m c is
    s^dag_m e^{i theta_m} c, and a hopping between two f orbitals,
    f^dag_m f_m' = s^dag_m s_m' e^{i theta_m} e^{-i theta_m'}, carries the
    rotors of both ends. So does the hopping of an orbital to its own copy
    in another cell, whose rotor is another one.

    Returns two dictionaries of matrices with the keys of hop: the rest,
    and the hoppings of the f orbitals, which the loop refuses (they come
    through V and tff instead)."""
    norb = np.asarray(hop[(0, 0, 0)]).shape[0]
    moment = np.full(norb, -1) # the moment of every spin orbital, -1 for c
    for m, pair in enumerate(forb): moment[pair] = m
    isf = moment >= 0
    rest, rot = {}, {}
    for d, M in hop.items():
        d = tuple(int(x) for x in d)
        M = np.array(M, dtype=np.complex128)
        touch = isf[:, None] | isf[None, :]
        if d == (0, 0, 0): # the onsite block of every orbital stays
            touch &= moment[:, None] != moment[None, :]
        rot[d] = np.where(touch, M, 0.0)
        rest[d] = np.where(touch, 0.0, M)
    return rest, rot


def free_placement(f, ks, forb, levels, free, lam, mu, T, ntot, rotors):
    """The chemical potential and the lam of the free moments, those whose
    spinon is decoupled (X t = 0), from a point that holds the constraints
    and the number, as scftk.kondolattice.free_placement does for the
    Kondo lattice.

    The spinon levels of a decoupled moment hold 1 + <L> at a fixed
    lam_m - mu, and <L> moves with h = -lam only by the tails
    exp(-U/2T) of the rotor, so the direction (lam_m + x, mu + x) is flat
    up to those tails and to the ones of the other levels. Inside a gap
    of a finite system the search then stops at a mu that depends on its
    path, and the Hubbard poles of the moment, at ef + lam - mu + dE,
    move with it. The levels of the free moments (more than half of their
    weight on the f orbitals of the free moments, two per free moment at
    every k) are taken out of the count: mu is the exact solution of the
    count of the other levels (exact_chemical_potential), which hold the
    number minus the charge sum_m (1 + <L>_m) of the free moments, and
    the lam of the free moments move by one common shift to where their
    own levels hold that charge at that mu. The charge depends on lam
    through the tails of the rotor, so this is repeated until it does not
    move.

    Returns lam and mu, for the caller to keep when they hold the
    constraints to its tol, or None when the levels of the free moments
    cannot be told apart (one of them is degenerate with a level of the
    rest, which then fixes mu itself)."""
    nfree = np.count_nonzero(free)
    rest, own = [], []
    for (es, wf) in levels: # one piece of the k-mesh at a time
        mine = _f_weight(wf)[:, free, :].sum(axis=1) > 0.5
        if np.any(np.count_nonzero(mine, axis=1) != 2*nfree): return None
        rest.append(es[~mine])
        own.append(es[mine])
    lam = np.array(lam, dtype=np.float64)
    nk = len(ks)
    for it in range(20):
        charge = sum(1.0 + rotors(m, -lam[m]).L for m in np.nonzero(free)[0])
        new = exact_chemical_potential(rest, mu, T, (ntot - charge)*nk)
        mine = exact_chemical_potential(own, mu, T, charge*nk)
        shift = new - mine
        lam[free] += shift
        own = [e + shift for e in own] # the levels of the free moments
        mu = new
        if abs(shift) < 1e-14*(1. + abs(mu)) and it > 0: break
    return lam, mu


def hold_constraint(f, ks, forb, active, lam, mu, T, ntot, rotors, tol,
        free=None, cache=None):
    """The multipliers lam of the moments with a rotor (the mask active)
    and, with a held number ntot of electrons per cell, the chemical
    potential mu, at which <n_s,m> = 1 + <L>_m on every active moment and
    the bands hold ntot: the maximum of the concave function G of the
    module docstring, by the damped Newton search of
    scftk.kondolattice.hold_occupations. f is the Bloch generator of the
    spinon Hamiltonian without lam and mu, rotors(m, h) the state of the
    rotor of the moment m at the multiplier h (kondotk.rotor.rotor_state).
    ntot None holds mu fixed. free: the moments tried as free with a held
    number (a mask, see free_placement), or None.

    The Hessian costs many times a point, so it is kept: a dictionary
    cache carries the last one from one call to the next, as the fields
    of the loop move little, and after a step that is taken the Hessian is
    built again only when the error of the constraints did not fall by
    half. A step with an old Hessian that is not taken builds it again
    before the damping grows. This changes the path of the search and not
    the point that it finds.

    Returns lam, mu and the largest error of the constraints and of the
    number."""
    nm = len(lam)
    idx = list(np.nonzero(active)[0]) + ([nm] if ntot is not None else [])
    if len(idx) == 0: return lam, mu, 0.0

    def point(lam, mu):
        levels = constraint_levels(f, ks, forb, lam)
        value, grad = constraint_function(levels, lam, mu, T, 1.0,
                0.0 if ntot is None else ntot)
        chi = np.zeros(nm)
        for m in np.nonzero(active)[0]:
            st = rotors(m, -lam[m])
            value += st.free_energy
            grad[m] -= st.L
            chi[m] = st.chi
        return levels, value, grad, chi

    lam, mu = np.array(lam, dtype=np.float64), float(mu)
    levels, value, grad, chi = point(lam, mu)
    hess, damp, old = None, DAMP_MIN, False # old: a Hessian of another point
    if cache is not None and cache.get("idx") == idx:
        hess, old = cache["hess"], True
    for step in range(NEWTON_STEPS + 1):
        held = np.max(np.abs(grad[idx])) < tol
        if held or step == NEWTON_STEPS:
            if ntot is None: break
            if held and free is not None and np.any(free):
                trial = free_placement(f, ks, forb, levels, free, lam, mu,
                        T, ntot, rotors)
                if trial is not None:
                    tl = point(*trial)
                    if np.max(np.abs(tl[2][idx])) < tol:
                        lam, mu = trial
                        levels, value, grad, chi = tl
                        break
            # the exact solution of the count at these levels, which
            # places mu in the middle of a gap of a finite system
            mu = exact_chemical_potential([e for (e, w) in levels], mu, T,
                    ntot*len(ks))
            levels, value, grad, chi = point(lam, mu)
            if np.max(np.abs(grad[idx])) < tol or step == NEWTON_STEPS: break
            hess = None
        if hess is None:
            hess = constraint_hessian(levels, mu, T)
            hess[:nm, :nm] += np.diag(chi) # the rotors, d<L>/dh
            hess = hess[np.ix_(idx, idx)]
            old = False
            if cache is not None: cache["hess"], cache["idx"] = hess, idx
        dx = np.linalg.solve(damp/T*np.identity(len(idx)) - hess, grad[idx])
        new = np.append(lam, mu)
        new[idx] += dx
        trial = point(new[:nm], new[nm])
        if trial[1] >= value - 1e-12*(1. + abs(value)): # not a decrease
            error = np.max(np.abs(grad[idx]))
            lam, mu = new[:nm], new[nm]
            levels, value, grad, chi = trial
            if np.max(np.abs(grad[idx])) > 0.5*error: hess = None
            else: old = True # kept for the next step
            damp = max(damp/3., DAMP_MIN)
        elif old: hess = None # build it at this point first
        else: damp = damp*10.
    return lam, mu, float(np.max(np.abs(grad[idx])))


def anderson_lattice_mean_field(h0, pairs, U=1.0, V=1.0, ef=0.0, tff=0.0,
        rcut=None, fermi=None, electrons=None, mf=None, nk=8, mix=0.5, tol=1e-6,
        maxiter=1000, T=1e-2):
    """Self-consistent slave-rotor mean field of the Anderson lattice of
    the module docstring.

    h0: the conduction electrons with one localized orbital per moment,
        without hopping (spinful, dense), as AndersonLatticeHamiltonian
        builds it.
    pairs: (c, f) site pairs, one per moment: the f site of the orbital and
        the conduction site it sits on, whose position is the one of the
        moment in V(rc, rm).
    U: Hubbard repulsion of the f orbitals, a number or one per moment,
        not negative. U=0 is the Anderson lattice without interaction.
    V: hybridization, a number for the onsite one, t f^dag c with the
        conduction site of the pair, or a function V(rc, rm) of the
        position rc of a conduction site and rm of the moment, the
        amplitude of that bond, which can be complex, for every bond up to
        rcut. A function is the form factor of the orbital: the moment
        hybridizes with sum_b V_b c_b, and its one rotor renormalizes every
        bond by the same X.
    ef: level of the f orbitals from the point of particle-hole symmetry,
        a number or one per moment; ef = eps_d + U/2 for the form
        eps_d n + U n_up n_dn.
    tff: hopping between the f orbitals, a number for every two moments at
        the smallest distance between moments, or a function tff(ra, rb)
        of the positions of two moments, the amplitude of f^dag(ra) f(rb),
        Hermitian, for every pair up to rcut. Each end carries its rotor,
        so the spinons hop with tff conj(X_a) X_b. A hopping of an f
        orbital written in h0 is refused: on the fused geometry a term
        such as a Rashba coupling reaches the f orbitals too, and it
        would be taken as a hybridization and an f hopping.
    rcut: range of a V or a tff given as a function; None keeps every pair
        of a finite system and means 5.0 for a periodic one.
    fermi: chemical potential held fixed in the loop, 0 by default.
    electrons: number of electrons per unit cell (in the whole system for
        a finite one) held in the loop, conduction and f electrons
        together, in place of fermi. The loop finds the chemical
        potential. Needs T > 0.
    mf: seed (X, lam), a number or one per moment each; default (1, 0),
        the state without interaction. X = 0 and V = 0 are always a
        solution, the atomic limit, so a seed with X = 0 stays there.
    nk, T: k-mesh and temperature of the Fermi and Boltzmann functions of
        the loop, kept on the result as h.nk and h.temperature.
    mix, tol, maxiter: damping of the Anderson acceleration of X and A
        (FieldAcceleration, the linear mixing of the first step), the
        tolerance on their relative change, on the constraints and on the
        number, and the largest number of iterations (None for no
        limit)."""
    if not T > 0.0:
        raise ValueError("the slave-rotor mean field needs a temperature "
                "T > 0, at which the occupations and the rotor are smooth "
                "functions of the multipliers; got T=%r" % (T,))
    fsites = [int(fi) for (ci, fi) in pairs]
    if len(set(fsites)) != len(fsites):
        raise ValueError("every f site holds one moment, with one pair "
                "(c, f); put the bonds to other conduction sites in a "
                "function V(rc, rm); got the pairs %s" % (pairs,))
    nm = len(fsites)
    U = per_moment(U, nm, "U", "the Hubbard repulsion of the f orbitals")
    if np.any(U < 0.0):
        raise ValueError("U, the Hubbard repulsion of the f orbitals, must "
                "not be negative; got %r" % (U,))
    ef = per_moment(ef, nm, "ef", "the level of the f orbitals")
    bonds = anderson_bonds(h0, pairs, V, rcut=rcut if callable(V) else None)
    if rcut is not None and not callable(V) and not callable(tff):
        raise ValueError("rcut is the range of a V or a tff given as a "
                "function; with numbers they have no range, so leave rcut "
                "out; got rcut="+str(rcut))
    fbonds = f_hoppings(h0, pairs, tff, rcut=rcut if callable(tff) else None)
    active = U > 0.0 # the moments with a rotor
    h1 = h0.get_dense()
    h1.nk, h1.temperature = nk, T
    h1.filling = h1.filling_nk = None
    norb = h1.intra.shape[0]
    forb = np.array([[2*fi, 2*fi+1] for fi in fsites], dtype=int)
    # the hoppings of the f orbitals, those of the Hamiltonian and the
    # bonds of V, which carry the rotors. t f^dag_{f,0} c_{c,R} is the
    # element [f, c] of the hopping of direction R, and its conjugate the
    # element [c, f] of direction -R, as for the Kondo bonds of
    # scftk/kondolattice.py
    hop0, rot = split_f_hoppings(h1.get_dict(), forb)
    for d, M in rot.items():
        if np.any(np.abs(M) > 1e-12):
            pair = np.nonzero(np.abs(M) > 1e-12)
            raise ValueError("an f orbital has a hopping in the Hamiltonian "
                    "before the loop (the element %s of the direction %s), "
                    "which the slave-rotor mean field would take with the "
                    "rotors of its ends. Give the hybridization with V and "
                    "the hopping between f orbitals with tff, and add only "
                    "onsite terms to the f orbitals: a term for the "
                    "conduction electrons, such as a Rashba coupling, goes "
                    "into hc before AndersonLatticeHamiltonian(hc), since on "
                    "the fused geometry it also couples the f orbitals"
                    % ((int(pair[0][0]), int(pair[1][0])), d))
    for (c, m, R, t) in bonds:
        R = tuple(int(x) for x in R)
        for d in (R, _minus(R)):
            if d not in rot:
                rot[d] = np.zeros((norb, norb), dtype=np.complex128)
        for s in (0, 1):
            rot[R][2*fsites[m]+s, 2*c+s] += t
            rot[_minus(R)][2*c+s, 2*fsites[m]+s] += np.conjugate(t)
    for (mp, m, R, t) in fbonds: # t f^dag_{m,0} f_{m',R}
        R = tuple(int(x) for x in R)
        if R not in rot:
            rot[R] = np.zeros((norb, norb), dtype=np.complex128)
        for s in (0, 1):
            rot[R][2*fsites[m]+s, 2*fsites[mp]+s] += t
    rot = {d: M for (d, M) in rot.items() if np.any(M != 0.0)}
    for d, M in rot.items(): # the hopping of -d is the adjoint of the one of d
        back = rot.get(_minus(d), np.zeros_like(M))
        if np.max(np.abs(M - np.conjugate(back).T)) > 1e-10*(1. +
                np.max(np.abs(M))):
            raise ValueError("the hoppings of V and tff are not Hermitian "
                    "between the directions %s and %s: a function V(rc, rm) "
                    "or tff(ra, rb) of a periodic system must depend only on "
                    "the positions relative to the lattice, the same in every "
                    "cell" % (d, _minus(d)))
    # the moments with a rotor whose X is a field of the loop: a moment
    # without hoppings has A = 0, and X = 0 exactly, the atomic limit
    bonded = np.array([any(np.any(M[pair, :] != 0.0) or
        np.any(M[:, pair] != 0.0) for M in rot.values()) for pair in forb],
        dtype=bool)
    ks = np.array(h1.geometry.get_kmesh(nk=nk))
    ntot = None
    if electrons is not None:
        if fermi is not None:
            raise ValueError("electrons holds the number of electrons and "
                    "finds the chemical potential, and fermi holds the "
                    "chemical potential, so only one of the two can be "
                    "given; got electrons=%r and fermi=%r" % (electrons,
                        fermi))
        if np.ndim(electrons) != 0 or not np.isfinite(electrons) \
                or not 0.0 < float(np.real(electrons)) < norb:
            raise ValueError("electrons, the number of electrons per unit "
                    "cell held in the loop, must be a number between 0 and "
                    "the %d spin orbitals of the cell, both excluded; got %r"
                    % (norb, electrons))
        ntot = float(np.real(electrons))
        mu = 0.0
    else:
        if fermi is None: fermi = 0.0
        if np.ndim(fermi) != 0 or not np.isfinite(fermi) \
                or np.imag(fermi) != 0.0:
            raise ValueError("fermi, the chemical potential held fixed in "
                    "the loop, must be a real number; got "+repr(fermi))
        mu = float(np.real(fermi))
    X, lam = _seed(mf, nm)
    X[~active] = 1.0 # no rotor, the bare hoppings
    X[active & ~bonded] = 0.0 # a rotor without hoppings
    lam[~active] = 0.0
    ds = [(0, 0, 0)] + sorted(set(rot) - {(0, 0, 0)})

    def phases(X):
        """<e^{-i theta}> of every spin orbital: X on the f orbitals, 1 on
        the conduction ones"""
        phi = np.ones(norb, dtype=np.complex128)
        phi[forb] = X[:, None]
        return phi

    def build(X, lam):
        """The spinon Hamiltonian at these fields, without mu. Every
        hopping a^dag_i a_j of an f orbital is renormalized by the rotors
        of its ends, conj(phi_i) phi_j (see phases)"""
        phi = phases(X)
        out = {d: M*np.conjugate(phi)[:, None]*phi[None, :]
                for (d, M) in rot.items()}
        if (0, 0, 0) not in out:
            out[(0, 0, 0)] = np.zeros((norb, norb), dtype=np.complex128)
        for m, fi in enumerate(fsites):
            for s in (0, 1):
                out[(0, 0, 0)][2*fi+s, 2*fi+s] += ef[m] + lam[m]
        h = h1.copy()
        h.set_multihopping(MultiHopping(hop0) + MultiHopping(out))
        return h

    def evaluate(X, lam, mu):
        h = build(X, lam)
        h.fermi = mu
        h.shift_fermi(-mu)
        dms = h.get_density_matrix(nk=nk, T=T, ds=ds)
        dm = dms[(0, 0, 0)]
        ns = np.array([(dm[2*fi, 2*fi] + dm[2*fi+1, 2*fi+1]).real
                for fi in fsites])
        return h, coupling(X, dms), ns, dm_charge(dms)

    def coupling(X, dms):
        """A_m, the coefficient of e^{-i theta_m} in the energy of the
        hoppings, sum_{i, j in m} t_ij <a^dag_i a_j> conj(phi_i), with
        <a^dag_{i,0} a_{j,d}> the element [i, j] of the density matrix of
        direction d (as for the Kondo bonds of scftk/kondolattice.py,
        where it is sum_b conj(t_b) sum_s <c^dag_{c,R,s} s_{f,0,s}>)"""
        phi = phases(X)
        col = np.zeros(norb, dtype=np.complex128)
        for (d, M) in rot.items():
            col += np.sum(M*dms[d]*np.conjugate(phi)[:, None], axis=0)
        return col[forb].sum(axis=1)

    def spinon_hops(X):
        """The largest hopping of the spinon of every moment"""
        phi = phases(X)
        out = np.zeros(nm)
        for M in rot.values():
            a = np.abs(M*np.conjugate(phi)[:, None]*phi[None, :])
            for m, pair in enumerate(forb):
                out[m] = max(out[m], np.max(a[pair, :]), np.max(a[:, pair]))
        return out

    def rotors_at(A):
        return lambda m, h: rotor_state(U[m], h, A[m], T)

    def fields(A, lam):
        """X and <L> of the rotors at the coupling A"""
        Xn, L = np.ones(nm, dtype=np.complex128), np.zeros(nm)
        for m in np.nonzero(active)[0]:
            st = rotor_state(U[m], -lam[m], A[m], T)
            Xn[m], L[m] = st.X, st.L
        return Xn, L

    inner = max(1e-2*tol, 1e-12)
    hessians = {} # the last Hessian of the multipliers, see hold_constraint
    A = evaluate(X, lam, mu)[1] # the first coupling of the rotors
    ite, miss = 0, 0.0
    sel = active & bonded # the moments whose X is a field
    def pack(X, A): # the fields as one real vector
        return np.concatenate([X[sel].real, X[sel].imag, A.real, A.imag])
    amax = np.max(np.abs(A), initial=0.0) # the scale of A, or 1 without
    scale = np.concatenate([np.ones(2*np.count_nonzero(sel)),
        np.full(2*nm, amax if amax > 0.0 else 1.0)])
    nsel = np.count_nonzero(sel)
    accelerate = FieldAcceleration(mix, scale, parts=np.array([[i, nsel+i,
        2*nsel+m, 2*nsel+nm+m] for (i, m) in enumerate(np.nonzero(sel)[0])],
        dtype=int).reshape(-1, 4))
    largest = np.max(np.abs(X[sel]), initial=0.0) # the largest size of X
    # the multipliers are held to 1e-2 times the error of the last
    # iteration, and to 1e-2 tol at the end: far from the fixed point a
    # tighter search only costs Newton steps (an inexact Newton method)
    search, diff = SEARCH_START, np.inf
    errors = [] # the error of every iteration
    while True:
        search = max(inner, min(search, 1e-2*diff))
        gen = build(X, np.zeros(nm)).get_hk_gen()
        free = None
        if ntot is not None: # the moments whose spinon is decoupled
            free = active & free_moments(spinon_hops(X), inner)
        lam, mu, miss = hold_constraint(gen, ks, forb, active, lam, mu, T,
                ntot, rotors_at(A), search, free=free, cache=hessians)
        h, An, ns, ntotal = evaluate(X, lam, mu)
        Xn, L = fields(An, lam)
        diff = max(field_residual(X[active & bonded],
                    Xn[active & bonded]),
                field_residual(A, An),
                np.max(np.abs((ns - 1.0 - L)[active]), initial=0.0))
        if ntot is not None: diff = max(diff, abs(ntotal - ntot))
        errors.append(diff)
        done = diff < tol
        stop = done or not miss < search or \
                (maxiter is not None and ite >= maxiter)
        if stop:
            break
        if ACCELERATION_DEPTH > 0:
            x = accelerate(pack(X, A), pack(Xn, An))
            X = np.where(active, X, 1.0)
            X[sel] = x[:nsel] + 1j*x[nsel:2*nsel]
            A = x[2*nsel:2*nsel+nm] + 1j*x[2*nsel+nm:]
        else:
            X = np.where(active, (1 - mix)*X + mix*Xn, 1.0)
            A = (1 - mix)*A + mix*An
        X[active & ~bonded] = Xn[active & ~bonded] # 0, not a field
        largest = max(largest, np.max(np.abs(X[sel]), initial=0.0))
        ite += 1
    scf = AndersonLatticeSCF()
    scf.hamiltonian = h
    scf.converged = bool(done and miss < search)
    scf.iterations, scf.residual, scf.tol = ite, diff, tol
    # the fields of h: X, and the coupling A that h gives, whose rotor
    # gives X back to tol
    scf.rotor = X.copy()
    scf.quasiparticle_weight = np.abs(X)**2
    scf.rotor_coupling = An
    scf.f_occupation = ns
    scf.constraint_lambda = lam
    scf.hubbard_U, scf.f_level = U, ef
    scf.anderson_bonds = list(bonds)
    scf.electrons = ntotal
    scf.conduction_electrons = ntotal - np.sum(ns)
    # the grand potential per cell: the spinon bands (h is measured from
    # mu), the rotors and the constants of the constraint and of the
    # decoupling, stationary in X, A and the multipliers at the fixed
    # point; with a held number, Omega + mu N
    from ..htk.eigenvectors import peigvalsh_bloch
    es = peigvalsh_bloch(h.get_hk_gen(), ks)
    etot = band_grand_potential(es, T)/len(ks)
    for m in np.nonzero(active)[0]:
        st = rotor_state(U[m], -lam[m], An[m], T)
        etot += st.free_energy - lam[m] - 2.0*np.real(An[m]*X[m])
    if ntot is not None: etot += mu*ntot
    scf.total_energy = float(etot)
    # a field that decays has an error relative to the field that does not
    # fall, while a loop slow towards a small X has one that falls
    size = np.max(np.abs(X[sel]), initial=0.0)
    stuck = len(errors) > 10 and errors[-1] > 0.5*errors[-11]
    if not done and miss < search and size < DECAY*largest and stuck:
        scf.held_by = "decaying"
        scf.held_message = ("The rotor fields X fell from %.2e to %.2e: the "
                "hybridized state does not exist at this temperature, or not "
                "from this seed, and the loop goes to X = 0, the atomic limit, "
                "the state of free moments with only the Hubbard bands. That "
                "state is the solution of the seed mf=(0, 0); a lower T, a "
                "larger hybridization or a smaller U gives the hybridized one, "
                "and in a finite system the spacing of the levels near the "
                "Fermi energy must be below the Kondo scale" % (largest, size))
    if not miss < search:
        scf.held_by = "multipliers"
        scf.multipliers_error = miss
        scf.held_message = ("The Newton search on them stops at its cap of "
                "%d steps (scftk.kondolattice.NEWTON_STEPS)" % NEWTON_STEPS)
    record_charge(scf, ntotal, ntot, T=T, nkpoints=len(ks), engine="exact")
    return check_charge(scf)
