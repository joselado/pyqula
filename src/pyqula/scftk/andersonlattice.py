"""SCF engine behind AndersonLatticeHamiltonian (see ../andersonlattice.py
for the public class): the single-site slave-rotor mean field of Florens
and Georges, arXiv:cond-mat/0404334 (Phys. Rev. B 70, 035114), Sec. III.A,
"Anderson impurity model", taken to a lattice of localized orbitals.

The model is an Anderson lattice,

    H = H_c + sum_m [ ef_m n_f,m + (U_m/2) (n_f,m - 1)^2 ]
            + sum_b [ t_b f^dag_m c_{c,R} + h.c. ] ,

with H_c the conduction electrons, one localized spinful orbital f_m per
moment, and a hybridization t_b on every bond b = (c, m, R) between the
orbital m of the cell 0 and the conduction site c of the cell R. The
Hubbard term is written around half filling of the orbital, so that ef = 0
is the point of particle-hole symmetry; with the usual form
eps_d n_f + U n_up n_dn, ef = eps_d + U/2.

The f electron is f_s = s_s e^{-i theta}, a spinon times the lowering
operator of a rotor whose angular momentum L counts the charge,
L = n_s - 1, and (U/2)(n_f - 1)^2 = (U/2) L^2 (kondotk/rotor.py). The
simplest mean field decouples the spinons from the rotors, which gives two
problems. The spinons with the conduction electrons are free fermions,

    H_s = H_c + sum_m (ef_m + lam_m) n_s,m
              + sum_b [ t_b conj(X_m) s^dag_m c_{c,R} + h.c. ] ,

with X_m = <e^{-i theta_m}>, so the hybridization is renormalized by the
rotor and Z_m = |X_m|^2 is the weight of the quasiparticle. Every rotor is
on its own, with

    H_theta,m = (U_m/2) L^2 + h_m L + A_m e^{-i theta} + conj(A_m) e^{i theta},
    A_m = sum_b conj(t_b) sum_s <c^dag_{c,R,s} s_m,s> ,

h_m = -lam_m, and the constraint is held on average,
<n_s,m> = 1 + <L>_m. These are Eq. Heff_f_AIM, Heff_rotor_AIM and
Veff_AIM to h_AIM of the paper, for N = 2 and with K cos(theta) written as
A e^{-i theta} + h.c. (K = 2A for a real A). The decoupling leaves the
constant -2 Re(A_m X_m) per moment.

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
        DAMP_MIN, NEWTON_STEPS
from ..kondotk.rotor import rotor_state
from ..multihopping import MultiHopping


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


def bare_f_hopping(hop, forb):
    """Refuse a Hamiltonian whose f orbitals are coupled to any other
    orbital, or to their own copies in other cells, before the loop. An
    onsite term of the orbital, f^dag_a f_b = s^dag_a s_b (a level, a
    Zeeman field), goes to the spinons as it is. A hopping f^dag_m c
    carries the rotor, s^dag e^{i theta} c, and a hopping between two f
    orbitals the two rotors, so taken as it is in the spinon Hamiltonian
    it would be the bare one, and it would not enter the rotor. Such a term
    comes from a hopping added on the fused geometry (a Rashba term, a
    neighbor hopping), where the f sites are at distance 1 from their
    conduction sites. The hybridization goes through V instead."""
    for d, m in hop.items():
        m = np.asarray(m)
        for pair in forb:
            rows = m[pair, :].copy()
            cols = m[:, pair].copy()
            if tuple(d) == (0, 0, 0): # the onsite block of the orbital
                rows[:, pair] = 0.0
                cols[pair, :] = 0.0
            if np.any(np.abs(rows) > 1e-12) or np.any(np.abs(cols) > 1e-12):
                raise ValueError("the f orbital of the site %d has a hopping "
                        "in the Hamiltonian before the loop (in the direction "
                        "%s), which the slave-rotor mean field cannot take "
                        "as it is, since it carries the rotor of the orbital. "
                        "Give the hybridization with V, and add only onsite "
                        "terms to the f orbitals" % (pair[0]//2,
                            tuple(int(x) for x in d)))


def hold_constraint(f, ks, forb, active, lam, mu, T, ntot, rotors, tol):
    """The multipliers lam of the moments with a rotor (the mask active)
    and, with a held number ntot of electrons per cell, the chemical
    potential mu, at which <n_s,m> = 1 + <L>_m on every active moment and
    the bands hold ntot: the maximum of the concave function G of the
    module docstring, by the damped Newton search of
    scftk.kondolattice.hold_occupations. f is the Bloch generator of the
    spinon Hamiltonian without lam and mu, rotors(m, h) the state of the
    rotor of the moment m at the multiplier h (kondotk.rotor.rotor_state).
    ntot None holds mu fixed.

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
    hess, damp = None, DAMP_MIN
    for step in range(NEWTON_STEPS + 1):
        held = np.max(np.abs(grad[idx])) < tol
        if held or step == NEWTON_STEPS:
            if ntot is None: break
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
        dx = np.linalg.solve(damp/T*np.identity(len(idx)) - hess, grad[idx])
        new = np.append(lam, mu)
        new[idx] += dx
        trial = point(new[:nm], new[nm])
        if trial[1] >= value - 1e-12*(1. + abs(value)): # not a decrease
            lam, mu = new[:nm], new[nm]
            levels, value, grad, chi = trial
            hess = None
            damp = max(damp/3., DAMP_MIN)
        else: damp = damp*10.
    return lam, mu, float(np.max(np.abs(grad[idx])))


def anderson_lattice_mean_field(h0, pairs, U=1.0, V=1.0, ef=0.0, rcut=None,
        fermi=None, electrons=None, mf=None, nk=8, mix=0.5, tol=1e-6,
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
    rcut: range of a V given as a function; None keeps every pair of a
        finite system and means 5.0 for a periodic one.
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
    mix, tol, maxiter: linear mixing of X and A, the tolerance on their
        relative change, on the constraints and on the number, and the
        largest number of iterations (None for no limit)."""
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
    bonds = anderson_bonds(h0, pairs, V, rcut=rcut)
    # the moments with a rotor whose X is a field of the loop: a moment
    # without bonds has A = 0, and X = 0 exactly, the atomic limit
    bonded = np.zeros(nm, dtype=bool)
    bonded[[b[1] for b in bonds]] = True
    active = U > 0.0 # the moments with a rotor
    cb = np.array([b[0] for b in bonds], dtype=int)
    mb = np.array([b[1] for b in bonds], dtype=int)
    fb = np.array([fsites[m] for m in mb], dtype=int)
    Rb = [tuple(int(x) for x in b[2]) for b in bonds]
    tb = np.array([b[3] for b in bonds], dtype=np.complex128)
    h1 = h0.get_dense()
    h1.nk, h1.temperature = nk, T
    h1.filling = h1.filling_nk = None
    hop0 = h1.get_dict()
    norb = h1.intra.shape[0]
    forb = np.array([[2*fi, 2*fi+1] for fi in fsites], dtype=int)
    bare_f_hopping(hop0, forb)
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
    X[~active] = 1.0 # no rotor, the bare hybridization
    X[active & ~bonded] = 0.0 # a rotor without bonds
    lam[~active] = 0.0
    ds = [(0, 0, 0)] + sorted({_minus(R) for R in Rb} - {(0, 0, 0)})

    def build(X, lam):
        """The spinon Hamiltonian at these fields, without mu"""
        out = {d: np.zeros((norb, norb), dtype=np.complex128)
                for d in set(ds) | set(Rb)}
        for m, fi in enumerate(fsites):
            for s in (0, 1):
                out[(0, 0, 0)][2*fi+s, 2*fi+s] += ef[m] + lam[m]
        # t conj(X) s^dag_{f,0} c_{c,R} is the element [f, c] of the
        # hopping of direction R, and its conjugate the element [c, f] of
        # direction -R, as for the Kondo bonds of scftk/kondolattice.py
        for b in range(len(bonds)):
            x = tb[b]*np.conjugate(X[mb[b]])
            for s in (0, 1):
                cc, ff = 2*cb[b] + s, 2*fb[b] + s
                out[Rb[b]][ff, cc] += x
                out[_minus(Rb[b])][cc, ff] += np.conjugate(x)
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
        # sum_s <c^dag_{c,R,s} s_{f,0,s}> is the element [c, f] of the
        # density matrix of direction -R (see scftk/kondolattice.py)
        A = np.zeros(nm, dtype=np.complex128)
        for b in range(len(bonds)):
            d = dms[_minus(Rb[b])]
            A[mb[b]] += np.conjugate(tb[b])*(d[2*cb[b], 2*fb[b]]
                    + d[2*cb[b]+1, 2*fb[b]+1])
        return h, A, ns, dm_charge(dms)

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
    A = evaluate(X, lam, mu)[1] # the first coupling of the rotors
    ite, miss = 0, 0.0
    while True:
        gen = build(X, np.zeros(nm)).get_hk_gen()
        lam, mu, miss = hold_constraint(gen, ks, forb, active, lam, mu, T,
                ntot, rotors_at(A), inner)
        h, An, ns, ntotal = evaluate(X, lam, mu)
        Xn, L = fields(An, lam)
        diff = max(field_residual(X[active & bonded],
                    Xn[active & bonded]),
                field_residual(A, An),
                np.max(np.abs((ns - 1.0 - L)[active]), initial=0.0))
        if ntot is not None: diff = max(diff, abs(ntotal - ntot))
        done = diff < tol
        stop = done or not miss < tol or \
                (maxiter is not None and ite >= maxiter)
        if stop:
            break
        X = np.where(active, (1 - mix)*X + mix*Xn, 1.0)
        X[active & ~bonded] = Xn[active & ~bonded] # 0, not a field
        A = (1 - mix)*A + mix*An
        ite += 1
    scf = AndersonLatticeSCF()
    scf.hamiltonian = h
    scf.converged = bool(done and miss < tol)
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
    if not miss < tol:
        scf.held_by = "multipliers"
        scf.multipliers_error = miss
        scf.held_message = ("The Newton search on them stops at its cap of "
                "%d steps (scftk.kondolattice.NEWTON_STEPS)" % NEWTON_STEPS)
    record_charge(scf, ntotal, ntot, T=T, nkpoints=len(ks), engine="exact")
    return check_charge(scf)
