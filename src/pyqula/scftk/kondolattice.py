"""SCF engine behind KondoLatticeHamiltonian (see ../kondolattice.py for the
public class and the full physics writeup). Implements the large-N
Abrikosov-pseudofermion / Read-Newns mean-field theory of the Kondo lattice,
following P. Coleman, "Heavy Fermions: electrons at the edge of magnetism",
arXiv:cond-mat/0612006, Sec. II.C.2 ("Mean field theory of the Kondo
lattice") verbatim -- Eq. 65-99 there.

The Coqblin-Schrieffer Kondo interaction at site j, Eq. 73,

    H_I(j) = (J/N) S_ab(j) c^dagger_jb c_ja,   S_ab(j) = f^dagger_ja f_jb - (n_f/N) delta_ab

is Hubbard-Stratonovich decoupled (Eq. 76-78) into a hybridization field
V_j = -(J/N) <c^dagger_ja f_ja> (summed over a, the N=2 spin components for
a spin-1/2 local moment; the stationary point in conj(V_j) of the mean-field
energy below, where V_j multiplies f^dagger_j c_j) coupling the localized
f-pseudofermion to the
conduction electron at the same site, plus a Lagrange multiplier lam_j
enforcing the local constraint <f^dagger_ja f_ja> = Q (=1 for N=2), giving
the mean-field Hamiltonian (Eq. 81/83)

    H_MFT = sum_k eps_k c^dagger_k c_k
          + sum_j [ V_j^* c^dagger_j f_j + V_j f^dagger_j c_j + lam_j f^dagger_j f_j ]
          + sum_j [ N|V_j|^2/J - lam_j Q ]

Both V_j and lam_j are kept per-site (arrays) rather than a single global
scalar, so a non-uniform (e.g. supercell) system self-consistently converges
to site-dependent values -- for a translationally invariant lattice they
converge to the same value on every site.

The coupling does not have to be onsite. A Kondo bond b = (c, f, R, J_b)
couples the spin of the conduction electron at site c of the cell R to the
moment f of the cell 0, with its own coupling J_b, so the interaction is
sum_b (J_b/N) S_ab(f) c^dagger_{c,R,b} c_{c,R,a} summed over the
translations of the lattice. Each bond is decoupled on its own, with its
own field

    V_b = -(J_b/N) sum_a <c^dagger_{c,R,a} f_{f,0,a}> ,

the term V_b f^dagger_{f,0} c_{c,R} + h.c. in the Hamiltonian (a hopping
of direction R from c to f, and its conjugate in direction -R) and the
constant N|V_b|^2/J_b, while lam_j stays one per moment. The onsite model
is the case of one bond per moment with c the site of the moment and
R = 0. A bond between different sites of the same cell has R = 0 too, and
a finite (0D) system has only those. This is the large-N decoupling of a
coupling J_ij s_i.S_j between every pair of sites, one channel per pair
(not the model with a hybridization form factor, in which one field per
moment multiplies a fixed pattern of neighbors).

That other model is the one with form_factor=. There the moment m is
coupled to one combination of conduction orbitals,

    psi_m = sum_b phi_b c_{c_b,R_b} ,

with the amplitudes phi_b of a form factor, and the interaction is
(J_m/N) S_ab(m) psi^dagger_{m,b} psi_{m,a}: the coupling between the pair of
conduction sites b and b' through the moment is J_m conj(phi_b) phi_b', the
cross terms included. This is what one localized orbital that hybridizes
with several conduction sites gives after the Schrieffer-Wolff step, with
phi_b proportional to its hybridization amplitudes, and with
psi_m = c_{m+1} - c_{m-1} it is the p-wave Kondo chain of Alexandrov and
Coleman, arXiv:1403.6819. It has one channel per moment, so one field per
moment,

    V_m = -(J_m/N) sum_a <psi^dagger_{m,a} f_{m,a}>
        = -(J_m/N) sum_b conj(phi_b) sum_a <c^dagger_{c_b,R_b,a} f_{m,a}> ,

the term V_m f^dagger_m psi_m + h.c. in the Hamiltonian, a hopping
V_m phi_b on every bond of the moment, and the constant N|V_m|^2/J_m (Eq.
mf_hamiltonian and Eq. self_cons of that paper, whose J_K is J_m/N here and
whose form factor is not normalized). The relative amplitudes of the bonds
of a moment are fixed by phi, and the loop finds one number per moment. The
independent bonds are the case of one bond per channel with phi_b = 1.

This is deliberately NOT routed through scftk.spinspin's
VJinteraction/_run_anisotropic_scf (the engine SpinonHamiltonian reuses for
the analogous Heisenberg-model RVB decoupling): that machinery's per-site
"array filling" branch enforces a local occupation constraint on EVERY site
in the Hamiltonian, with no path for a subset of sites (only the localized
f-sites here) to be constrained while the rest (the conduction sites) are
left at a free, globally-set filling -- see kondolattice.py's module
docstring for why a plain, fixed global chemical potential plus a per-
f-site Lagrange multiplier is both simpler and matches Coleman's own
construction (Eq. 83 is a grand-canonical Hamiltonian at fixed mu, with the
total electron density left to float -- and indeed expand, Eq. 91-92 -- as
hybridization turns on; lam_j alone enforces the local f-constraint)."""
import numpy as np
from .oldnames import mean_field_names, chemical_potential_names
from .convergence import record_charge, check_charge, dm_charge

from ..multihopping import MultiHopping
from .fieldacceleration import FieldAcceleration
from .superscf import loop_error
from ..multicell import energy_unit
from ..htk.eigenvectors import hk_matrix_batch, parallel_diagonalization, \
        bloch_chunks

N_SPIN = 2 # N in the large-N Coqblin-Schrieffer coupling J/N: the number of
           # spin components of a spin-1/2 (Q=1) local moment

FIELD_FLOOR = 0.1 # the smallest size a field is measured against, as a
           # fraction of the largest field: a field that vanishes by symmetry
           # counts as converged once it moves by less than maxerror/10 times
           # the largest field, the maintainer's choice of 15 November 2026


def field_residual(V, target):
    """Largest change of the fields V towards their targets, each one
    relative to its own size max(|V_b|, |target_b|), as the field of a
    single moment converges, so that a field converges to maxerror relative
    to itself and not to maxerror times the largest field.

    The size of a field is taken as at least FIELD_FLOOR times the largest
    field: a field that vanishes by symmetry (the first-neighbor bond of a
    particle-hole symmetric chain with an onsite V) sits at roundoff, where
    its relative change is of order one at every iteration, so it counts
    as converged once it moves by less than maxerror*FIELD_FLOOR times the
    largest field, and so does a field smaller than FIELD_FLOOR times the
    largest one. The floor follows the largest field, so a trajectory where
    every V decays together towards V=0 still has a constant residual and
    does not converge. With one field the floor is never reached and the
    residual is that of the field."""
    V = np.asarray(V)
    if len(V) == 0: return 0.0 # no bonds, nothing to converge
    size = np.maximum(np.abs(V), np.abs(target)) # of each field
    vmax = np.max(size)
    if vmax == 0.0: return 0.0 # all exactly zero
    floor = vmax*FIELD_FLOOR
    return np.max(np.abs(target - V)/np.maximum(size, floor))


def hs_constant(V, J):
    """Hubbard-Stratonovich constant of the Coqblin-Schrieffer decoupling.

    Decoupling -g X^dagger X (g = J/N, X = sum_a c^dagger_a f_a) as
    Vbar X + X^dagger V + |V|^2/g reproduces the interaction only with the
    constant |V|^2/g = N|V|^2/J -- the same g = J/N that the SCF update
    V <- -(J/N)<c^dagger f> below already uses, so the two have to carry
    the same N.

    V is one field per bond and J one coupling per bond, or one number for
    all of them. A bond with J=0 has no interaction and no constant."""
    V = np.atleast_1d(np.asarray(V))
    J = np.broadcast_to(np.asarray(J, dtype=np.float64), V.shape)
    keep = J != 0.0
    return N_SPIN*np.sum(np.abs(V[keep])**2/J[keep])


def band_grand_potential(es, T):
    """Grand potential of free fermions at the temperature T, with the
    energies es measured from the chemical potential,
    -T sum_n ln(1 + exp(-e_n/T)). Its derivative in an energy e_n is the
    Fermi-Dirac occupation of that level, and at T=0 it is the sum of
    the energies below zero, its limit."""
    es = np.asarray(es, dtype=np.float64)
    if T <= 0.0: return np.sum(np.minimum(es, 0.0))
    return -T*np.sum(np.logaddexp(0.0, -es/T))


DAMP_MIN = 1e-10 # smallest damping of the Newton step of hold_occupations,
           # in units of 1/T, the largest response of one level
NEWTON_STEPS = 1000 # most steps of hold_occupations for one set of fields
ACCELERATION_DEPTH = 5 # the past iterations of the Anderson acceleration of
           # the fields V and lam, 0 for plain linear mixing
HESSIAN_ELEMENTS = 2**22 # most entries <a|n_f,m|b> of one block of
           # constraint_hessian, 64 MB; it holds two blocks at once, the
           # block and its product with the f rows, which is not larger


def constraint_levels(f, ks, forb, lam):
    """The levels of H(V) + sum_m lam_m n_f,m at every k of ks, one piece
    of the k-mesh at a time (htk.eigenvectors.bloch_chunks), so that no
    more than one piece of the stack of Bloch matrices is held at once.
    The f rows of the eigenvectors are kept for the whole mesh, a fraction
    2 moments/n of that stack, since the Hessian is built from them.

    f: the Bloch generator of H(V), without lam and without mu.
    forb: the two spin orbitals of each moment, of shape (moments, 2).

    Returns a list with one (energies, f rows of the eigenvectors) per
    piece, of shapes (nk, n) and (nk, 2 moments, n): what the value, the
    gradient and the Hessian of constraint_function need. The chemical
    potential only shifts the energies, so they are the levels at every
    mu."""
    out = []
    for c in bloch_chunks(f, ks): # one piece of the k-mesh at a time
        hks = hk_matrix_batch(f, ks[c])
        hks[:, forb, forb] += np.asarray(lam)[:, None] # the moments
        es, ws = parallel_diagonalization(hks)
        del hks
        out.append((np.asarray(es), np.asarray(ws)[:, forb.ravel(), :]))
    return out


def _f_weight(wf):
    """<a|n_f,m|a> of every level a, of shape (nk, moments, n), from the f
    rows of the eigenvectors"""
    nk, n = wf.shape[0], wf.shape[2]
    return (np.abs(wf)**2).reshape(nk, wf.shape[1]//2, 2, n).sum(axis=2)


def constraint_function(levels, lam, mu, T, Q, ntot):
    """The function of the multipliers whose maximum holds the occupations,
    and its gradient.

    For fixed fields V the mean-field Hamiltonian is a free one, and the
    levels lam_m of the moments and the chemical potential mu enter it
    linearly, K = H(V) + sum_m lam_m n_f,m - mu N. The grand potential of
    its bands is then a concave function of (lam, mu), and so is

        G(lam, mu) = Omega_band(lam, mu) - Q sum_m lam_m + mu ntot ,

    whose derivatives are n_f,m - Q in lam_m and ntot - N in mu. Its
    maximum is the point where every moment holds Q fermions and the cell
    holds ntot fermions in total, and at T > 0 there is only one.

    levels: the levels of H(V) at these lam, from constraint_levels.

    Returns G per unit cell and its gradient (n_f,m - Q for every moment,
    then ntot - N). The Hessian is constraint_hessian, built apart since
    it costs many times the rest."""
    from scipy.special import expit
    nk = sum(len(es) for (es, wf) in levels)
    value, nf, n = 0.0, np.zeros(len(lam)), 0.0
    for (es, wf) in levels: # one piece of the k-mesh at a time
        es = es - mu # measured from the chemical potential
        occ = expit(-es/T) # Fermi-Dirac
        nf += np.einsum("kma,ka->m", _f_weight(wf), occ)
        n += np.sum(occ)
        value += band_grand_potential(es, T)
    grad = np.append(nf/nk - Q, ntot - n/nk)
    return value/nk - Q*np.sum(lam) + mu*ntot, grad


def constraint_hessian(levels, mu, T):
    """The Hessian of constraint_function in (lam, mu), at the levels of
    constraint_levels. It is the static response of the occupations of a
    free system, sum_ab L_ab <a|A|b><b|B|a> over the levels of each k, with
    L_ab = (f_a - f_b)/(e_a - e_b) and the derivative of the Fermi
    function for a = b and for levels degenerate on the scale of T. It is
    negative, and it is small in a direction in which the occupations do
    not move: the chemical potential inside a gap of a finite system at
    low T. The occupations of the levels below mu are written through
    their holes 1 - f, so that those tails are not lost to the rounding of
    f close to 1."""
    from scipy.special import expit
    nk = sum(len(es) for (es, wf) in levels)
    nm = levels[0][1].shape[1]//2
    hess = np.zeros((nm+1, nm+1))
    for (es, wf) in levels: # one piece of the k-mesh at a time
        x = (es - mu)/T
        occ, hole = expit(-x), expit(x) # f and 1 - f, each one accurate
        docc = -occ*hole/T # the derivative of f in the energy
        # f_a - f_b, through the holes when both levels are below mu
        L = occ[:, :, None] - occ[:, None, :]
        np.subtract(hole[:, None, :], hole[:, :, None], out=L,
                where=(x[:, :, None] + x[:, None, :]) < 0.0)
        de = es[:, :, None] - es[:, None, :]
        same = np.abs(de) < 1e-6*T # degenerate on the scale of T
        np.divide(L, de, out=L, where=~same)
        del de
        k, a, b = np.nonzero(same)
        L[k, a, b] = 0.5*(docc[k, a] + docc[k, b])
        # the response of the moment m' to the level of m,
        # sum_ab L_ab <a|n_f,m|b> <b|n_f,m'|a>. With W_m the two f rows of
        # the eigenvectors on the moment m, <a|n_f,m|b> = (W_m^dag W_m)_ab,
        # so the sum is the trace of W_m' (L o <n_f,m>) W_m'^dag. The
        # matrix L o <a|n_f,m|b> of a block of moments and k-points, at
        # most HESSIAN_ELEMENTS entries, is built once, multiplied by the f
        # rows of every moment m' from the block on (the Hessian is
        # symmetric) and contracted row by row with them
        n = wf.shape[2]
        mb = max(1, min(nm, HESSIAN_ELEMENTS//(n*n))) # moments per block
        kb = max(1, HESSIAN_ELEMENTS//(mb*n*n)) # k-points per block
        for k0 in range(0, len(es), kb):
            R = wf[k0:k0+kb] # the f rows, (k, 2 moments, n)
            Rc = R.conj()
            Lk = L[k0:k0+kb]
            for m0 in range(0, nm, mb):
                W = R[:, 2*m0:2*(m0+mb)] # this block, (moment, k, 2, n)
                W = np.swapaxes(W.reshape(len(R), -1, 2, n), 0, 1)
                Q = np.swapaxes(W.conj(), 2, 3)@W # <a|n_f,m|b>
                Q *= Lk
                G = R[:, 2*m0:]@Q # (moment, k, f rows from m0, n)
                g = np.einsum("mkrb,krb->mr", G, Rc[:, 2*m0:])
                del G, Q
                g = g.real.reshape(len(W), nm - m0, 2).sum(axis=2)
                hess[m0:nm, m0:m0+len(W)] += g.T
        hess[:nm, nm] -= np.einsum("kma,ka->m", _f_weight(wf), docc)
        hess[nm, nm] += np.sum(docc)
    hess /= nk
    # the moments below the diagonal were built, the ones above it mirror them
    hess[:nm, :nm] = np.tril(hess[:nm, :nm]) + np.tril(hess[:nm, :nm], -1).T
    hess[nm, :nm] = hess[:nm, nm]
    return hess


def count_balance(es, mu, T, nfill):
    """A function of the chemical potential mu with the sign of
    N(mu) - nfill, the number of fermions in the levels es (all the
    k-points together) at the temperature T minus the one asked for, and
    its derivative in mu, written without cancellation.

    N(mu) - nfill = (n_below - nfill) + P - H, with n_below the number of
    levels below mu, P = sum_{e >= mu} f(e) the tail of the particles
    above mu and H = sum_{e < mu} (1 - f(e)) the tail of the holes below
    it, each one a sum of small positive numbers. When n_below is the
    number asked for, a whole number with mu inside a gap, the function is
    ln P - ln H, from the logarithms of the tails, which keeps its sign
    when the tails are below the smallest number of the floating point
    (at T=2e-4 and a gap of 1 they are of order exp(-2500)). Otherwise it
    is N(mu) - nfill itself.

    A number of fermions that is whole to 1e-12 is taken as whole, and
    its root is the balance of the tails, close to the middle of the gap.
    A number off a whole one by delta has its root where the tail of the
    nearest edge, of degeneracy g, is delta, about T ln(g/delta) from
    that edge. So at low T the chemical potential as a function of the
    number is a step at every whole number that fills a gap."""
    from scipy.special import expit, logsumexp
    x = (es - mu)/T
    below = x < 0.0
    xp, xh = x[~below], x[below]
    c = np.count_nonzero(below) - nfill
    if abs(c) <= 1e-12*max(1.0, abs(nfill)): # a whole number in a gap
        if len(xp) == 0: return -1.0, 0.0 # only holes, N - nfill = -H
        if len(xh) == 0: return 1.0, 0.0 # only particles, N - nfill = P
        lp = -np.logaddexp(0.0, xp) # ln f of the particles
        lh = -np.logaddexp(0.0, -xh) # ln (1 - f) of the holes
        LP, LH = logsumexp(lp), logsumexp(lh)
        dLP = np.sum(np.exp(lp - LP)*expit(xp))/T # d ln P/dmu
        dLH = -np.sum(np.exp(lh - LH)*expit(-xh))/T # d ln H/dmu
        return LP - LH, dLP - dLH
    p, h = expit(-xp), expit(xh)
    return c + np.sum(p) - np.sum(h), \
            (np.sum(p*expit(xp)) + np.sum(h*expit(-xh)))/T


def level_scale(levels):
    """The size of the energies of the levels, a list of (es, wf), by which
    the rounding of a chemical potential or of a grand potential is
    measured"""
    return max([float(np.max(np.abs(es))) for (es, wf) in levels
            if np.size(es) > 0], default=0.)


def exact_chemical_potential(es, mu, T, nfill):
    """The chemical potential at which the levels es (all the k-points
    together) hold nfill fermions at the temperature T > 0. N(mu) grows
    strictly with mu, so there is one, and it is found from the start mu
    by Newton steps on count_balance kept inside a bracket of the root,
    bisected when a step leaves it. Inside a gap with a whole number of
    fermions it is the point at which the tails of the particles above
    and of the holes below balance, which a count to a tolerance does not
    resolve (the count changes by exp(-gap/T) across the gap), so the same
    levels give the same mu whatever the start and the tolerance."""
    es = np.concatenate([np.ravel(e) for e in es])
    lo, hi = np.min(es) - 50.*T, np.max(es) + 50.*T # N < nfill, N > nfill
    rounding = 1e-14*max(T, abs(lo), abs(hi)) # of the levels
    mu = min(max(float(mu), lo), hi)
    for i in range(200):
        g, dg = count_balance(es, mu, T, nfill)
        if g == 0.0: return mu
        if g < 0.0: lo = mu
        else: hi = mu
        new = mu - g/dg if dg > 0.0 and np.isfinite(g) else np.nan
        if not lo < new < hi: new = 0.5*(lo + hi) # bisect
        if abs(new - mu) <= rounding: return new
        mu = new
    return mu


def free_moments(hop, tol):
    """The moments that the placement of the chemical potential first
    takes as free, from the largest hopping hop of every moment (the
    largest |V_b phi_b| of its bonds): those with hop = 0, and those with
    hop below sqrt(tol) times the largest hop of all the moments.

    A hopping V between the f level and a level at a distance d moves a
    weight (V/d)**2 in and out of the moment, so a hopping below
    sqrt(tol) times the scale of the others moves less than tol, the
    tolerance to which the occupations are held. The rule only says
    which moments are tried: free_placement is kept when the occupations
    are held to tol with the real fields, and dropped otherwise."""
    hop = np.asarray(hop, dtype=np.float64)
    return hop <= np.sqrt(tol)*np.max(hop)


def free_placement(f, ks, forb, levels, free, lam, mu, T, Q, ntot):
    """The chemical potential and the levels lam with the moments free
    taken as decoupled, from a point (lam, mu) that holds the occupations
    and its levels.

    The two f levels of a decoupled moment hold Q fermions at a fixed
    lam_m - mu, whatever mu is, so they say nothing about mu, which the
    other levels fix: they hold the number of the mesh minus Q per free
    moment and k-point. The levels of the free moments (those with more
    than half of their weight on the f orbitals of the free moments, two
    per free moment at every k) are taken out of the count, and mu is
    the exact solution of the count of the others
    (exact_chemical_potential). The lam of the free moments then move
    together, to where their own levels hold Q fermions per moment at
    that mu, which is the exact solution of their count: lam = mu for a
    level that is not split, and the point at which the two tails
    balance for one split by a Zeeman field. They move by one common
    shift, which fixes the sum of their occupations and leaves the lam
    of one against another as the search found them. For levels that
    are not split that is the solution. For levels split by a field far
    above T every lam is fixed only inside the window of the splitting,
    as mu is inside a gap, so there mu is the same from every seed and
    each lam follows its seed (measured on the open chain of 6 with
    every field zero and a Zeeman field of 0.2 at T=2e-4 and 5e-3:
    mu = 0 to 1e-16, and lam - mu up to 0.17 from a seed of lam that is
    not uniform, 0 from a uniform one).

    Returns lam, mu, the levels, the value and the gradient of
    constraint_function at the new point, computed with the fields as
    they are, for the caller to accept or not. Returns None when the
    levels of the free moments cannot be told apart (one of them is
    degenerate with a level of the rest, which then fixes mu itself)."""
    nfree = np.count_nonzero(free)
    rest, own = [], []
    for (es, wf) in levels: # one piece of the k-mesh at a time
        mine = _f_weight(wf)[:, free, :].sum(axis=1) > 0.5
        if np.any(np.count_nonzero(mine, axis=1) != 2*nfree): return None
        rest.append(es[~mine])
        own.append(es[mine])
    new = exact_chemical_potential(rest, mu, T, (ntot - Q*nfree)*len(ks))
    # the chemical potential at which the free moments hold their number
    # with the lam they have: they are moved by the difference
    mine = exact_chemical_potential(own, mu, T, Q*nfree*len(ks))
    lam = lam.copy()
    lam[free] += new - mine
    levels = constraint_levels(f, ks, forb, lam)
    value, grad = constraint_function(levels, lam, new, T, Q, ntot)
    return lam, new, levels, value, grad


def hold_occupations(f, ks, forb, lam, mu, T, Q, ntot, tol, free=None):
    """The levels lam of the moments and the chemical potential mu at
    which every moment holds Q fermions and the unit cell holds ntot
    fermions in total, for fixed fields: the maximum of the concave
    function of constraint_function, by a damped Newton iteration that
    starts from (lam, mu). f is the Bloch generator of H(V), without lam
    and without mu, and ks the k-points.

    A step solves (damping/T - Hessian) dx = gradient and is taken when
    the function does not decrease; if it does, the damping grows by ten,
    and after a step that is taken it goes down by three. The Hessian is
    built only at a point that is taken and not yet converged. Without
    damping this is the Newton step, which converges in one or two steps
    from a nearby point, the case of the iterations of the loop once the
    fields move little. The damping is what moves the chemical potential
    across a gap of a finite system, where the Hessian is exponentially
    small and the Newton step has no meaning, and the function, which is
    linear in mu there, says how far to go.

    Once every occupation is held to tol, mu is placed at the exact
    solution of the count for these levels (exact_chemical_potential),
    which moves it by less than tol over the response in mu, except
    inside a gap, where the count is held to tol in a whole window of mu
    and the exact solution is the point at which the tails of the Fermi
    function balance. So the same state gives the same mu, whatever the
    seed and the tol, up to what the error of the occupations, below
    1e-2 tol, moves the levels: on an open chain of 6 moments at 6
    electrons, three seeds of lam gave the same mu to 2e-9 at tol=1e-6
    and to 4e-11 at tol=1e-8, where they gave mu = 0 and +-0.35 before.

    A free moment, one whose fields vanish, needs more than this. Its
    level is pinned at mu, the two move together, and inside a gap of
    the other levels the function changes along that direction only by
    the tails exp(-gap/T) of those levels, below what the search
    resolves, so the search stops at a point of the gap that depends on
    its path (mu = +-0.330 from the seeds lam = +-1 on the open chain of
    6 with every field zero at T=5e-3, where the solution is mu = 0).
    The exact solution at fixed lam does not move it, since the level of
    the free moment is in that count. So the moments of the mask free
    (the candidates of free_moments) are placed by free_placement: their
    levels are taken out of the count, mu is the exact solution of the
    count of the other levels, and their lam go to the exact solution of
    their own count at that mu. This is kept when the occupations are
    held to tol at the new point, with the fields as they are, and
    otherwise the placement is the one at fixed lam, as without free
    moments. For fields that are exactly zero it is the solution. For
    fields that are small and not zero it is the convention among the
    points that hold the occupations: the solution of the state without
    those fields, which is the state that a decaying field goes to. The
    exact solution with a small field V is another point, the one at
    which the weights (V/d)**2 that the field moves in and out of the
    moment balance, but it is fixed by terms of order V**2, which the
    search resolves only when they are far above tol. In between mu
    depends on the seed, as it did before for every free moment.
    Measured on the open p-wave chain of 10 moments at 8
    electrons and T=2e-4 (a gap of 0.14 of the other levels), with the
    field of the two end moments set by hand and tol=1e-10: a field of
    1e-7 or less is placed as free and three seeds give the same mu to
    1e-15, and fields of 1e-6, 1e-5, 1e-4, 1e-3 and 1e-2 (weights of
    1e-10 to 1e-2) give a mu that depends on the seed by 0.1, 0.08,
    9e-4, 2e-6 and 2e-9. A field that decays in the loop stops at about
    0.4 times the tol of the loop (4e-9 on those end moments at
    tol=1e-8, which is this tol=1e-10, to 4e-5 at tol=1e-4), and the
    weight that it moves grows as that tol squared, while the tol of the
    search grows as it. So the room shrinks for a loose tol: the
    placement is kept at the last search for a tol of the loop from 1e-8
    to 1e-4, and at 1e-3 the field left, 4e-4, leaves an error of the
    occupations of 1.2e-5 at the placed point, above this tol=1e-5, so
    the placement is dropped and mu is the point at which the search
    stops.

    Measured on an open chain of 10 moments from a seed far from the
    solution: 4 to 40 steps at T=0.02, and up to 260 at T=2e-4, far
    below the level spacing of 0.5, where the function is close to
    piecewise linear (by ten in both directions it took up to 1100).

    free: which moments are tried as free (a mask, see free_moments), or
        None for no one.

    Returns lam, mu and the largest error of the occupations, which is
    below tol when the search held them. When it runs out of
    NEWTON_STEPS steps mu is still placed at the exact solution of the
    count for the last lam, and the error is the one at that point."""
    lam, mu = np.array(lam, dtype=np.float64), float(mu)
    nfill = ntot*len(ks) # the fermions of the whole k-mesh
    levels = constraint_levels(f, ks, forb, lam)
    value, grad = constraint_function(levels, lam, mu, T, Q, ntot)
    hess, damp = None, DAMP_MIN
    for step in range(NEWTON_STEPS + 1):
        held = np.max(np.abs(grad)) < tol
        if held or step == NEWTON_STEPS: # held, or out of steps: place mu
            if held and free is not None and np.any(free):
                trial = free_placement(f, ks, forb, levels, free, lam, mu,
                        T, Q, ntot)
                if trial is not None and np.max(np.abs(trial[4])) < tol:
                    lam, mu, levels, value, grad = trial
                    break
            mu = exact_chemical_potential([e for (e, w) in levels], mu, T,
                    nfill)
            value, grad = constraint_function(levels, lam, mu, T, Q, ntot)
            if np.max(np.abs(grad)) < tol or step == NEWTON_STEPS: break
            hess = None # the new mu moved an occupation, go on
        if hess is None: hess = constraint_hessian(levels, mu, T)
        dx = np.linalg.solve(damp/T*np.identity(len(grad)) - hess, grad)
        new = (lam + dx[:-1], mu + dx[-1])
        new_levels = constraint_levels(f, ks, forb, new[0])
        new_value, new_grad = constraint_function(new_levels, new[0], new[1],
                T, Q, ntot)
        rounding = 1e-12*(T + level_scale(levels) + abs(value))
        if new_value >= value - rounding: # not a decrease
            (lam, mu), levels = new, new_levels
            value, grad, hess = new_value, new_grad, None
            damp = max(damp/3., DAMP_MIN)
        else: damp = damp*10.
    return lam, mu, float(np.max(np.abs(grad)))


def onsite_bonds(pairs, J):
    """The bonds (c, m, R, J_b) of the onsite model: the moment m of every
    Kondo pair coupled with J to the conduction electron of its own site"""
    return [(ci, m, (0, 0, 0), float(J)) for m, (ci, fi) in enumerate(pairs)]


def function_bonds(pairs, r, cells, J, rcut=None, amplitude=False):
    """The bonds (c, m, R, J_b) of a coupling J(rc, rm) that depends on the
    position rc of the conduction site, in the cell R, and on the position
    rm of the site that holds the moment m, in the cell 0.

    pairs: the Kondo pairs (c_m, f_m), usually one per moment; m is the
        index of the pair, and rm the position of its conduction site.
    r: positions of the conduction sites (the geometry of the conduction
        electrons, where the moment m sits on the site c_m).
    cells: the lattice vectors of the periodic directions (an empty list
        for a finite system).
    rcut: largest distance |rc - rm| of a bond (a bond at exactly rcut is
        kept). None keeps every pair of a finite system and means 5.0 for
        a periodic one, as for the pair interaction Vr of the electronic
        mean field.

    The two ends of a bond are different particles, so J(rc, rm) does not
    have to be the same as J(rm, rc). A bond with J_b=0 is dropped. They
    are sorted by moment, then by distance, so the onsite bond of a moment
    comes first.

    With amplitude=True the function is a form factor phi(rc, rm), the
    amplitude of the conduction site in the channel of the moment, which
    can be complex, and the bonds are (c, m, R, phi_b)."""
    name = "the form factor phi(rc, rm)" if amplitude else \
            "the Kondo coupling J(rc, rm)"
    if not callable(J):
        if amplitude:
            raise TypeError("form_factor must be a function phi(rc, rm) of "
                    "two positions; got "+type(J).__name__)
        raise TypeError("J must be a number or a function J(rc, rm) of two "
                "positions; got "+type(J).__name__)
    r = np.array(r, dtype=np.float64)
    nd = len(cells)
    tol = 1e-6 # a shell sitting exactly at rcut is kept whole
    if rcut is None and nd > 0: rcut = 5.0
    if rcut is not None:
        rcut = float(rcut)
        if not rcut > 0.0:
            raise ValueError("rcut, the range of the Kondo coupling J, must "
                    "be positive; got "+str(rcut))
    if nd > 0: # every cell that can hold a bond within rcut
        A = np.array(cells, dtype=np.float64)
        B = np.linalg.pinv(A) # cell index of a vector R is R@B
        span = np.max(np.linalg.norm(r[:, None, :]-r[None, :, :], axis=2))
        ncells = int(np.ceil((rcut+span)*np.max(np.linalg.norm(B, axis=0))))+1
        grid = np.meshgrid(*[np.arange(-ncells, ncells+1)]*nd, indexing="ij")
        ns = np.array([g.ravel() for g in grid]).T
    else: ns = np.zeros((1, 0), dtype=int)
    rm = r[[cm for (cm, fm) in pairs]] # where the moments sit
    out = []
    for n in ns:
        R = tuple(int(x) for x in n) + (0,)*(3-nd)
        shift = np.zeros(3) if nd == 0 else n@np.array(cells, dtype=float)
        rc = r + shift
        dist = np.linalg.norm(rc[:, None, :] - rm[None, :, :], axis=2)
        keep = np.ones(dist.shape, dtype=bool) if rcut is None else \
                dist <= rcut + tol
        for c, m in zip(*np.nonzero(keep)): # J only where a bond can be
            Jb = J(rc[c], rm[m])
            if not np.isfinite(Jb) or not (amplitude or np.imag(Jb) == 0.0):
                raise ValueError(name+" must be a "
                        +("" if amplitude else "real and ")+"finite number; "
                        "got %s for rc=%s, rm=%s" % (Jb, rc[c], rm[m]))
            Jb = complex(Jb) if amplitude else float(np.real(Jb))
            if Jb != 0.0: out.append((dist[c, m], int(m), int(c), R, Jb))
    out.sort(key=lambda b: (b[1], round(b[0], 8), b[2], b[3]))
    return [(c, m, R, Jb) for (dist, m, c, R, Jb) in out]


def _minus(R): return tuple(-int(x) for x in R)


def _held_number(conduction_electrons, fermi, T, norb):
    """The number of conduction electrons per unit cell that the loop
    holds, as a float, once it is one that the loop can hold: norb is the
    number of conduction spin orbitals of the cell"""
    n = conduction_electrons
    if fermi is not None:
        raise ValueError("conduction_electrons holds the number of "
                "conduction electrons and finds the chemical potential, "
                "and fermi holds the chemical potential, so only one of "
                "the two can be given; got conduction_electrons=%r and "
                "fermi=%r" % (n, fermi))
    if np.ndim(n) != 0 or not np.isfinite(n) or np.imag(n) != 0.0 \
            or not 0.0 < np.real(n) < norb:
        raise ValueError("conduction_electrons, the number of conduction "
                "electrons per unit cell held in the loop, must be a number "
                "between 0 and the %d conduction spin orbitals of the cell, "
                "both excluded; got %r" % (norb, n))
    if not T > 0.0:
        raise ValueError("holding conduction_electrons requires a "
                "temperature T > 0, at which the occupations are smooth "
                "functions of the chemical potential; got T=%r" % (T,))
    return float(np.real(n))


def _seed(mf, nb, nmoments, per_moment=False):
    """The starting V (one per bond, or one per moment with a form factor)
    and lam (one per moment). A number is the same value on every bond or
    every moment."""
    if mf is None:
        return np.zeros(nb, dtype=np.complex128), np.zeros(nmoments)
    V, lam = mf
    out = []
    owner = "moment (the model with a form factor)" if per_moment else "bond"
    for (x, n, name, what, dtype) in ((V, nb, "V", owner, np.complex128),
            (lam, nmoments, "lam", "moment", np.float64)):
        x = np.asarray(x, dtype=dtype)
        if x.ndim == 0: x = np.full(n, x, dtype=dtype)
        if x.shape != (n,):
            raise ValueError("the seed mf=(V, lam) needs one %s per %s, %d "
                    "of them here, or a number for all; got %s of shape %s"
                    % (name, what, n, name, x.shape))
        out.append(x.copy())
    return tuple(out)


def kondo_bonds(h0, pairs, J, rcut=None, amplitude=False):
    """The Kondo bonds (c, m, R, J_b) of a coupling J: a number is the
    onsite coupling of every moment (onsite_bonds), and a function J(rc, rm)
    of the position of the conduction site and of the site that holds the
    moment gives every bond up to rcut (function_bonds). c is a conduction
    site of h0, m the index of a Kondo pair, R the cell of c. With
    amplitude=True, J is a form factor phi(rc, rm) and the bonds are
    (c, m, R, phi_b)."""
    if not callable(J) and not amplitude:
        if rcut is not None:
            raise ValueError("rcut is the range of a Kondo coupling given as "
                    "a function J(rc, rm); with a number J the coupling is "
                    "onsite and has no range, so leave rcut out; got "
                    "rcut="+str(rcut))
        return onsite_bonds(pairs, J)
    g = h0.geometry
    fs = {fi for (ci, fi) in pairs}
    cs = [i for i in range(len(g.r)) if i not in fs] # the conduction sites
    where = {c: i for i, c in enumerate(cs)}
    local = [(where[ci], fi) for (ci, fi) in pairs]
    cells = [g.a1, g.a2, g.a3][:g.dimensionality]
    bonds = function_bonds(local, np.array(g.r)[cs], cells, J, rcut=rcut,
            amplitude=amplitude)
    return [(cs[c], m, R, Jb) for (c, m, R, Jb) in bonds]


def channel_couplings(h0, pairs, J):
    """The coupling J_m of the channel of every moment, for the model with
    a form factor: a number for all of them, or the function J(rc, rm) read
    at the site of the moment, rc = rm."""
    if not callable(J):
        if not np.isfinite(J) or np.imag(J) != 0.0:
            raise ValueError("the Kondo coupling J must be a real and "
                    "finite number; got "+str(J))
        return np.full(len(pairs), float(np.real(J)))
    r = np.array(h0.geometry.r)
    out = []
    for m, (ci, fi) in enumerate(pairs):
        Jm = J(r[ci], r[ci])
        if not np.isfinite(Jm) or np.imag(Jm) != 0.0:
            raise ValueError("the Kondo coupling J(rc, rm) must be a real "
                    "and finite number; got %s at the moment %d" % (Jm, m))
        out.append(float(np.real(Jm)))
    return np.array(out)


class KondoLatticeSCF():
    """Result of kondo_lattice_mean_field: .hamiltonian, .converged,
    .total_energy (the grand potential per unit cell at the fixed mu and
    at the smearing T, see _pack, or the free energy Omega + mu N with a
    held number of electrons), .hybridization (V_b, one per bond of
    .kondo_bonds, or V_m, one per moment, with a form factor),
    .kondo_bonds (the bonds (c, m, R, J_b)), .form_factor (the amplitude
    phi_b of each bond, or None without a form factor), .local_occupation
    (<n_f,j>, one per f-site), .conduction_occupation (<n_c,j>, one per
    Kondo pair), .conduction_electrons (the number of conduction electrons
    per unit cell, on every site that is not an f-site),
    .constraint_lambda (lam_j, one per f-site). The chemical potential of
    the loop is .hamiltonian.fermi. The charge of the convergence contract
    (.charge, .charge0, see convergence.record_charge) is the number of
    conduction electrons per cell, without the f fermions."""
    pass


@mean_field_names
@chemical_potential_names
def kondo_lattice_mean_field(h0, pairs, J=1.0, rcut=None, form_factor=None,
        filling=0.5, fermi=None, conduction_electrons=None, mf=None, nk=8,
        mix=0.3, tol=1e-5, maxiter=2000, T=None):
    """Self-consistently solve the mean-field Hamiltonian above.

    h0: bare Hamiltonian (conduction dispersion + zero-hopping f-sites,
        has_spin=True, dense).
    pairs: list of (c_index, f_index) geometry-site pairs (0-indexed, not
        spin-orbital indices), usually one per moment: the f site and the
        conduction site it sits on. An f site can appear in several pairs,
        (c1, f) and (c2, f), when a coupling J(rc, rm) is easier to write
        from more than one conduction site: every pair gives its own bonds,
        with the position of its conduction site as rm, and every bond its
        own field, while the moment is still one. The constraint, lam and
        the occupation of the f fermions are then one per distinct f site,
        in the order in which the f sites first appear in pairs. With a
        form factor every pair is the one channel of its moment, so an f
        site can appear only once.
    J: Coqblin-Schrieffer coupling (Eq. 73's J, entering as J/N with N=2,
        which for N=2 is the J of J S_j.s_j, see kondolattice.py's module
        docstring). A number
        is the onsite coupling of every moment. A function J(rc, rm) of the
        position rc of a conduction site and the position rm of the site
        that holds a moment is the coupling of that bond, for every bond
        up to the distance rcut, in this cell or in any other (see
        kondo_bonds and the module docstring).
    rcut: range of a J given as a function, or of the form factor; None
        keeps every pair of a finite system and means 5.0 for a periodic
        one.
    form_factor: None, and every bond of J is a channel of its own with its
        own field. Or a function phi(rc, rm) of the position rc of a
        conduction site and the position rm of the site that holds a
        moment, the amplitude (it can be complex) of that conduction
        orbital in the one combination psi_m = sum phi c that the moment
        is coupled to, for every site up to rcut (see the module
        docstring). J is then the coupling of that channel: a number, or a
        function read at the site of the moment, J(rm, rm). There is one
        field V_m per moment, the hopping of a bond is V_m phi_b, and the
        coupling between two conduction sites through the moment is
        J conj(phi_b) phi_b', so the scale of phi counts: an onsite
        phi = 1 is the onsite model with J.
    fermi: chemical potential, in the energies of h0, held fixed in the
        loop instead of the one that filling gives from the bare bands.
        The level of the f fermions follows it through lam, so it is the
        chemical potential of the conduction electrons, and it is the way
        to dope a finite system, where the one of filling stays pinned at
        the flat f level. The number of conduction electrons that comes
        out is conduction_electrons of the result, and
        conduction_occupation on the site of each moment.
    conduction_electrons: number of conduction electrons per unit cell
        (of the whole system, for a finite one) that the loop holds, in
        place of a chemical potential: the way to dope by a number of
        electrons. It does not have to be a whole number. The f fermions
        are not counted, since the constraint already holds one on every
        moment, so the total number of fermions of the cell is this
        number plus the number of moments, and conduction_electrons=n on
        n conduction sites is half filling.

        The chemical potential is then a multiplier like lam, and it is
        not relaxed with the fields. For the fields V of each iteration
        the mean-field Hamiltonian is a free one, and the loop finds the
        lam of every moment and the mu at which every moment holds one
        fermion and the cell holds the number (hold_occupations, a
        Newton iteration on a concave function, with one solution), and
        V alone is iterated. So every iterate holds the number, the
        result holds it to tol, and filling and the seed of lam are not
        used: the state follows from the seed of V alone. This replaces
        a search of mu at every iteration with lam relaxing behind it,
        in which mu and lam move the level of the f fermions together
        (see filling for the oscillation recorded when the loop was
        built; emulated on open chains of 6 and 10 moments it converged
        in 1600 to 2800 iterations, or not in 4000, where this loop
        took 200 to 500 with linear mixing of V, and takes 9 to 140 with
        the acceleration of the fields).

        The mu found is the fermi of the returned Hamiltonian, and
        conduction_electrons of the result is the number. The state is
        a solution of the mean-field equations at that mu, and where
        the loop with fermi= at that mu converges it gives the same
        state. That loop does not always converge to it, even where mu
        grows with the number: on the periodic chain with an onsite J=3
        (T=0.02, nk=40) and 0.7 electrons, the loop at fermi= leaves the
        held state, which is a fixed point of it, and cycles for 10000
        iterations, driven by the relaxation of lam. Where mu goes down
        with the number, the loop at fermi= at that mu gives another
        state with a lower grand potential: the open p-wave chain of 6
        moments (J=3, T=0.02) holds 4 electrons at mu=-1.4100 with a
        field of 0.17 on the end moments, while fermi=-1.4100 gives 4.07
        electrons with no field there, and mu goes down from -1.385 at
        3.9 electrons to -1.428 at 4.02. In a periodic cell this is
        phase separation, and the held state is the solution
        constrained to the cell, not the state of a system in contact
        with a reservoir at that mu.

        In a finite system at low T a whole number of electrons can put
        mu inside a gap of the levels, where the count changes only by
        the tails exp(-gap/T) of the Fermi function, so it is held to
        tol in a whole window of mu. The mu returned is the exact
        solution at T, the point at which the tails of the particles
        above it and of the holes below it balance
        (exact_chemical_potential), close to the middle of the gap, so
        the same state gives the same mu whatever the seed, up to what
        the error of the occupations moves the levels (2e-9 at tol=1e-6
        on an open chain of 6 moments, see hold_occupations). A number
        that is whole to 1e-12 is taken as whole. A number off a whole
        one by delta has mu about T ln(g/delta) from the edge of the gap
        (g is the degeneracy of the edge), so at low T mu as a function
        of the number is a step there.

        A free moment, whose fields are zero, has its level at mu, and
        its two spin states hold one fermion at any mu, so it says
        nothing about mu. The other levels fix it: mu is the exact
        solution of their count, with one fermion per free moment taken
        out of the number, and the lam of the free moment follows it. A
        moment whose fields have decayed to below sqrt(1e-2 tol) times
        the largest one is placed the same way when this holds the
        occupations with the fields as they are (free_moments and
        free_placement), so a state with free moments has the same mu
        from every seed: 0 to 1e-15 on the open chain of 6 with every
        field zero, where the search alone gave +-0.330 at T=5e-3, and
        the same 13 digits from three seeds on the open p-wave chain of
        10 at 8 electrons and T=2e-4, whose end fields decay, for a tol
        from 1e-8 to 1e-4. A decaying field stops at about 0.4 tol, and
        at tol=1e-3 it is too large to be placed as free on that chain,
        so a state with decaying fields wants tol=1e-4 or below. What
        is left is a field that is small, not decaying, and moves a
        weight above the tolerance of the search: at low T inside a gap
        its mu is fixed by terms of the order of that weight, and it
        depends on the seed, up to the width of the gap when the weight
        is at that tolerance, 1e-2 tol (the numbers are in
        hold_occupations).

        As at a fixed mu, fields that all decay to zero
        (free moments at this T and number) do not converge, and the
        unseeded loop gives that state with its number held. The total
        energy is the free energy Omega + mu N, with N the total number
        of fermions, which is stationary in the fields and in the
        multipliers, so two states with the same number compare by it
        and its derivative in the number is mu. It requires T > 0, and
        it cannot be given together with fermi. The search holds the
        occupations to 1e-2 tol. When it runs out of NEWTON_STEPS steps
        with an error of the occupations still below tol, the loop goes
        on with those multipliers; with an error of tol or more the loop
        stops, is not converged, and says so with held_by="multipliers"
        and the error in multipliers_error.
    mf: seed (V, lam), with one V per bond (in the order of kondo_bonds),
        or one V per moment with a form factor, and one lam per moment, or
        a number for all of them.
    filling: filling of the BARE (V=0, lam=0) conduction+f system
        (Hamiltonian.get_fermi4filling's convention: fraction of all
        spin-orbitals occupied), used ONCE to fix a lattice-wide chemical
        potential mu before the SCF loop starts. mu is then held fixed for
        every iteration -- NOT re-solved for the target filling at each
        step -- matching Coleman's own construction (Eq. 83 is a fixed-mu,
        grand-canonical Hamiltonian with no filling constraint at all; Eq.
        91-92 explicitly notes the Fermi *volume* expands to Q+n_c once
        hybridization turns on, i.e. the electron count is meant to float
        as V,lam converge, not be re-pinned to its bare-band value every
        iteration -- re-solving mu each step fights this expansion and
        produces a marginally-stable, weakly-damped oscillation in the
        coupled (V, lam, mu) system instead of converging). The converged
        electron count is generally not exactly `filling` any more, and
        the total energy is the grand potential at this mu and at the
        smearing T (see _pack), so two solutions at the same mu, for
        instance V=0 and a hybridized one, compare by it directly.

        Note that the bare (V=0) f-sector is a perfectly flat,
        macroscopically degenerate band at energy lam -- a filling target
        that lands mu inside that degenerate block (rather than in the
        dispersing conduction continuum) gives an ill-defined "which
        conduction states are filled" starting point; pick filling well
        away from the conduction band's own filling fraction if that
        happens (get_fermi4filling(0.0) vs get_fermi4filling(1.0) bracket
        the degenerate block, which is typically a wide plateau in filling
        space -- e.g. filling=0.5 is the flat block's midpoint for a single
        conduction orbital per f-site, and mu pins to lam=0 for any filling
        in between).

    T: Fermi-Dirac smearing, None for 2e-2 of the largest hopping of h0 (of
        the largest J without any hopping), for the density matrix AND for
        the lam (Lagrange multiplier) proportional update below -- deliberately
        NOT the tiny (~1e-7) smearing used elsewhere in this codebase's SCF
        loops. lam's local susceptibility d<n_f>/dlam scales like 1/(4T)
        for a resonance broadened only by T (V itself can be arbitrarily
        small deep in the weak-coupling Kondo regime this class exists to
        explore, so it cannot be relied on to provide that broadening); a
        naive lam += mix*(n_f-Q) step (as scftk.spinspin's
        per-site filling branch uses for the Heisenberg/RVB case, where the
        RVB bond order chi always provides an O(J) broadening) is then a
        proportional controller with gain mix/(4T), unstable for any
        mix>~8T -- observed directly as n_f oscillating between 0 and 2
        every iteration, never approaching 1, when T=1e-7 was tried here.
        Scaling the step by T below keeps the effective gain ~mix
        regardless of T, restoring the stability the plain update has in
        the RVB case. The step is then accelerated with the fields
        (scftk/fieldacceleration.py), with lam kept within T of its
        linear step. The converged Hamiltonian keeps T and nk, as
        h.temperature and h.nk like the other mean-field loops, so its
        density matrix and its filling are read at the T of the loop
        (densitymatrix.default_smearing) and n_f read from it is the
        constrained one.
    """
    maxerror = tol # the convergence threshold of the loop
    Q = 1.0 # target f-occupancy for a spin-1/2 (N=2) local moment
    # the moments: the distinct f sites, in the order they first appear.
    # The constraint, lam and the occupation of the f fermions are one per
    # moment, whatever the number of pairs that share its f site
    fsites = list(dict.fromkeys(int(fi) for (ci, fi) in pairs))
    if form_factor is None: # every bond is a channel, with its own field
        bonds = kondo_bonds(h0, pairs, J, rcut=rcut)
        chan = np.arange(len(bonds)) # the field of each bond
        amp = np.ones(len(bonds), dtype=np.complex128) # and its amplitude
        Jg = np.array([b[3] for b in bonds], dtype=np.float64)/2.0 # J/N, N=2
    else: # one channel per moment, a combination of conduction orbitals
        npf = [sum(int(p[1]) == fi for p in pairs) for fi in fsites]
        if max(npf) > 1:
            fi = fsites[int(np.argmax(npf))]
            raise ValueError("with form_factor every Kondo pair is the one "
                    "channel of its moment, so an f site can appear in "
                    "only one pair; the f site %d appears in %d pairs. Put "
                    "the conduction sites of the moment in its form factor "
                    "instead" % (fi, max(npf)))
        fbonds = kondo_bonds(h0, pairs, form_factor, rcut=rcut,
                amplitude=True)
        Jm = channel_couplings(h0, pairs, J)
        if np.any(Jm == 0.0):
            raise ValueError("with form_factor every moment has one channel "
                    "and J is its coupling, which must not vanish; it is "
                    "J=0 at the moment %d" % int(np.nonzero(Jm == 0.0)[0][0]))
        chan = np.array([b[1] for b in fbonds], dtype=int)
        amp = np.array([b[3] for b in fbonds], dtype=np.complex128)
        bonds = [(c, m, R, Jm[m]) for (c, m, R, phi) in fbonds]
        Jg = Jm/2.0 # J/N, N=2
    nfield = len(Jg)
    unit = energy_unit(h0, 2.0*np.max(np.abs(Jg), initial=0.0))
    if T is None: T = 2e-2*unit
    cb = np.array([b[0] for b in bonds], dtype=int) # conduction site
    fb = np.array([pairs[b[1]][1] for b in bonds], dtype=int) # its f site
    mb = np.array([fsites.index(fi) for fi in fb], dtype=int) # its moment
    Rb = [tuple(int(x) for x in b[2]) for b in bonds] # cell of the c site
    h1 = h0.get_dense()
    h1.nk = nk # the mesh and the smearing of the loop, which the
    h1.temperature = T # observables of the converged h read it at
    # its mu is fixed once from the bare bands, which is not a held
    # charge, so the readouts rebuild no occupations of the loop
    h1.filling = h1.filling_nk = None
    h1.simplex_filling = None # no simplex weights here
    h1.loop_terms = None # nor what a sum of loops left in the start
    h1.holds_filling = None # this loop has its own responses
    h1.integration = None # the same
    h1.loop_matrices = None # the same
    h1.condensate = h1.energy_cut = None # the same
    h1.matrix_error = loop_error(tol)*unit # the noise of the fields, whose
    # tol is relative
    hop0 = h1.get_dict()
    forb = np.array([[2*fi, 2*fi+1] for fi in fsites], dtype=int)
    nc0 = None # conduction electrons per cell, when their number is held
    if conduction_electrons is not None:
        nc0 = _held_number(conduction_electrons, fermi, T,
                h1.intra.shape[0] - forb.size)
        ntot = nc0 + Q*len(fsites) # with the f fermions, what mu counts
        # the start of the search, from the bare bands with that number
        mu = h1.get_fermi4filling(ntot/h1.intra.shape[0], nk=nk)
    elif fermi is None: # fixed once, from the bare bands
        mu = h1.get_fermi4filling(filling, nk=nk)
    else:
        if np.ndim(fermi) != 0 or not np.isfinite(fermi) \
                or np.imag(fermi) != 0.0:
            raise ValueError("fermi, the chemical potential held fixed in "
                    "the loop, must be a real number; got "+repr(fermi))
        mu = float(np.real(fermi))
    V, lam = _seed(mf, nfield, len(fsites), form_factor is not None)
    if form_factor is not None: # a moment without bonds has no field
        V[np.bincount(chan, minlength=nfield) == 0] = 0.0
    # the density matrix of direction -R holds the bond of the cell R
    ds = [(0, 0, 0)] + sorted({_minus(R) for R in Rb} - {(0, 0, 0)})
    ks = np.array(h1.geometry.get_kmesh(nk=nk)) # the mesh of the loop

    def build_extra(V, lam):
        out = {d: np.zeros(h1.intra.shape, dtype=np.complex128)
                for d in set(ds) | set(Rb)}
        for idx, fi in enumerate(fsites):
            for s in (0, 1): # the constraint, on the two spin components
                out[(0, 0, 0)][2*fi+s, 2*fi+s] += lam[idx]
        # V_b f^dagger_{f,0} c_{c,R} is the element [f, c] of the hopping
        # of direction R (a matrix m[d] of the Hamiltonian couples the
        # orbital i of the cell 0 to the orbital j of the cell d, as in
        # the Fock term of densitydensity.get_mf_normal), and its
        # conjugate c^dagger_{c,R} f_{f,0} = c^dagger_{c,0} f_{f,-R} the
        # element [c, f] of direction -R. For R=0 both land on the
        # intracell matrix
        for b in range(len(bonds)):
            for s in (0, 1): # spin components
                cc, ff = 2*cb[b] + s, 2*fb[b] + s
                out[Rb[b]][ff, cc] += V[chan[b]]*amp[b]
                out[_minus(Rb[b])][cc, ff] += np.conjugate(V[chan[b]]*amp[b])
        return out

    def evaluate(V, lam, mu):
        hop = MultiHopping(hop0) + MultiHopping(build_extra(V, lam))
        h = h1.copy()
        h.set_multihopping(hop)
        h.fermi = mu
        h.shift_fermi(-mu)
        dms = h.get_density_matrix(nk=nk, T=T, ds=ds)
        dm = dms[(0, 0, 0)]
        nfocc = np.array([(dm[2*fi, 2*fi] + dm[2*fi+1, 2*fi+1]).real
                for fi in fsites])
        ncocc = np.array([(dm[2*ci, 2*ci] + dm[2*ci+1, 2*ci+1]).real
                for (ci, fi) in pairs])
        # sum_s <c^dagger_{c,R,s} f_{f,0,s}>: get_density_matrix returns
        # the transpose of the density matrix, dm[d][i,j] =
        # <c^dagger_{i,0} c_{j,d}>, and the bond is
        # <c^dagger_{c,0} f_{f,-R}> by translation, the element [c,f] of
        # the direction -R (the Fock term of densitydensity.get_mf_normal
        # reads the bond of v[d][i,j] from dm[-d][j,i] the same way). With
        # [f,c] the target is conj(V), which is the same for a real V,
        # relaxes a complex seed to a real one, and is not a solution when
        # the phases of V cannot be removed (a complex hopping between the
        # moments)
        Ab = np.array([dms[_minus(Rb[b])][2*cb[b], 2*fb[b]]
                + dms[_minus(Rb[b])][2*cb[b]+1, 2*fb[b]+1]
                for b in range(len(bonds))], dtype=np.complex128)
        # the order parameter of a channel, sum_s <psi^dagger_s f_s> with
        # psi = sum_b phi_b c_b: the bonds of the field with conj(phi_b)
        A = np.zeros(nfield, dtype=np.complex128)
        np.add.at(A, chan, np.conjugate(amp)*Ab)
        # the conduction electrons of the cell: every fermion but the f ones
        return h, A, (nfocc, ncocc, dm_charge(dms) - np.sum(nfocc))

    def residual(V, A, nfocc):
        # V's residual is RELATIVE (to max(|V|,|target|), not an absolute
        # tolerance: V=0 is always a self-consistent solution (Eq. 77, like
        # the trivial BCS gap-equation root), so a seed that is subcritical
        # for this J decays geometrically toward it, V_target=c*V with
        # |c|<1 -- an ABSOLUTE |V_target-V|<maxerror check then declares
        # false convergence as soon as the still-decaying |V| itself
        # happens to be small (observed directly: at J values just below a
        # sharp hybridization threshold, this reported a converged but
        # meaningless V~1e-6, changing with maxerror/maxiter rather than
        # reflecting any actual fixed point). The relative version's
        # residual |c*V-V|/max(|V|,|c*V|) = |1-c|/max(1,|c|) stays constant
        # under this decay (V cancels out), so it only reports converged
        # when V has genuinely stopped moving relative to its own size --
        # a decaying-to-zero trajectory instead correctly exhausts maxiter
        # and reports non-convergence (the caller can re-run unseeded to
        # get the exact V=0 answer directly, or increase maxiter).
        #
        # Each field is relative to its own size, down to a floor that
        # follows the largest field, for a field that vanishes by symmetry
        # (see field_residual)
        v_resid = field_residual(V, -Jg*A)
        out = max(v_resid, np.max(np.abs(nfocc[0] - Q)))
        if nc0 is not None: out = max(out, abs(nfocc[2] - nc0))
        return out

    def multipliers(V, lam, mu):
        """lam and mu of the fields V, and the largest error of the
        occupations that they hold. At a fixed chemical potential they
        are the ones given, and lam moves with the fields in the loop
        below. With a held number of electrons they are the ones that
        hold it, and one fermion on every moment, for these fields
        (hold_occupations)."""
        if nc0 is None: return lam, mu, 0.0
        h = h1.copy()
        h.set_multihopping(MultiHopping(hop0)
                + MultiHopping(build_extra(V, np.zeros(len(fsites)))))
        hop = np.zeros(len(fsites)) # the largest hopping of every moment
        np.maximum.at(hop, mb, np.abs(V[chan]*amp))
        tol = max(1e-2*maxerror, 1e-12) # inside the tol of the loop
        return hold_occupations(h.get_hk_gen(), ks, forb, lam, mu, T, Q,
                ntot, tol, free=free_moments(hop, tol))

    def pack(h, V, lam, mu, nfocc, converged, ite, err, miss=0.0):
        scf = _pack(h, V, lam, nfocc[0], 2.0*Jg, Q, nk, T, converged)
        if not miss < maxerror: # the multipliers were not found, see HELD_BY
            scf.held_by = "multipliers"
            scf.multipliers_error = miss # of the occupations they hold
            scf.held_message = ("The Newton search on them stops at its "
                    "cap of %d steps (scftk.kondolattice.NEWTON_STEPS)"
                    % NEWTON_STEPS)
        # at a held number, the free energy Omega + mu N (see _pack)
        if nc0 is not None: scf.total_energy += mu*ntot
        scf.conduction_occupation = nfocc[1]
        scf.conduction_electrons = nfocc[2]
        scf.kondo_bonds = list(bonds)
        scf.form_factor = None if form_factor is None else amp.copy()
        scf.iterations, scf.residual, scf.tol = ite, err, maxerror
        # the charge of the convergence contract is the one of the
        # conduction electrons: the f fermions are held by the constraint
        record_charge(scf, nfocc[2], nc0, T=T, nkpoints=len(ks),
                engine="exact")
        return check_charge(scf)

    # The update is linear mixing of x = (V, lam) towards
    # F(x) = (-J A, lam + 4 T (n_f - Q)) (see T's docstring above), and it
    # goes through the Anderson acceleration of scftk/fieldacceleration.py
    # with mix as its damping: each field V stays within half of the size
    # of its linearly mixed value, so that a seed keeps its phase and a
    # field that decays still decays, and each lam within T of its linear
    # step, the window where n_f responds to it at a fixed chemical
    # potential. With a held number lam comes from the search of the
    # multipliers, n_f = Q, so it takes the linear step, which leaves it
    # where the search put it, and only V is accelerated.
    nv = len(V)
    accelerate = FieldAcceleration(mix, np.ones(2*nv + len(lam)),
            ACCELERATION_DEPTH, parts=[[i, nv + i] for i in range(nv)],
            bounds=np.concatenate([np.full(2*nv, np.inf),
                np.full(len(lam), T if nc0 is None else 0.0)]))

    def linear(V, lam, A, nfocc):
        return (1 - mix)*V + mix*(-Jg*A), lam + 4*mix*T*(nfocc[0] - Q)

    def update(V, lam, A, nfocc):
        if ACCELERATION_DEPTH == 0: return linear(V, lam, A, nfocc)
        target = -Jg*A
        x = accelerate(np.concatenate([V.real, V.imag, lam]),
                np.concatenate([target.real, target.imag,
                    lam + 4*T*(nfocc[0] - Q)]))
        return x[:nv] + 1j*x[nv:2*nv], x[2*nv:]

    # the multipliers hold the occupations when the error that their
    # search reached, miss, is below the tol of the loop
    ite = 0
    while True:
        lam, mu, miss = multipliers(V, lam, mu)
        h, A, nfocc = evaluate(V, lam, mu)
        diff = residual(V, A, nfocc)
        if diff < maxerror: # one more step, the linear one, as it was
            Vl, laml = linear(V, lam, A, nfocc)
            laml, mul, missl = multipliers(Vl, laml, mu)
            hl, Al, nfoccl = evaluate(Vl, laml, mul)
            err = residual(Vl, Al, nfoccl)
            held = missl < maxerror and err < maxerror
            if held or (maxiter is not None and ite >= maxiter):
                return pack(hl, Vl, laml, mul, nfoccl, held, ite, err, missl)
            # Along a slow mode of the linear map this step can leave the
            # tol that the accelerated step had reached: on a 2-site chain
            # (J=1.5, onsite +-0.3, nk=100, tol=1e-6) it went from 9.7e-7
            # to 1.08e-6, while the accelerated steps from the same point
            # reach 6.4e-8 and 7.6e-10. So the loop goes on from the
            # accepted point instead of stopping unconverged
        V, lam = update(V, lam, A, nfocc)
        # without the multipliers that hold the number there is no state
        # to iterate on
        if not miss < maxerror or (maxiter is not None and ite >= maxiter):
            return pack(h, V, lam, mu, nfocc, False, ite, diff, miss)
        ite += 1


def _pack(h, V, lam, nfocc, J, Q, nk, T, converged):
    scf = KondoLatticeSCF()
    scf.hamiltonian = h
    scf.converged = converged
    scf.hybridization = V
    scf.local_occupation = nfocc
    scf.constraint_lambda = lam
    # The total energy is the grand potential per unit cell at the fixed
    # mu and at the smearing T of the loop,
    #
    #   Omega = -T (1/Nk) sum_kn ln(1 + exp(-(e_kn - mu)/T))
    #           + sum_b N|V_b|^2/J_b - sum_j lam_j Q ,
    #
    # with e_kn the bands of the mean-field Hamiltonian (h is already
    # shifted by -mu). The loop occupies the states with the Fermi-Dirac
    # weight at T, and the derivative of the band term in V_b is that
    # same weighted <dH/dV_b>, so Omega is stationary in every V_b at the
    # fixed point, and in lam_j once n_f = Q. As a result its derivative
    # in mu along the converged solutions is minus the electron count,
    # and two solutions at the same mu and T compare by it. (With a held
    # number of electrons the loop adds mu N to it, with N the total
    # number of fermions per cell: the free energy, which is the maximum
    # in lam and mu of constraint_function plus the constant of the
    # fields, so it is stationary in mu too, two solutions with the same
    # number compare by it, and its derivative in the number is mu.) The
    # constants
    # are those of Eq. 83: N|V|^2/J from the Hubbard-Stratonovich
    # transform, Eq. 78 (see hs_constant for why the N is there), and
    # -lam Q from lam (n_f - Q), Eq. 81. They multiply the identity, so
    # the one-body matrix does not contain them. No other double-counting
    # term is needed: unlike a generic V/U density-density interaction,
    # the Coqblin-Schrieffer coupling only enters through this one
    # Hubbard-Stratonovich channel.
    from ..htk.eigenvectors import peigvalsh_bloch
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the mesh of the loop
    es = peigvalsh_bloch(h.get_hk_gen(), ks) # bands measured from mu
    etot = band_grand_potential(es, T)/len(ks)
    etot += hs_constant(V, J) - np.sum(lam)*Q
    scf.total_energy = float(etot)
    return scf
