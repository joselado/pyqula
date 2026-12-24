"""The quantum O(2) rotor of one localized orbital in the slave-rotor mean
field of an Anderson lattice (Florens and Georges, arXiv:cond-mat/0404334,
Sec. II and III.A).

The physical f electron of the orbital is written as f_s = s_s e^{-i theta},
an auxiliary fermion s (the spinon) times the lowering operator e^{-i theta}
of a rotor whose angular momentum L = -i d/dtheta counts the charge of the
orbital from half filling, L = sum_s (s^dag_s s_s - 1/2), so that the
Hubbard term (U/2)(n_f - 1)^2 becomes (U/2) L^2. In the mean field the
rotor of each orbital is on its own, with the Hamiltonian

    H_theta = (U/2) L^2 + h L + A e^{-i theta} + conj(A) e^{i theta} ,

where h is the Lagrange multiplier that holds the constraint on average and
A = sum_b conj(t_b) sum_s <c^dag_b s_s> collects the hybridization t_b of
the bonds of the orbital with the conduction electrons (Eq. Heff_rotor_AIM
of the paper, with K cos(theta) = A e^{-i theta} + h.c. for a real A, so
K = 2A). Its eigenstates are written in the basis of the angular momenta
|l>, l = -lmax..lmax, where e^{-i theta}|l> = |l-1>. Every integer l is
kept up to lmax, as in the paper, and not only l = -1, 0, 1: the constraint
is held on average, and at small U the ground state spreads over many l.
lmax grows until the thermal weight on the two ends of the basis is below
EDGE_WEIGHT."""
import numpy as np

EDGE_WEIGHT = 1e-14 # largest thermal weight on the ends of the l basis
LMAX_START = 6 # the smallest basis, l = -6..6
LMAX_CAP = 2048 # the largest lmax, a basis of 4097 angular momenta


class RotorState():
    """The thermal states of a set of rotors, one per entry of the leading
    index of every array: .L = <L>, .X = <e^{-i theta}>, .free_energy =
    -T ln Tr exp(-H/T) and .chi = d<L>/dh, the static response of the
    charge to the multiplier, which is negative. For one rotor (rotor_state)
    they are numbers, and it also has .energies, .weights (Boltzmann) and
    .raise_elements[n, m] = <n|e^{i theta}|m> between eigenstates."""
    pass


def _rotor_batch(U, h, A, T, lmax):
    """The thermal states of rotors with one basis size lmax: the values
    (L, X, free_energy, chi) of each, the pieces of the spectrum that
    rotor_state keeps and the weight on the ends of the basis. The basis of
    each rotor is centered at its l0, the l closest to -h/U, the minimum of
    (U/2) l^2 + h l, and H is written without the constant
    (U/2) l0^2 + h l0, so that its diagonal (U/2)(l-l0)^2 + (U l0 + h)(l-l0)
    stays of order U at any h"""
    l0 = np.round(-h/U)
    dl = np.arange(-lmax, lmax+1)
    i = np.arange(len(dl))
    H = np.zeros((len(U), len(dl), len(dl)), dtype=np.complex128)
    H[:, i, i] = 0.5*U[:, None]*dl**2 + (U*l0 + h)[:, None]*dl
    H[:, i[:-1], i[1:]] = A[:, None] # <l-1|e^{-i theta}|l> = 1
    H[:, i[1:], i[:-1]] = np.conjugate(A)[:, None]
    es, vs = np.linalg.eigh(H)
    w = np.exp(-(es - es[:, :1])/T) # the largest one is 1
    Z = np.sum(w, axis=1)
    p = w/Z[:, None] # Boltzmann weights
    edge = np.sum(p*(np.abs(vs[:, 0])**2 + np.abs(vs[:, -1])**2), axis=1)
    vh = np.conjugate(np.swapaxes(vs, 1, 2))
    low = vh[:, :, :-1]@vs[:, 1:] # <n|e^{-i theta}|m>
    X = np.sum(p*np.einsum("rnn->rn", low), axis=1)
    # L - l0, which has the same response as L and no large numbers
    Lm = vh@(dl[None, :, None]*vs)
    dL = np.sum(p*np.einsum("rnn->rn", Lm).real, axis=1)
    # d<L>/dh = sum_ab |L_ab|^2 (p_a - p_b)/(E_a - E_b) + <L>^2/T, with
    # -p_a/T for a = b and for levels degenerate on the scale of T
    de = es[:, :, None] - es[:, None, :]
    same = np.abs(de) < 1e-9*max(T, 1e-300)
    K = np.repeat(-p[:, :, None]/T, len(dl), axis=2)
    np.divide(p[:, :, None] - p[:, None, :], de, out=K, where=~same)
    chi = np.sum(np.abs(Lm)**2*K, axis=(1, 2)) + dL**2/T
    F = 0.5*U*l0**2 + h*l0 + es[:, 0] - T*np.log(Z)
    return (l0 + dL, X, F, chi), (es, p, low), edge


def _solve_rotors(U, h, A, T):
    """Yield (indices, values, spectrum) of the groups of rotors with the
    same basis size, each in a basis large enough that the result does not
    depend on its size (see the module docstring)"""
    if not np.all(U > 0.0):
        raise ValueError("the rotor needs a Hubbard U > 0, the energy of "
                "its angular momentum; got U="+str(U))
    # the spread of the state in l grows as (|A|/U)^(1/4) at small U and as
    # sqrt(T/U) with temperature
    lmax = LMAX_START + (4*(np.abs(A)/U)**0.25 + 4*np.sqrt(T/U)).astype(int)
    left = np.arange(len(U)) # the rotors without a converged basis
    while len(left) > 0:
        l = np.min(lmax[left])
        if l > LMAX_CAP:
            m = left[np.argmin(lmax[left])]
            raise ValueError("the rotor needs more than %d angular momenta "
                    "for U=%g, |A|=%g and T=%g: U is too small against the "
                    "hybridization and the temperature. Use U=0 for an "
                    "orbital without interaction" % (2*LMAX_CAP+1, U[m],
                        abs(A[m]), T))
        now = left[lmax[left] == l]
        values, spectrum, edge = _rotor_batch(U[now], h[now], A[now], T, l)
        done = edge < EDGE_WEIGHT
        if np.any(done):
            yield (now[done], [x[done] for x in values],
                    [x[done] for x in spectrum])
        lmax[now[~done]] *= 2
        left = np.setdiff1d(left, now[done])


def rotor_states(U, h, A, T):
    """The thermal states of the rotors (U/2) L^2 + h L + A e^{-i theta} +
    h.c. at the temperature T > 0, for arrays U, h and A with one entry per
    rotor. The rotors are independent of each other, and the ones with the
    same basis size are diagonalized together."""
    U, h, A = np.asarray(U, float), np.asarray(h, float), np.asarray(A)
    out = RotorState()
    out.L, out.free_energy, out.chi = [np.zeros(len(U)) for i in range(3)]
    out.X = np.zeros(len(U), dtype=np.complex128)
    for (ms, (L, X, F, chi), spectrum) in _solve_rotors(U, h, A, T):
        out.L[ms], out.X[ms], out.free_energy[ms], out.chi[ms] = L, X, F, chi
    return out


def rotor_state(U, h, A, T):
    """The thermal state of one rotor (see rotor_states), with its
    spectrum and the matrix elements that rotor_transitions reads"""
    out = RotorState()
    (group,) = _solve_rotors(np.array([U], dtype=float),
            np.array([h], dtype=float), np.array([A]), T)
    (L, X, F, chi), (es, p, low) = group[1:]
    out.L, out.X = float(L[0]), complex(X[0])
    out.free_energy, out.chi = float(F[0]), float(chi[0])
    out.energies, out.weights = es[0], p[0]
    out.raise_elements = np.conjugate(low[0]).T # <n|e^{i theta}|m>
    return out


def rotor_transitions(state, cutoff=1e-12):
    """The transitions of the rotor that the electron f^dag = s^dag e^{i theta}
    makes, for its Green function: a list of (dE, w_add, w_remove), one per
    pair of eigenstates m -> n with dE = E_n - E_m, where w_add = p_m
    |<n|e^{i theta}|m>|^2 goes with a spinon that is added (weight 1 - n_F)
    and w_remove = p_n |<n|e^{i theta}|m>|^2 with one that is removed
    (weight n_F). The transitions with dE = 0 (n = m, and degenerate
    states) are summed into one, whose two weights are the same. Pairs
    whose weights are both below cutoff are dropped."""
    M = np.abs(state.raise_elements)**2 # [n, m]
    p = state.weights
    wadd = M*p[None, :] # p_m
    wrem = M*p[:, None] # p_n
    dE = state.energies[:, None] - state.energies[None, :]
    keep = (wadd + wrem) > cutoff
    out = []
    # degenerate on the scale of the energies of the thermal states
    scale = 1. + np.max(np.abs(state.energies[p > cutoff]))
    zero = keep & (np.abs(dE) < 1e-12*scale)
    if np.any(zero):
        out.append((0.0, float(np.sum(wadd[zero])), float(np.sum(wrem[zero]))))
    for n, m in zip(*np.nonzero(keep & ~zero)):
        out.append((float(dE[n, m]), float(wadd[n, m]), float(wrem[n, m])))
    return out
