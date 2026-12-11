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
    """The thermal state of one rotor: .energies and .vectors (columns, in
    the basis of .ls), .weights (Boltzmann), .X = <e^{-i theta}>,
    .L = <L>, .free_energy = -T ln Tr exp(-H/T), .chi = d<L>/dh, the
    static response of the charge to the multiplier, which is negative,
    and .raise_elements[n, m] = <n|e^{i theta}|m> between eigenstates."""
    pass


def rotor_matrix(U, h, A, lmax, l0=0):
    """The matrix of H_theta in the basis l = l0-lmax..l0+lmax, without the
    constant (U/2) l0^2 + h l0, so that the diagonal is
    (U/2)(l-l0)^2 + (U l0 + h)(l-l0) and stays of order U at any h"""
    dl = np.arange(-lmax, lmax+1)
    lower = np.eye(len(dl), k=1) # e^{-i theta}: <l-1|e^{-i theta}|l> = 1
    H = np.diag(0.5*U*dl**2 + (U*l0 + h)*dl).astype(np.complex128)
    H += A*lower + np.conjugate(A)*lower.T
    return l0 + dl, H, lower


def rotor_state(U, h, A, T):
    """The thermal state of the rotor (U/2) L^2 + h L + A e^{-i theta} + h.c.
    at the temperature T > 0, in a basis large enough that the result does
    not depend on its size (see the module docstring). The basis is
    centered at the l closest to -h/U, the minimum of (U/2) l^2 + h l."""
    from scipy.special import logsumexp
    if not U > 0.0:
        raise ValueError("the rotor needs a Hubbard U > 0, the energy of "
                "its angular momentum; got U="+str(U))
    l0 = int(np.round(-h/U))
    const = 0.5*U*l0**2 + h*l0 # the energy of |l0>, kept apart
    # the spread of the state in l grows as (|A|/U)^(1/4) at small U and as
    # sqrt(T/U) with temperature
    lmax = LMAX_START + int(4*(abs(A)/U)**0.25 + 4*np.sqrt(T/U))
    while True:
        if lmax > LMAX_CAP:
            raise ValueError("the rotor needs more than %d angular momenta "
                    "for U=%g, |A|=%g and T=%g: U is too small against the "
                    "hybridization and the temperature. Use U=0 for an "
                    "orbital without interaction" % (2*LMAX_CAP+1, U, abs(A),
                        T))
        ls, H, lower = rotor_matrix(U, h, A, lmax, l0)
        es, vs = np.linalg.eigh(H)
        x = -(es - es[0])/T
        p = np.exp(x - logsumexp(x)) # Boltzmann weights
        edge = np.sum(p*(np.abs(vs[0, :])**2 + np.abs(vs[-1, :])**2))
        if edge < EDGE_WEIGHT: break
        lmax *= 2
    out = RotorState()
    out.ls, out.energies, out.vectors, out.weights = ls, es, vs, p
    out.lmax = lmax
    out.free_energy = const + es[0] - T*logsumexp(x)
    low = np.conjugate(vs).T@lower@vs # <n|e^{-i theta}|m>
    out.X = complex(np.sum(p*np.diag(low)))
    # L - l0, which has the same response as L and no large numbers
    Lm = np.conjugate(vs).T@((ls - l0)[:, None]*vs)
    Ld = np.diag(Lm).real
    out.L = float(l0 + np.sum(p*Ld))
    # d<L>/dh = sum_ab |L_ab|^2 (p_a - p_b)/(E_a - E_b) + <L>^2/T, with
    # -p_a/T for a = b and for levels degenerate on the scale of T
    de = es[:, None] - es[None, :]
    same = np.abs(de) < 1e-9*max(T, 1e-300)
    K = np.empty_like(de)
    np.divide(p[:, None] - p[None, :], de, out=K, where=~same)
    K = np.where(same, -p[:, None]/T, K)
    out.chi = float(np.sum(np.abs(Lm)**2*K) + np.sum(p*Ld)**2/T)
    out.raise_elements = np.conjugate(low).T # <n|e^{i theta}|m>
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
