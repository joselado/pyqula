"""Linear spin-wave theory of a spin model with general bond exchange
tensors and a Zeeman field, around a classical reference state with a
local frame per site.

The model is

  H = (1/2) sum_{i != j} S_i^T J_ij S_j - sum_i h_i . S_i,

so a bond is counted once (J S_i.S_j with J > 0 antiferromagnetic, as in
the papers of the Kitaev magnets, arXiv:1802.04283). The tensor of a pair
is given as a function J(r_i, r_j) of the two positions, a number (the
Heisenberg coupling) or a 3x3 matrix, and the function has to give
J(r_j, r_i) = J(r_i, r_j)^T; the antisymmetric part of the tensor is the
Dzyaloshinskii-Moriya vector, J^{ab} = eps_{abc} D_c for D.(S_i x S_j).

Each site has a reference direction n_i and a right-handed frame (e1, e2,
n_i), with u_i = e1 + i e2. The Holstein-Primakoff expansion to the order S
is

  S_i = S_i n_i + sqrt(S_i/2) (conj(u_i) a_i + u_i a_i^dag) - n_i a_i^dag a_i,

so the local S^+ = S.(e1 + i e2) is sqrt(2 S_i) a_i. The term
linear in the bosons vanishes when the local field sum_j J_ij S_j n_j - h_i
is parallel to n_i on every site, which is the condition that the
reference is a classical stationary state; when it is not, the expansion
has no meaning and the routine raises. The quadratic part is

  H_2 = sum_ij alpha_ij a_i^dag a_j + (1/2) sum_ij (beta_ij a_i^dag a_j^dag + h.c.),
  alpha_ij = (sqrt(S_i S_j)/2) u_i^T J_ij conj(u_j)
             + delta_ij (h_i.n_i - sum_l n_i^T J_il n_l S_l),
  beta_ij  = (sqrt(S_i S_j)/2) u_i^T J_ij u_j,

and with the bosons of momentum k, H_2 = (1/2) sum_k Y_k^dag M(k) Y_k +
const, Y_k = (a_k, a^dag_{-k}),

  M(k) = [[A(k), B(k)], [B(k)^dag, conj(A(-k))]],

the form of arXiv:1802.04283 (their H_LSW, with A^T(-k) = conj(A(-k))). The
magnon energies are the positive eigenvalues of sigma_3 M(k), from the
paraunitary diagonalization of bsetk.solve.solve_pseudo_hermitian, which
needs M(k) positive definite: a zero mode (a Goldstone mode) or an
unstable reference raises here before the solver is called.

Two Bloch conventions are built. In the cell convention, the one of
pyqula's electrons, A(q) = sum_R alpha_R e^{2 pi i q.R}, periodic in the
reduced momentum q. In the atomic convention every boson carries the phase
of its own position, A(q) = sum_R alpha_R e^{2 pi i q.(R + x_b - x_a)},
which is the e^{i k.delta} of the papers and the convention of the Berry
curvature that enters the thermal Hall conductivity (spinwavestk/topology.py).
The two are related by the diagonal unitary diag(D, D), D = e^{2 pi i q.x},
the same on the particle and the hole half, so they have the same energies."""

import numpy as np


def local_frame(n):
    """A right-handed frame (e1, e2, n) for the unit vector n, as the
    complex vector u = e1 + i e2 and n"""
    n = np.array(n, dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        raise ValueError("a reference direction of a spin must be a nonzero "
                "vector, got "+str(n))
    n = n/norm
    v = np.array([0., 0., 1.]) if abs(n[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = v - v.dot(n)*n
    e1 = e1/np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1 + 1j*e2, n


def coupling_tensor(J, where):
    """The coupling J of a pair as a real 3x3 tensor. where names the pair
    in the error, a string or a function that returns one, so that it is
    written only when there is an error"""
    J = np.array(J)
    if J.ndim == 0: J = float(np.real(J))*np.identity(3)
    if J.shape != (3, 3):
        raise ValueError("the coupling of a pair must be a number or a 3x3 "
            "tensor, got shape %s at %s"%(str(J.shape), _where(where)))
    if np.max(np.abs(np.imag(J))) > 0.:
        raise ValueError("the exchange tensor of a spin model is real, got a "
            "complex one at %s"%_where(where))
    return np.array(np.real(J), dtype=np.float64)


def _where(where): return where() if callable(where) else where


def fractional_positions(g):
    """The reduced coordinates (x1, x2) of the sites of a 2d geometry"""
    R = np.array([g.a1[0:2], g.a2[0:2]], dtype=np.float64).T
    return np.array([np.linalg.solve(R, np.array(r)[0:2]) for r in g.r])


def cells_within(g, rcut):
    """The lattice vectors (as integer triples) of every cell that can hold
    a site within rcut of a site of the cell 0"""
    if g.dimensionality == 0: return [np.zeros(3, dtype=int)]
    r = np.array(g.r)
    ext = np.max(np.linalg.norm(r[:, None, :]-r[None, :, :], axis=2))
    a = [np.array(g.a1), np.array(g.a2), np.array(g.a3)]
    # the shortest distance between the planes of the lattice bounds the
    # number of cells along each vector
    if g.dimensionality == 1:
        n = [int(np.ceil((rcut+ext)/np.linalg.norm(a[0])))+1, 0, 0]
    elif g.dimensionality == 2:
        area = abs(a[0][0]*a[1][1]-a[0][1]*a[1][0])
        h1 = area/np.linalg.norm(a[1][0:2]) # height of a1 over a2
        h2 = area/np.linalg.norm(a[0][0:2])
        n = [int(np.ceil((rcut+ext)/h1))+1, int(np.ceil((rcut+ext)/h2))+1, 0]
    else:
        raise NotImplementedError("the linear spin waves are built for "
            "dimensionality 0, 1 and 2, got "+str(g.dimensionality))
    out = []
    for i in range(-n[0], n[0]+1):
        for j in range(-n[1], n[1]+1):
            out.append(np.array([i, j, 0]))
    return out


class SpinWaveHamiltonian():
    """The linear spin-wave Hamiltonian of a spin model around a reference
    state (module docstring): the blocks alpha_R and beta_R of every cell R,
    the reduced positions x of the sites, and the reference itself.

      hk(q)          M(q) in the cell convention, 2n x 2n Hermitian
      hk_atomic(q)   M(q) in the atomic convention
      dhk_atomic(q)  the derivatives of M(q) in the atomic convention with
                     respect to the two reduced coordinates q1, q2
      solve(q)       the magnon energies (n,) and the paraunitary
                     eigenvectors of the positive branch, as rows t_n with
                     t^dag sigma_3 t = 1, in the cell convention
      positions      the reduced positions of the 2n components of a
                     state, (2n, 2), the same on the two halves"""
    def __init__(self, cells, alpha, beta, x, directions, spins, geometry):
        self.cells = [np.array(R, dtype=int) for R in cells]
        self.alpha = [np.array(a, dtype=np.complex128) for a in alpha]
        self.beta = [np.array(b, dtype=np.complex128) for b in beta]
        self.x = np.array(x, dtype=np.float64)
        self.n = len(self.x)
        self.directions = np.array(directions, dtype=np.float64)
        self.spins = np.array(spins, dtype=np.float64)
        self.geometry = geometry
        self.positions = np.concatenate([self.x, self.x])
        # the bond vectors in reduced coordinates, R + x_b - x_a
        self.bonds = [np.array(R[0:2], dtype=np.float64)[None, None, :]
                + self.x[None, :, :] - self.x[:, None, :] for R in self.cells]
    def _blocks(self, q, atomic, d=None):
        """A(q), B(q) and conj(A(-q)), or their derivatives along the
        reduced direction d (0 or 1) in the atomic convention"""
        q = np.array(q, dtype=np.float64).reshape(-1)[0:2]
        A = np.zeros((self.n, self.n), dtype=np.complex128)
        B = np.zeros((self.n, self.n), dtype=np.complex128)
        Am = np.zeros((self.n, self.n), dtype=np.complex128)
        for R, a, b, delta in zip(self.cells, self.alpha, self.beta,
                                  self.bonds):
            if atomic: ph = np.exp(2j*np.pi*(delta@q))
            else: ph = np.exp(2j*np.pi*np.dot(q, R[0:2]))*np.ones(a.shape)
            if d is not None: ph = ph*2j*np.pi*delta[:, :, d]
            A += a*ph
            B += b*ph
            Am += np.conj(a)*ph # conj(A(-q)) = sum conj(alpha) e^{+iqd}
        return A, B, Am
    def _assemble(self, A, B, Am):
        return np.block([[A, B], [np.conj(B).T, Am]])
    def hk(self, q):
        return self._assemble(*self._blocks(q, False))
    def hk_atomic(self, q):
        return self._assemble(*self._blocks(q, True))
    def dhk_atomic(self, q):
        return [self._assemble(*self._blocks(q, True, d)) for d in (0, 1)]
    def check_positive(self, M, q):
        """Raise unless M(q) is positive definite"""
        e = np.linalg.eigvalsh(M)
        scale = max(1., float(np.max(np.abs(e))))
        if e[0] < 1e-10*scale:
            raise ValueError("the spin-wave Hamiltonian M(q) is not positive "
                "definite at q=%s (lowest eigenvalue %.3e), so the "
                "reference state is unstable, or it has a magnon of zero "
                "energy, as the Goldstone mode of a magnet with a continuous "
                "symmetry; a paraunitary diagonalization needs a gap: add a "
                "small field or an exchange anisotropy that gaps it, or move "
                "the mesh with shift= when the zero mode sits at one "
                "point"%(np.round(np.array(q, dtype=float).reshape(-1)[0:2],
                    6).tolist(), e[0]))
    def solve(self, q, atomic=False, both=False):
        """Energies (n,) and eigenvectors (n, 2n) of the positive branch,
        rows normalized to t^dag sigma_3 t = 1; both=True returns the 2n
        eigenpairs of sigma_3 M, the positive branch first, with the
        eigenvalues of sigma_3 M (negative for the second half)"""
        from ..bsetk.solve import solve_pseudo_hermitian
        M = self.hk_atomic(q) if atomic else self.hk(q)
        self.check_positive(M, q)
        S = np.concatenate([np.ones(self.n), -np.ones(self.n)])
        es, ws = solve_pseudo_hermitian(S[:, None]*M, positive=not both,
                                        n1=self.n)
        es = np.real(es)
        norm = np.real(np.sum(np.conj(ws)*ws*S[None, :], axis=1))
        ws = ws/np.sqrt(np.abs(norm))[:, None]
        if both: # eigh sorts them ascending, so the positive half is last
            order = np.concatenate([np.arange(self.n, 2*self.n),
                                    np.arange(self.n)[::-1]])
            return es[order], ws[order]
        return es, ws
    def energies(self, q):
        """The magnon energies at the reduced momentum q, sorted"""
        return self.solve(q)[0]


def spinwave_hamiltonian(sm, directions=None):
    """Build the SpinWaveHamiltonian of the spin model sm (spinwaves.SpinModel)
    around the reference state with the directions n_i, an (n, 3) array or
    one vector for every site; None is along the field of each site, the
    fully polarized state, which needs a field on every site."""
    g = sm.geometry
    if g.dimensionality != 2:
        raise NotImplementedError("the linear spin waves with exchange "
            "tensors are built for two-dimensional geometries, got "
            "dimensionality %d"%g.dimensionality)
    ns = len(g.r)
    spins = np.array(sm.spins, dtype=np.float64).reshape(-1)
    if len(spins) != ns or np.any(spins <= 0.):
        raise ValueError("sm.spins must hold one positive spin length per "
            "site (%d), got %s"%(ns, str(spins)))
    field = np.array(sm.field, dtype=np.float64)
    if directions is None:
        nf = np.linalg.norm(field, axis=1)
        if np.min(nf) < 1e-12:
            raise ValueError("directions=None is the state polarized along "
                "the field, and some site has no field; give the reference "
                "state with directions=, one vector per site or one for all")
        directions = field
    directions = np.array(directions, dtype=np.float64)
    if directions.ndim == 1: directions = np.array([directions]*ns)
    if directions.shape != (ns, 3):
        raise ValueError("directions must be one 3-vector, or one per site "
            "as an (%d, 3) array, got shape %s"%(ns, str(directions.shape)))
    frames = [local_frame(d) for d in directions]
    us = np.array([f[0] for f in frames])
    ns_ = np.array([f[1] for f in frames])
    x = fractional_positions(g)
    r = np.array(g.r, dtype=np.float64)
    # every coupled pair (a in the cell 0, b in the cell R) with its tensor
    pairs = {} # tuple(R) -> list of (a, b, J)
    for (fun, rcut) in sm.couplings:
        for R in cells_within(g, rcut):
            dR = R[0]*np.array(g.a1) + R[1]*np.array(g.a2)
            # the candidate pairs in one array operation, with a margin, and
            # the exact test below on those only: the same pairs, in the
            # same order, as the loop over all ns^2 pairs of every cell,
            # which took 6 s at 196 sites
            dist = np.linalg.norm(r[None, :, :] + dR - r[:, None, :], axis=2)
            for (a, b) in np.argwhere(dist <= rcut + 1e-6):
                a, b = int(a), int(b)
                if a == b and not np.any(R): continue
                r2 = r[b] + dR
                if np.linalg.norm(r2-r[a]) > rcut + 1e-7: continue
                J = coupling_tensor(fun(r[a], r2), lambda: "the pair of %s "
                        "and %s"%(str(r[a]), str(r2)))
                if np.max(np.abs(J)) == 0.: continue
                Jt = coupling_tensor(fun(r2, r[a]), lambda: "the pair of %s "
                        "and %s"%(str(r2), str(r[a])))
                if np.max(np.abs(Jt-J.T)) > 1e-10*max(1., np.max(np.abs(J))):
                    raise ValueError("the coupling function must give "
                        "J(r_j, r_i) = J(r_i, r_j)^T, which is what makes "
                        "the energy a sum over bonds; it does not for "
                        "the pair of %s and %s"%(str(r[a]), str(r2)))
                pairs.setdefault(tuple(R), []).append((a, b, J))
    keys = sorted(set(list(pairs.keys()) + [(0, 0, 0)]))
    keys = sorted(set(keys + [tuple(-np.array(k)) for k in keys]))
    index = {k: i for i, k in enumerate(keys)}
    alpha = [np.zeros((ns, ns), dtype=np.complex128) for k in keys]
    beta = [np.zeros((ns, ns), dtype=np.complex128) for k in keys]
    i0 = index[(0, 0, 0)]
    localfield = -field.copy() # sum_j J_ij S_j n_j - h_i
    for k, lst in pairs.items():
        ip, im = index[k], index[tuple(-np.array(k))]
        for (a, b, J) in lst:
            # each ordered pair carries half of the bond (module docstring)
            sq = np.sqrt(spins[a]*spins[b])/4.
            c1 = sq*(us[a]@J@np.conj(us[b])) # a^dag_a a_b
            c2 = sq*(np.conj(us[a])@J@us[b]) # a^dag_b a_a
            c3 = sq*(us[a]@J@us[b]) # a^dag_a a^dag_b
            alpha[ip][a, b] += c1
            alpha[im][b, a] += c2
            beta[ip][a, b] += c3
            beta[im][b, a] += c3
            jnn = ns_[a]@J@ns_[b]
            alpha[i0][a, a] += -jnn*spins[b]/2.
            alpha[i0][b, b] += -jnn*spins[a]/2.
            localfield[a] += J@ns_[b]*spins[b]/2.
            localfield[b] += J.T@ns_[a]*spins[a]/2.
    for a in range(ns): alpha[i0][a, a] += field[a]@ns_[a]
    # the reference must be a classical stationary state
    scale = max(1., float(np.max(np.linalg.norm(localfield, axis=1))))
    lin = np.abs(np.array([us[a]@localfield[a] for a in range(ns)]))
    if np.max(lin) > 1e-8*scale:
        a = int(np.argmax(lin))
        raise ValueError("the reference state is not a classical stationary "
            "state: on the site %d the local field sum_j J_ij S_j n_j - h_i "
            "has a component %.3e perpendicular to its direction %s, so the "
            "spin-wave expansion has a term linear in the bosons. Give the "
            "directions of a stationary state, for example the classical "
            "ground state"%(a, lin[a], str(np.round(ns_[a], 6).tolist())))
    return SpinWaveHamiltonian(keys, alpha, beta, x, ns_, spins, g)
