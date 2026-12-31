# Time-dependent Hartree-Fock as an operator on a truncated density matrix
# (future_development/method_combinations.md, candidate 2).
#
# The linearized equation of motion of the one-body density matrix is
#
#   i dX/dt = L[X] ,   L[X] = [H, X] + [V[X], rho0] ,
#
# with H the converged mean-field Hamiltonian, rho0 its ground-state density
# matrix (rho_ab = <c^dag_b c_a>) and V[X] the Hartree-Fock mean field that
# a change X of the density matrix induces, the same functional the SCF uses
# (checked in tests/magnon/test_realspace_tdhf.py). Its eigenvalues on the
# particle-hole space are the TDHF (Casida) excitation energies, and nothing
# in it needs an eigenstate of H: Challacombe, arXiv:1001.2586, writes the
# same operator in an atomic basis for linear-scaling TDSCF.
#
# In a gapped state rho0 decays exponentially with distance, and so does
# every response X that a local probe drives, even for an extended mode. So
# X and rho0 are stored only on the pairs of sites within `radius` hops of
# each other (the hops of kpmtk/truncation.py), and one application of L
# costs the number of sites times the size of that ball.
#
# The particle-hole projection. With an exact rho0 the particle-hole space
# is invariant under L, but a truncated rho0 is not a projector and L then
# couples the particle-hole pairs to the occupied-occupied and empty-empty
# ones, whose frequencies e_i - e_j fill the low-energy window. Without a
# remedy this gave complex frequencies on a Neel chain truncated at three
# hops. The remedy is the annihilation of Challacombe (after Tretiak et
# al.), f(X) = P X Q + Q X P with P = rho0 and Q = 1 - P, applied before
# and after L. On Neel chains it removed every complex frequency and the
# response converged exponentially with the radius; on a honeycomb Neel
# state small complex frequencies remain (Im up to 1e-2 at 2 to 4 hops) and
# the response below the gap reaches a few 1e-3 only from 7 hops on. Inside
# the particle-hole continuum X is not short ranged, and the error is set by
# the broadening.
#
# The cost of the projection. Written as f(X) = P X + (1 - 2P) X P, it needs
# P X P only on the pattern. The kernel _particle_hole builds one row of
# P X (two radii) at a time and sums only the pattern entries of the second
# product, so the three-radii matrix P X P of the explicit sparse products
# never forms. It costs two multiplications per orbital of the ball, per
# stored entry: 3 to 12 times the operator without the projection at 4 to 6
# hops in 2D, where the explicit products cost 20 to 40 times. The
# measurements are in
# future_development/method_combinations.md, candidate 2.
#
# The response to a probe B measured with A,
#
#   chi_AB(w) = Tr[A (w + i delta - L)^-1 f([B, rho0])] ,
#
# is summed with a Chebyshev expansion of L at complex energy (the series of
# bsetk/chebyshev.py), so all the frequencies come from one recursion of
# matrix-vector products. L is not Hermitian, but on the particle-hole space
# of a stable mean field it is diagonalizable with a real spectrum, which is
# what the expansion needs (Lane et al., arXiv:2312.08349, do the same for
# linear spin waves). The recursion refuses to go on if its vectors grow,
# which is what a complex frequency would do.
import numpy as np
import scipy.sparse as sp
from numba import njit

from . import chebyshev
from .interaction import interaction_channels, V2dict
from ..topologytk.green import scaled_energy


@njit(cache=True)
def _particle_hole(ptr, ind, x, p, pt, n):
    """f(X) = P X Q + Q X P = P X + (1 - 2P) X P on the pattern (ptr, ind),
    with X, P and P^T given as their values on the pattern. Row i of P X
    (two radii) is built in a work array and only the pattern entries of
    the second product are summed, so P X P on three radii never forms.
    P_kj is read from row j of P^T, so the pattern must be symmetric, which
    a pattern of hops on the site graph is"""
    out = np.zeros(len(ind), dtype=np.complex128)
    px = np.zeros(n, dtype=np.complex128) # row i of P X
    xr = np.zeros(n, dtype=np.complex128) # row i of X
    for i in range(n):
        for a in range(ptr[i], ptr[i+1]):
            l = ind[a]
            xr[l] = x[a]
            for b in range(ptr[l], ptr[l+1]): px[ind[b]] += p[a]*x[b]
        for a in range(ptr[i], ptr[i+1]):
            j = ind[a]
            s = 0j # ((1 - 2P) X P)_ij, P_kj read from row j of P^T
            for b in range(ptr[j], ptr[j+1]):
                k = ind[b]
                s += (xr[k] - 2.*px[k])*pt[b]
            out[a] = px[j] + s
        for a in range(ptr[i], ptr[i+1]): # reset the work arrays
            l = ind[a]
            xr[l] = 0.
            for b in range(ptr[l], ptr[l+1]): px[ind[b]] = 0.
    return out


def _fold(md):
    """Sum a real-space dictionary {d: matrix} over d: the Gamma point of
    a periodic supercell, or the matrix of a 0D system"""
    out = None
    for m in V2dict(md, sparse=True).values():
        out = m if out is None else out + m
    return out.tocsr()


def gamma_hamiltonian(h):
    """The mean-field Hamiltonian at the Gamma point, as a sparse matrix"""
    return sp.csr_matrix(h.get_hk_gen()([0., 0., 0.]), dtype=np.complex128)


def pair_pattern(H, nsites, radius):
    """The orbital pairs whose sites are within radius hops of each other
    on the site graph of H, as a boolean CSR matrix. radius=None keeps every
    pair"""
    n = H.shape[0]
    if radius is None:
        return sp.csr_matrix(np.ones((n, n), dtype=bool))
    from ..kpmtk import truncation
    radius = truncation.check_radius(radius)
    adj = truncation.site_graph([H], nsites)
    S = sp.identity(nsites, dtype=bool, format="csr")
    A = (adj + S).astype(bool).tocsr()
    for _ in range(radius): S = (S@A).astype(bool).tocsr()
    per = n//nsites
    P = sp.kron(S, np.ones((per, per), dtype=bool), format="csr")
    P.sort_indices()
    return P


def fermi_occupations(e, T=0.):
    """The Fermi function at the Fermi level zero and temperature T, a
    step for T=0. The tanh form does not overflow at low temperature, the
    choice of chitk/pairchi.py, whose ladder is the reference of the
    finite-temperature operator here"""
    if T == 0.: return np.where(e < 0., 1., 0.)
    return 0.5*(1. - np.tanh(0.5*e/T))


def exact_density_matrix(H, T=0., occupations=None):
    """rho0 = f(H) by dense diagonalization, with f the Fermi function at
    the Fermi level zero and temperature T (the projector on the states
    below zero energy for T=0), and the gap around zero energy.

    occupations: None, or the temperaturetk.occupations.LoopOccupations of
    the mean-field loop of H at T, whose occupations replace f, so that a
    level the loop filled in part keeps its fraction at any T.

    Returns (rho0, gap, projector), projector telling whether every
    occupation is within 1e-12 of 0 or 1; rho0 is then built as the
    projector on the occupied states, as at T=0"""
    e, C = np.linalg.eigh(H.toarray())
    if occupations is not None: f = occupations.occupations(e)
    else: f = fermi_occupations(e, T)
    occ = f > 0.5 if occupations is not None else e < 0.
    if np.all(occ) or not np.any(occ):
        raise ValueError("time-dependent Hartree-Fock needs both occupied "
                "and empty states, but every state of this Hamiltonian is "
                "%s zero energy" % ("below" if np.all(occ) else "above"))
    gap = np.min(e[~occ]) - np.max(e[occ])
    projector = bool(np.all((f < 1e-12) | (f > 1. - 1e-12)))
    if T == 0. and occupations is None: projector = True # the step
    if projector: # the projector on the occupied states, as at T=0
        Co = C[:, occ]
        return Co@Co.conj().T, gap, projector
    return (C*f)@C.conj().T, gap, projector


def _exact_rho(tdhf, h, temperature=0., occupations=None, **kwargs):
    """rho0 by dense diagonalization, restricted to the pattern"""
    rho0, gap, projector = exact_density_matrix(tdhf.H, T=temperature,
            occupations=occupations)
    return tdhf.restrict(sp.csr_matrix(rho0)), gap, projector


def _kpm_rho(tdhf, h, npol=200, kpm_radius=None, temperature=0.,
        **kwargs):
    """rho0 on the pattern from the truncated Chebyshev density matrix of
    the KPM mean field, which never forms a dense matrix. Its Fermi
    function at temperature T is the one of the KPM mean-field loop. It
    counts as a projector at T up to 1e-6 of the hopping, and builds
    no occupations of the loop, which would diagonalize"""
    from ..kpmtk.densitymatrix_kpm import get_dm_kpm_sparse
    from ..multicell import energy_unit
    r, c = tdhf.pattern.nonzero()
    dm = get_dm_kpm_sparse(h, {(0, 0, 0): (r, c)}, nk=1, npol=npol,
            radius=kpm_radius, T=temperature)[(0, 0, 0)]
    return (tdhf.restrict(sp.csr_matrix(dm.T)), None, # dm is rho^T
            temperature <= 1e-6*energy_unit(h))


# the sources of the ground-state density matrix, rho=
_DENSITY = {"exact": _exact_rho, "kpm": _kpm_rho}


def get_density_names():
    """The accepted values of rho="""
    return list(_DENSITY)


def check_temperature(T):
    """The temperature T of rho0 as a float, refusing a negative one"""
    T = float(T)
    if not T >= 0.:
        raise ValueError("the temperature T of the density matrix must be "
                "zero or positive, got %r" % (T,))
    return T


def check_projection(project, projector, T, occupations=None):
    """Whether to apply the particle-hole projection. project=None, the
    default, projects when rho0 is a projector, every occupation 0 or 1
    to 1e-12, and project=True on a rho0 that is not one is refused.

    A thermal rho0, or one whose loop left a level partly filled, is not
    idempotent, and P X Q + Q X P with P = rho0 is then not a projection:
    in the eigenbasis of H it multiplies X_ab by f_a + f_b - 2 f_a f_b,
    which is not 0 or 1, so it changes the operator even with no
    truncation. The response space is spanned by |a><b| with f_a != f_b;
    the drive [B, rho0] lies in it and L keeps it invariant, so with no
    truncation project=False is exact. With a truncation, the
    measurements of future_development/method_combinations.md (candidate
    2, "Finite temperature and metals") say how far project=False goes"""
    if project is None: return bool(projector)
    if project and not projector:
        why = "a thermal one at T=%g is not" % T
        if occupations is not None and occupations.partial:
            why = ("this one is not, since the mean-field loop of h filled "
                    "the level at E=%.3e only in part" % occupations.e_cut)
        raise ValueError("the particle-hole projection P X Q + Q X P "
                "(project=True) needs an idempotent density matrix, and "
                + why + "; pass project=False")
    return bool(project)


class TruncatedTDHF():
    """The TDHF operator L of a mean-field Hamiltonian, acting on density
    matrices stored on the pairs within radius hops.

    h: a converged spinful mean-field Hamiltonian, 0D or a periodic
       supercell converged at the Gamma point only (nk=1), whose interaction
       is read as bsetk.interaction.interaction_channels reads it
    radius: the truncation in hops on the site graph of H, or None to keep
       every pair (the exact operator)
    project: apply the particle-hole projection P X Q + Q X P. None, the
       default, applies it when rho0 is a projector, every occupation 0
       or 1 to 1e-12, and True on a rho0 that is not one is refused, see
       check_projection
    rho: "exact" (dense diagonalization) or "kpm" (the truncated Chebyshev
       density matrix of kpmtk, with npol and kpm_radius)
    T: the temperature of rho0 = f(H), the Fermi function at the Fermi
       level zero. T=0 is the projector on the states below zero energy.
       It has to be the temperature h was converged at, or rho0 is not the
       density matrix of h and the Goldstone mode is lost, so T=None, the
       default, is that temperature (h.temperature), and T=0 for a
       Hamiltonian that does not come from a loop. With rho="exact" a loop
       that held a filling between two whole numbers of states keeps its
       occupations at any T (temperaturetk.occupations): its partly filled
       level holds the fraction, at T=0 too, and the operator then runs
       without the projection
    """
    def __init__(self, h, radius=None, project=None, rho="exact",
            npol=200, kpm_radius=None, T=None):
        from ..temperaturetk.defaults import mean_field_temperature
        self.temperature = check_temperature(mean_field_temperature(h, T,
                0.))
        from .. import check
        check.require_spin(h, "the real-space time-dependent Hartree-Fock")
        if h.has_eh:
            raise ValueError("the real-space time-dependent Hartree-Fock "
                    "is built for normal-state Hamiltonians, not for a "
                    "Nambu one (h.has_eh)")
        check.require_hermitian(h, "the real-space time-dependent "
                "Hartree-Fock")
        from ..scftk.loopmatrices import require_loop_state
        require_loop_state(h) # no term added after the loop
        self.H = gamma_hamiltonian(h)
        self.unit = scaled_energy(h, 1.) # of the default energies
        self.n = self.H.shape[0]
        self.nsites = len(h.geometry.r)
        self.positions = np.array(h.geometry.r)
        self.radius = radius
        self.pattern = pair_pattern(self.H, self.nsites, radius)
        self.indptr = self.pattern.indptr
        self.indices = self.pattern.indices
        rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        self.keys = rows.astype(np.int64)*self.n + self.indices
        self.size = len(self.keys)
        self.channels = []
        for W, R in interaction_channels(h, sparse=True):
            Rt = None if R is None else sp.kron(sp.identity(self.n//2),
                    sp.csr_matrix(R), format="csr")
            self.channels.append((_fold(W), Rt))
        from .. import keywords
        name = keywords.canonical(rho, get_density_names())
        if name not in _DENSITY:
            raise ValueError("rho must be one of %s, got %r"
                    % (", ".join(get_density_names()), rho))
        occupations = None # the occupations of the loop, see above
        if name == "exact":
            from ..temperaturetk.occupations import loop_occupations
            occupations = loop_occupations(h, self.temperature)
        self.occupations = occupations
        self.rho, self.gap, projector = _DENSITY[name](self, h, npol=npol,
                kpm_radius=kpm_radius, temperature=self.temperature,
                occupations=occupations)
        self.project = check_projection(project, projector,
                self.temperature, occupations)
        self.Q = (sp.identity(self.n, dtype=np.complex128, format="csr")
                - self.rho).tocsr()
        # P and P^T as values on the pattern, for the projection kernel
        self._ptr = self.indptr.astype(np.int64)
        self._ind = self.indices.astype(np.int64)
        self._p = self.vector(self.rho)
        self._pt = self.vector(self.rho.T)
        self.scale = None

    # vectors on the pattern <-> sparse matrices
    def matrix(self, x):
        """The sparse matrix of the values x on the pattern"""
        return sp.csr_matrix((x, self.indices, self.indptr),
                shape=(self.n, self.n))

    def vector(self, Y):
        """The values of the matrix Y on the pattern, dropping the rest"""
        Y = sp.coo_matrix(Y)
        keys = Y.row.astype(np.int64)*self.n + Y.col
        pos = np.searchsorted(self.keys, keys)
        pos[pos == self.size] = 0
        ok = self.keys[pos] == keys
        out = np.zeros(self.size, dtype=np.complex128)
        np.add.at(out, pos[ok], Y.data[ok])
        return out

    def restrict(self, Y):
        """Y with every entry outside the pattern dropped"""
        return self.matrix(self.vector(Y))

    # the operator
    def mean_field(self, X):
        """V[X], the Hartree-Fock mean field of a density matrix X (linear,
        not only for a Hermitian X)"""
        out = sp.csr_matrix((self.n, self.n), dtype=np.complex128)
        for W, R in self.channels:
            Xc = X if R is None else R@X@R.conj().T
            Vc = sp.diags(W@Xc.diagonal()) - W.multiply(Xc)
            if R is not None: Vc = R.conj().T@Vc@R
            out = out + Vc
        return out.tocsr()

    def project_vector(self, x):
        """The particle-hole part P X Q + Q X P of the X on the pattern
        whose values are x, on the pattern"""
        if not self.project: return x
        return _particle_hole(self._ptr, self._ind, np.ascontiguousarray(x,
                dtype=np.complex128), self._p, self._pt, self.n)

    def annihilate(self, X):
        """The particle-hole part P X Q + Q X P of the pattern part of X"""
        if not self.project: return X
        return self.matrix(self.project_vector(self.vector(X)))

    def apply_matrix(self, X):
        return self.matrix(self.apply(self.vector(X)))

    def apply(self, x):
        """L on a vector of values on the pattern"""
        X = self.matrix(self.project_vector(x))
        V = self.mean_field(X)
        Y = self.H@X - X@self.H + V@self.rho - self.rho@V
        return self.project_vector(self.vector(Y))

    def dense(self):
        """The operator as a dense matrix on the pattern, for small systems"""
        out = np.zeros((self.size, self.size), dtype=np.complex128)
        for k in range(self.size):
            x = np.zeros(self.size, dtype=np.complex128); x[k] = 1.
            out[:, k] = self.apply(x)
        return out

    # observables
    def drive(self, B):
        """The vector f([B, rho0]) a one-body probe B drives"""
        B = sp.csr_matrix(B, dtype=np.complex128)
        return self.vector(self.annihilate(self.restrict(
                B@self.rho - self.rho@B)))

    def probe(self, A):
        """The vector a with Tr[A X] = a.x for X on the pattern"""
        return self.vector(sp.csr_matrix(A, dtype=np.complex128).T)

    def spin_generators(self):
        """The total Sx, Sy, Sz, in the convention 2i up, 2i+1 down"""
        ns = self.n//2
        sx = np.array([[0., 1.], [1., 0.]], dtype=np.complex128)
        sy = np.array([[0., -1j], [1j, 0.]], dtype=np.complex128)
        sz = np.array([[1., 0.], [0., -1.]], dtype=np.complex128)
        return [sp.kron(sp.identity(ns), s/2., format="csr")
                for s in (sx, sy, sz)]

    def goldstone_residual(self, relative=True):
        """max over the spin generators G of ||L[X_G]|| / ||X_G||, with
        X_G = f([G, rho0]) the uniform rotation of the state. Zero for the
        exact operator of a magnetic mean field without spin-orbit coupling,
        up to the convergence of the SCF; relative=True divides by the
        bandwidth of H"""
        res = []
        for G in self.spin_generators():
            x = self.drive(G)
            nx = np.linalg.norm(x)
            if nx < 1e-8*np.sqrt(self.n): continue # G leaves the state alone
            res.append(np.linalg.norm(self.apply(x))/nx)
        if not res:
            raise ValueError("no spin rotation changes this state, so "
                    "there is no Goldstone mode to measure; check that the "
                    "mean field is magnetic")
        out = max(res)
        if relative: out = out/self.bandwidth()
        return out

    def bandwidth(self):
        import scipy.sparse.linalg as sla
        if self.n < 400:
            e = np.linalg.eigvalsh(self.H.toarray())
            return e[-1] - e[0]
        emax = sla.eigsh(self.H, k=1, which="LA", return_eigenvectors=False)
        emin = sla.eigsh(self.H, k=1, which="SA", return_eigenvectors=False)
        return float(emax[0] - emin[0])

    def spectral_radius(self):
        """The largest |w| of L, by Arnoldi, with a 10 percent margin"""
        import scipy.sparse.linalg as sla
        op = sla.LinearOperator((self.size, self.size), matvec=self.apply,
                dtype=np.complex128)
        w = sla.eigs(op, k=2, which="LM", tol=1e-4,
                return_eigenvectors=False, ncv=min(self.size-1, 30))
        return 1.1*float(np.max(np.abs(w)))

    def response(self, A, B, energies, delta=None, scale=None,
            growth=1e3):
        """chi_AB(w) = Tr[A (w + i delta - L)^-1 f([B, rho0])] at every w
        of energies, by a Chebyshev expansion of L at complex energy.
        delta is the broadening, by default 0.05 times the largest hopping.

        scale bounds the spectrum of L (found by Arnoldi if None). The
        recursion raises if the norm of its vectors exceeds growth times
        the norm of the drive: for a diagonalizable L with a real spectrum
        inside the scale it stays bounded, so a growth means a complex
        frequency or a scale too small"""
        if delta is None: delta = 0.05*self.unit
        if delta <= 0.:
            raise ValueError("the broadening delta must be positive, got %r"
                    % (delta,))
        if scale is None:
            if self.scale is None: self.scale = self.spectral_radius()
            scale = self.scale
        zs = np.asarray(energies, dtype=np.complex128) + 1j*delta
        r, q = chebyshev._coefficients(zs, 0., scale)
        N = chebyshev.number_of_moments(zs, 0., scale)
        b, a = self.drive(B), self.probe(A)
        nb = np.linalg.norm(b)
        mus = np.zeros(N, dtype=np.complex128)
        vm, v = b, self.apply(b)/scale
        mus[0], mus[1] = a@vm, a@v
        for n in range(2, N):
            vp = 2.*self.apply(v)/scale - vm
            vm, v = v, vp
            mus[n] = a@v
            if np.linalg.norm(v) > growth*nb:
                raise ValueError("the Chebyshev recursion of the TDHF "
                        "operator grows (|T_%d(L) b| = %.1e |b|): its "
                        "spectrum is complex or wider than the scale %g. "
                        "Increase the radius, or at T=0 keep the "
                        "projection (project=True)"
                        % (n, np.linalg.norm(v)/nb, scale))
        g = chebyshev._series(r, q, np.arange(N))
        return (g.T@mus)/scale

    def spin_response(self, q=(0., 0., 0.), energies=None, delta=None,
            **kwargs):
        """The transverse spin response chi_{S^- S^+}(q, w), with
        S^+(q) = sum_i exp(i q.r_i) S^+_i, q in Cartesian units of the
        geometry, and S^-(-q) measured. By default there are 300 energies
        from 0 to 3 times the largest hopping, and delta is the one of
        response"""
        if energies is None: energies = np.linspace(0., 3., 300)*self.unit
        ph = np.exp(1j*self.positions@np.array(q, dtype=float))
        ns = self.n//2
        up = 2*np.arange(ns); dn = up + 1
        Sp = sp.csr_matrix((ph, (up, dn)), shape=(self.n, self.n))
        Sm = sp.csr_matrix((np.conj(ph), (dn, up)), shape=(self.n, self.n))
        return self.response(Sm, Sp, energies, delta=delta, **kwargs)
