"""Dynamical spin susceptibility of the local moments of a Kondo lattice
mean field, with the residual interaction of the fractionalized
quasiparticles in the random phase approximation.

Chen, Stoudenmire, Komijani and Coleman, arXiv:2302.09701, compare the spin
susceptibility of the moments of the Kondo chain (their Eq. eqchi_S),

    chi_S(q,w) = sum_nm int_0^inf dt e^{i[(w+i eta)t - q(n-m)]}
                 (-i) <[S^-_n(t), S^+_m(0)]> ,

computed with matrix product states, with the one of the auxiliary fermion
mean field. There the moment is S_j = f^dag_j sigma f_j / 2, and the
susceptibility is the convolution of two f propagators (their appendix
"Spin-susceptibility within mean-field theory"): a spin flip of the moment
is a particle and a hole of the hybridized bands, each with its weight on
the f orbital. For the chain at half filling, with the two bands
E_-(k) < 0 < E_+(k) and the weight sin^2(alpha_k) of the f orbital in the
upper one, it is in the convention of moment_spinchi

    chi(q,w) = 1/N sum_k cos^2(alpha_k)
               [ sin^2(alpha_{k-q})/(w - (E_+(k-q) - E_-(k)))
                 - sin^2(alpha_{k+q})/(w + (E_+(k+q) - E_-(k))) ] ,

a continuum that starts at the indirect gap for q=pi and at the direct gap
2V for q=0. Here it is computed for any Kondo lattice Hamiltonian as the
bubble of chitk.localspinchi, restricted to the spin operators of the f
sites, so that a spin splitting, a supercell or a hopping between the
moments are all included, in any dimensionality: 0D (a finite cluster,
where there is no momentum and q is ignored), 1D, 2D or 3D. With several
moments per unit cell the response and the residual interaction are
matrices between them, chi_RPA = chi (1 - U' chi)^-1.

The q of moment_spinchi is minus the q of the definition above, as in the
other spin responses of this library: chi(q) holds the excitations of
momentum -q, and U' is evaluated at the q of the call. The two differ only
when E(k) is not E(-k), or for a U'(q) that is not even.

The mean field leaves out the interaction between the quasiparticles. The
paper puts it back as a residual interaction U'(q) in the random phase
approximation (its section "Strong coupling and mean-field perspective"),

    chi_RPA(q,w) = 1/(1/chi(q,w) - U'(q)) ,

and finds that a constant U' < 0 gives the magnon below the continuum that
the matrix product states show at strong coupling (U' = -2t for J' = 2t),
and that a U'(q) that vanishes at small q is needed at weak coupling
(U' = -0.75t sin(q/2) for J' = 0.9t). U' is a parameter of the comparison,
not a result of the mean field. Since chi^{+-} is twice chi^{zz} in a state
with spin rotation symmetry, this is the dressing of the interaction
U'(q) S_q.S_-q, an exchange between the moments of 2U' in the form
(1/2) sum W_ij S_i.S_j. It is applied here in that rotationally invariant
form to the three spin components, so that it is defined in a Zeeman field
too.

Sign convention, the one of the spin responses of this library: the real
part of the static response is negative, and the spectral weight at
positive frequency is +Im chi/pi."""
import numpy as np

from ..chitk import localspinchi
from ..temperaturetk.defaults import mean_field_temperature
from . import pairs as pairstk


def _residual_at_q(U, q, nf):
    """The residual interaction at q as an nf x nf matrix between the
    moments of the cell"""
    if callable(U): U = U(np.array(q, dtype=np.float64))
    U = np.asarray(U, dtype=np.complex128)
    if U.ndim == 0: return U*np.identity(nf, dtype=np.complex128)
    if U.shape != (nf, nf):
        raise ValueError("the residual interaction U must be a number or a "
                "matrix between the %d moments of the unit cell, or a "
                "function of q that returns one of them; got an array of "
                "shape %s" % (nf, U.shape))
    return U


def moment_spinchi(h, q=None, energies=None, U=None,
        nk=60, delta=None, T=None, hybridization_scale=1.0):
    """Transverse spin susceptibility of the local moments of a Kondo
    lattice mean field, the response in which S^+ creates the excitation
    (arXiv:2302.09701, see the module docstring). Between the moments i
    and j of the unit cell the bare one is

        chi_ij(q,w) = 1/Nk sum_k sum_mn (f_m - f_n)
            <m,k|S^+_i|n,k+q> <n,k+q|S^-_j|m,k> / (e_m - e_n - w + i delta) ,

    with m a state at k and n a state at k+q: S^+ acts on the moment of
    the first index and S^- on the one of the second.

    h: Hamiltonian of a Kondo lattice mean field, the one returned by
        KondoLatticeHamiltonian.get_mean_field_hamiltonian (spinful).
    q: momentum in units of the reciprocal lattice vectors. None is the
        local response, the average over the q of the k-mesh, whose cost
        grows as the square of the number of k-points (every pair of a k
        and a q of the mesh is contracted at every energy). A finite (0D)
        system has no momentum and gives the same response for any q.
    energies: frequencies, by default 200 from 0 to 4 times the largest
        hopping of the conduction electrons.
    U: residual interaction U'(q) of the paper, dressed in the random phase
        approximation as the exchange 2U between the spin components of
        the moments, which is 1/(1/chi - U) for one moment per cell with
        spin rotation symmetry. It is meaningful while 1 - U chi(q,0) > 0;
        at zero the mean field is unstable to magnetic order at q. The call
        raises when an eigenvalue of 1 - U chi(q,0), with the isothermal
        static response, is not positive at a q of the response. The three
        spin components are checked, chi^{+-} and 2 chi^zz, which differ in
        a Zeeman field.
        A number, a matrix between the moments of the unit cell, or a
        function of q (the three reduced coordinates) that returns one of
        them. None, the default, is the bare mean-field response.
    nk: k-mesh of the bubble for each periodic direction.
    delta: broadening of the frequency, by default 0.05 times the largest
        hopping of the conduction electrons. Pairs of states closer than about
        delta lose their part of the static response, so for a metal the
        response at zero frequency needs delta well below T: for a chain
        with T=0.02 and q=0.1, delta=0.05 gives a quarter of it. An
        insulator with a gap well above delta does not need it.
    T: temperature of the occupations. When not given it is the
        temperature the loop of h was converged at (h.temperature,
        temperaturetk.defaults.mean_field_temperature), since the
        response is the one of the state of that loop, and delta for a
        Hamiltonian from a loop at T=0 or from no loop.
    hybridization_scale: factor that multiplies the hybridization V of the
        mean field before the response is computed, 1.5 in the comparison
        of the single-particle bands of the paper.

    Returns (energies, chi), with chi of shape (number of energies, number
    of moments, number of moments), in the sign convention of the spin
    responses of this library: the static response is negative and the
    spectral weight at positive frequency is +Im chi/pi."""
    what = "the spin susceptibility of the local moments"
    pairs = pairstk.get_pairs(h, what)
    T = mean_field_temperature(h, T, None) # None: T=delta downstream
    if delta is None: delta = pairstk.scaled_energy(h, pairs, 0.05)
    if energies is None:
        energies = pairstk.scaled_energy(h, pairs, np.linspace(0.0, 4.0, 200))
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    if delta <= 0.0:
        raise ValueError("delta must be positive, the broadening of the "
                "frequency; got "+str(delta))
    h = pairstk.scale_hybridization(h, hybridization_scale, pairs)
    fsites = [fi for (ci, fi) in pairs]
    if U is None: # the bare response needs the matrix elements of S^+ alone
        return localspinchi.bare_raising_chi(h, q=q, energies=energies,
                nk=nk, delta=delta, T=T, sites=fsites)
    nf = len(fsites)
    check_rpa_stability(h, U, q, nk, delta if T is None else T, fsites)
    args = dict(energies=energies, nk=nk, delta=delta, T=T, sites=fsites)
    def at_q(raising):
        f = localspinchi.bare_raising_chi if raising else \
                localspinchi.bare_spin_chi
        return f(h, q=q, **args)[1]
    def on_mesh(raising):
        f = localspinchi.bare_raising_chi_on_mesh if raising else \
                localspinchi.bare_spin_chi_on_mesh
        return f(h, **args)
    return energies, rpa_response(h, U, q, nf, at_q, on_mesh)


def rpa_response(h, U, q, nf, at_q, on_mesh):
    """The transverse response of nf moments dressed with the residual
    interaction U, see moment_spinchi, from the bare response of h.
    at_q(raising) returns the bare one at q and on_mesh(raising) yields
    (q, bare response) for every q of the mesh, for q=None, the local
    response. With raising=True it is the block chi^{+-}, one nf x nf
    matrix per energy, and with raising=False the one of (Sx,Sy,Sz)."""
    # when S_z is conserved chi^{+-} is a block of the response on its
    # own, and the exchange 2U between the spin components dresses it as U
    raising = localspinchi.raising_channel_closes(h)
    def dress(chi, qi):
        if raising: return localspinchi._dyson(chi, _residual_at_q(U, qi, nf))
        return _moment_response(chi, qi, U, nf)
    if q is not None: return dress(at_q(raising), q)
    out, nq = 0., 0 # the local response, every q dressed on its own
    for qi, chi in on_mesh(raising):
        out = out + dress(chi, qi)
        nq += 1
    return out/nq


def _moment_response(chi, q, U, nf):
    """The transverse response of the moments at one q from the bare
    response chi of their spin operators dressed with the residual
    interaction U, see moment_spinchi"""
    # U S_q.S_-q is the exchange 2U between the spin components
    W = np.kron(np.identity(3), 2.*_residual_at_q(U, q, nf))
    # S^+ = Sx + i Sy on the first index, S^- = Sx - i Sy on the second:
    # in the pair sum of this library the operator of the first index takes
    # the occupied state to the empty one, so S^+ is the one that excites
    return localspinchi._raising_part(localspinchi._dyson(chi, W))


def check_rpa_stability(h, U, q, nk, T, fsites):
    """Raise if 1 - W chi(q, 0) has an eigenvalue with a real part that is
    not positive at a q of the response: the mean field is unstable to
    magnetic order there. chi is the isothermal static response (the bubble
    at delta=0) of (Sx,Sy,Sz) of the moments, and W the exchange 2U between
    the same components. The three are checked also when S_z is conserved
    and only chi^{+-} is dressed, since in a field along z the longitudinal
    channel can be the first one to order"""
    args = dict(energies=[0.0], nk=nk, delta=0.0, T=T, sites=fsites)
    if q is not None or h.dimensionality == 0:
        q0 = np.zeros(3) if q is None else np.array(q, dtype=float)
        bubbles = [(q0, localspinchi.bare_spin_chi(h, q=q0, **args)[1])]
    else: bubbles = localspinchi.bare_spin_chi_on_mesh(h, **args)
    for qi, chi in bubbles:
        W = np.kron(np.identity(3), 2.*_residual_at_q(U, qi, len(fsites)))
        ev = np.linalg.eigvals(np.identity(len(W)) - W@chi[0])
        if np.min(ev.real) <= 0.0:
            raise ValueError("the residual interaction U makes the mean "
                    "field unstable: 1 - U chi(q, 0) has the eigenvalue "
                    "%.4g at q = %s, so the RPA response is not the one of "
                    "this state; use a smaller |U|" % (np.min(ev.real),
                    np.round(qi, 6).tolist()))
