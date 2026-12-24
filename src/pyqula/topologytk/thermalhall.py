"""The thermal Hall conductivity of bosonic bands from their Berry fluxes.

Matsumoto and Murakami (arXiv:1106.1987, Eq. kappaxy) give the thermal
Hall conductivity of free bosons in two dimensions as

  kappa_xy = -(k_B^2 T / hbar V) sum_n sum_k c_2(rho_n(k)) Omega_n(k),

with Omega_n = i <d_x u_n| x |d_y u_n>_z = d_x A_y - d_y A_x the Berry
curvature of the band n, A = i <u|grad u>, rho the Bose function at zero
chemical potential and

  c_2(rho) = int_0^rho ln^2(1 + 1/t) dt
           = (1+rho) (ln((1+rho)/rho))^2 - (ln rho)^2 - 2 Li_2(-rho).

Their Eq. kappaxy writes it as (2 k_B^2 T/hbar V) sum c_2 Im<d_x u|d_y u>,
the same thing, since Omega = -2 Im<d_x u|d_y u>. For a bosonic
Bogoliubov problem the sum runs over the bands of positive energy and the
curvature is the one of the metric sigma_3 (Shindou et al.,
arXiv:1204.3349, Eqs. Ch3 and Ch4): A_j = i Tr[Gamma_j sigma_3 T^dag
sigma_3 d_k T], with T the paraunitary matrix.

Units here are k_B = hbar = 1 and kappa_xy is per unit area of the layer,
so V = N A_cell and sum_k / V = int d^2k / (2 pi)^2. The flux of a
plaquette of the mesh is Omega times its area in k-space, so

  kappa_xy / T = -(1 / 4 pi^2) sum_n sum_plaquettes c_2(rho_n) flux_n,

which does not depend on the area of the cell: kappa_xy of one layer is
a two-dimensional thermal conductance, in units of k_B^2 T/hbar, so
kappa_xy/T is a pure number in units k_B = hbar = 1. The flux is the one of topologytk/plaquette.py, whose sign is
the one of h.get_chern(), taken in the orientation of the reduced
coordinates (q1, q2); when the lattice vectors a1, a2 are left-handed the
cartesian orientation is the opposite one, and kappa_xy takes the sign of
the cell, orientation(g), so that it does not depend on the choice of the
cell.

McClarty et al. (arXiv:1802.04283, Eq. kappa of their supplement) write
kappa^xy = (1/beta) sum_n int d^2k c_2(rho_n) F^xy_n / i, with their F =
i Omega (checked numerically on their two-band model: their Eq. SFddd is
i Omega of the two-band Hamiltonian d_0 + d.sigma/2). So their quantity is
-(2 pi)^2 times the kappa_xy of Matsumoto and Murakami; the sign is the one
of the derivation of 1106.1987, and the factor is the measure of the
integral. Their Eq. kappaxydiff drops the factor 1/2 of Eq. SFddd; the
tests use the two-band model built from their d and d_0 directly.

Limits, both measured in the tests: c_2 -> pi^2/3 as T -> infinity, so a
band with Chern number C contributes -(pi/6) C to kappa_xy/T there; the
sum of the Chern numbers of the positive bands of a bosonic Bogoliubov
problem vanishes, so kappa_xy/T falls as 1/T and kappa_xy saturates at
(1/4 pi^2) sum_n sum_p E_n flux_n, from c_2 = pi^2/3 - E/T + O(1/T^2)."""

import numpy as np
from scipy.special import spence


def c2(x):
    """c_2(rho) of Matsumoto and Murakami at rho = 1/(e^x - 1), as a
    function of x = E/T > 0. It is written in x, with ln((1+rho)/rho) = x
    and ln(rho) = -(x + ln(1-e^-x)), so that the two terms of order x^2 do
    not cancel at low temperature: c_2 = rho x^2 - 2 x L - L^2 - 2 Li_2(-rho)
    with L = ln(1-e^-x), every term small for a large x. c_2(0) = pi^2/3,
    and c_2 decays as x^2 e^-x."""
    x = np.array(x, dtype=np.float64)
    out = np.full(x.shape, np.pi**2/3.)
    big = x > 1e-12
    xb = x[big]
    em = np.exp(-xb)
    rho = em/(-np.expm1(-xb)) # 1/(e^x - 1)
    L = np.log1p(-em)
    li2 = spence(1. + rho) # Li_2(z) = spence(1 - z)
    # spence(1 + rho) loses rho once 1 + rho rounds to 1 (a relative
    # error of 2/x^2 at x = 60), so a small rho takes the series
    small = rho < 0.5
    rs = rho[small]
    k = np.arange(1, 60)
    li2[small] = np.sum((-rs[:, None])**k[None, :]/k[None, :]**2, axis=1)
    out[big] = rho*xb**2 - 2.*xb*L - L**2 - 2.*li2
    return out


def orientation(g):
    """+1 when the lattice vectors a1, a2 of the geometry g are
    right-handed in the xy plane, -1 otherwise"""
    if g.dimensionality != 2:
        raise NotImplementedError("the thermal Hall conductivity of the "
            "magnons is built for two-dimensional systems, got "
            "dimensionality %d"%g.dimensionality)
    a1, a2 = np.array(g.a1, dtype=np.float64), np.array(g.a2,
            dtype=np.float64)
    z = a1[0]*a2[1] - a1[1]*a2[0]
    if abs(z) < 1e-12:
        raise ValueError("the lattice vectors a1 and a2 are parallel, so the "
            "cell has no orientation in the plane")
    return 1. if z > 0. else -1.


def plaquette_weights(energies, T):
    """c_2 at each plaquette of the mesh, the mean of its four corners, as
    an (nT, nq, nq) array, from the energies at the points of the mesh
    (nq, nq) and the temperatures T (nT,)"""
    e = np.array(energies, dtype=np.float64)
    T = np.array(T, dtype=np.float64).reshape(-1)
    out = np.zeros((len(T),)+e.shape)
    for it, t in enumerate(T):
        w = c2(e/t)
        out[it] = (w + np.roll(w, -1, axis=0) + np.roll(w, -1, axis=1)
                   + np.roll(np.roll(w, -1, axis=0), -1, axis=1))/4.
    return out


def check_temperatures(T):
    """The temperatures as a 1d array of positive numbers"""
    T = np.array(T, dtype=np.float64).reshape(-1)
    if len(T) == 0 or np.any(~np.isfinite(T)) or np.any(T <= 0.):
        raise ValueError("the temperatures T must be positive numbers, got "
                +str(T))
    return T


def kappa_from_fluxes(fluxes, energies, T, sign=1.):
    """kappa_xy at each temperature of T, from the Berry fluxes of each
    band on the plaquettes of an nq x nq mesh, fluxes (nb, nq, nq), and
    the energies of each band at the points of the mesh (nb, nq, nq), as
    the module docstring writes it. sign is the orientation of the cell"""
    T = check_temperatures(T)
    f = np.array(fluxes, dtype=np.float64)
    e = np.array(energies, dtype=np.float64)
    if f.shape != e.shape:
        raise ValueError("the fluxes and the energies must have the same "
            "shape (bands, nq, nq), got %s and %s"%(str(f.shape),
            str(e.shape)))
    if np.min(e) <= 0.:
        raise ValueError("the thermal Hall conductivity of bosons needs "
            "positive energies, got a lowest energy of %g"%(np.min(e),))
    out = np.zeros(len(T))
    for n in range(f.shape[0]):
        w = plaquette_weights(e[n], T)
        out += np.sum(w*f[n][None, :, :], axis=(1, 2))
    return -sign*T*out/(4.*np.pi**2)


def kappa_from_curvature(curvature, energies, T, sign=1.):
    """kappa_xy from the Berry curvature Omega_{q1 q2} of each band at the
    points of an nq x nq mesh of reduced coordinates, (nb, nq, nq), with
    the flux of the cell of a point, Omega/nq^2, in place of the plaquette
    flux; the weight is c_2 at the point"""
    T = check_temperatures(T)
    b = np.array(curvature, dtype=np.float64)
    e = np.array(energies, dtype=np.float64)
    nq = b.shape[1]
    out = np.zeros(len(T))
    for it, t in enumerate(T):
        out[it] = np.sum(c2(e/t)*b)/nq**2
    return -sign*T*out/(4.*np.pi**2)
