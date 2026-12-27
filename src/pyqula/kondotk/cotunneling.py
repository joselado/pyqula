"""Cotunneling dI/dV of the Kondo lattice mean field (STM spectrum).

A tip above the Kondo pair (c_j, f_j) tunnels into the conduction electron
with amplitude t_c and, through a spin flip of the local moment, into the
composite f fermion with amplitude t_f. Following Maltseva, Dzero and
Coleman, arXiv:0910.1138 (Eq. 2-2 and Eq. 4), the tunneling operator of the
large-N mean field is

    psi_j,s = t_c c_j,s + t_f f_j,s ,

and at weak tunneling the current gives (Eq. Current of the same paper,
and Eq. dIdV of Figgins and Morr, arXiv:1001.4530)

    dI/dV(eV) = sum_s int dw (-df/dw)(w - eV) rho_psi,s(w) ,
    rho_psi = t_c^2 N_cc + t_f^2 N_ff + 2 t_c t_f N_cf ,

with N_cf = -Im G_cf / pi, in units of 2 pi e^2 rho_tip / hbar. The three
terms are the conduction part, the f part and the interference of the two
paths. For a uniform lattice the three Green functions of the mean field
add up to

    G_psi(k,w) = (t_c + t_f V/(w - lam))^2 / (w - eps_k - V^2/(w - lam))
                 + t_f^2/(w - lam) .

The first term is Eq. GpsiKL of 0910.1138 as printed. The second one is
the bare f level: it cancels the pole of the first term at w = lam, so
that there is no state inside the hybridization gap. Summed over a flat
band it is the last term of Eq. GpsiKLsummed of that paper, 2D/(w - lam)
in units of t_c^2 rho, times t_f^2, a factor the printed equation leaves
out.

Here the spectral function is built from the eigenstates of the converged
mean-field Hamiltonian, one diagonalization per k-point and local
projections on the two orbitals of each Kondo pair, so that no matrix is
inverted per energy and a cell of a few hundred Kondo pairs is affordable.
Energies are measured from the chemical potential of the self-consistent
loop (the loop shifts the Fermi energy to zero)."""
import numpy as np

from .. import algebra
from ..kpointstk import kmesh as kmeshtk
from . import pairs as pairstk
from .thermal import thermal_lorentzian


def _get_pairs_and_check(h):
    """Return the Kondo pairs of h, or raise if h is not a Kondo lattice"""
    return pairstk.get_pairs(h, "the cotunneling dI/dV")


_select_sites = pairstk.select_sites


def _tf_per_site(tf, J, h, sites):
    """Amplitude of the f fermion in the tunneling operator, per site.

    With J=None, tf is the amplitude itself (the convention of Figgins and
    Morr). With J given, tf is the bare amplitude t_f of Maltseva et al., the
    amplitude of the spin-flip operator (sigma.S)c in psi, and J is the
    Coqblin-Schrieffer coupling of the self-consistent loop. The exchange of
    the loop is H_I = (J/2) S.(c^dag sigma c), so J/2 is the Heisenberg
    coupling J' of the paper, and [c, H_I] = (J/2) (sigma.S)c. In the mean
    field [c, H_I] is conj(V) f (V_j enters the Hamiltonian as
    V_j f^dag c + h.c.), so (sigma.S)c is 2 conj(V)/J f and the amplitude
    into the f fermion is 2 tf conj(V_j)/J. For the onsite model
    (sigma.S)c is (3/2) F, with F the composite fermion of
    compositespectrum.composite_amplitude, so this amplitude is 3/2 tf
    times its one. With bonds to other sites the two differ: the composite
    fermion there belongs to the conduction site and holds every moment
    coupled to it, while the tip here is above one moment.

    The tip is above one site, so V_j and J are those of the onsite bond of
    the moment, read from the Hamiltonian (pairs.pair_hybridization) and
    from J (a number, or the function J(rc, rm) of the loop at rc = rm),
    also when the moment is coupled to other sites. For a mean field with
    a form factor they are the field and the coupling of the channel of
    the moment (pairs.pair_hybridization), and the spin-flip operator is
    (sigma.S) psi with psi the conduction orbital of the channel."""
    tfs = np.full(len(sites), tf, dtype=np.complex128)
    if J is None: return tfs
    if not callable(J) and J == 0.0:
        raise ValueError("J=0 makes the amplitude 2*tf*conj(V)/J undefined; "
                "pass the Coqblin-Schrieffer coupling used in the "
                "self-consistent loop")
    pairs = pairstk.get_pairs(h, "the cotunneling dI/dV")
    Jm = pairstk.onsite_coupling(J, h, pairs, sites)
    pairstk.require_onsite_coupling(Jm, "the cotunneling dI/dV", sites)
    V = pairstk.pair_hybridization(h, pairs)[sites]
    return 2.*tfs*np.conjugate(V)/Jm


def cotunneling_didv(h, energies=None, tc=1.0, tf=1.0, J=None, nk=None,
        delta=None, T=None, site=None, ne=400, emax=None, return_parts=False):
    """Cotunneling differential conductance dI/dV of a Kondo lattice mean
    field, resolved by Kondo pair.

    The tip tunnels into psi = tc*c + tf*f at the site under it (see the
    module docstring), so that

        dI/dV = tc^2 N_cc + |tf|^2 N_ff + 2 Re(tc conj(tf) N_cf)

    summed over the two spin components, in units of 2 pi e^2 rho_tip/hbar.
    The energy is measured from the chemical potential of the self-consistent
    loop, and positive energies are tunneling into empty states.

    h: converged Hamiltonian from KondoLatticeHamiltonian.
        get_mean_field_hamiltonian (dense, spinful).
    energies: array of energies. Default: ne points from -emax to emax,
        with emax given or 1.2 times the largest |eigenvalue| at the first
        k-point plus 10*delta.
    tc: amplitude of the direct tunneling into the conduction electron.
    tf: amplitude into the f fermion. With J=None it is the amplitude of the
        f fermion in psi (Figgins and Morr, t_f). With J given it is the
        bare amplitude of Maltseva et al., the amplitude of (sigma.S)c, and
        the f amplitude is 2*tf*conj(V_j)/J, with V_j the converged
        hybridization of the site and J the Coqblin-Schrieffer coupling of
        the self-consistent loop, twice the Heisenberg coupling of the paper.
        With a coupling to other sites, pass the same function J(rc, rm) as
        to the loop: V_j and J are then those of the onsite bond.
    nk: k-mesh for each periodic direction (ignored for a finite system).
        Default: the mesh the self-consistent loop of h was converged on
        (h.nk), and 20 for a Hamiltonian that does not come from a loop.
        Another nk is read as given, a finer mesh for a smoother spectrum,
        since dI/dV is a density of states of the converged H(k).
    delta: Lorentzian broadening of the levels, in the units of h. Default:
        0.01 times the largest hopping of the conduction electrons.
    T: temperature of the thermal broadening, with kB=1. Each level is the
        Lorentzian averaged with -df/dw in closed form
        (thermal.thermal_lorentzian), so dI/dV at one energy does not depend
        on the other energies of the array.
        Default: the temperature of the self-consistent loop of h
        (h.temperature, temperaturetk.defaults.mean_field_temperature), and
        0 for a Hamiltonian that does not come from a loop.
    site: Kondo pair index, or list of them. Default: every pair.
    return_parts: if True, also return a dictionary with the conduction part
        "cc", the f part "ff" and the interference part "cf", each already
        multiplied by its amplitudes, whose sum is dI/dV.

    Returns (energies, dIdV) with dIdV of shape (number of pairs selected,
    number of energies), or one array when site is a single index, plus the
    dictionary of parts (same shape) when return_parts=True. One
    diagonalization per k-point is done, of the block of one spin when the
    Hamiltonian is the same for the two spins and does not mix them."""
    from ..temperaturetk.defaults import mean_field_temperature
    pairs = _get_pairs_and_check(h)
    sites = _select_sites(site, len(pairs))
    T = mean_field_temperature(h, T, 0.0) # the temperature of the loop
    if nk is None: # the mesh of the loop, a finer one only if asked for
        nk = getattr(h, "nk", None)
        if nk is None: nk = 20
    if delta is None: delta = pairstk.scaled_energy(h, pairs, 1e-2)
    if delta <= 0.0:
        raise ValueError("delta must be positive, the broadening of the "
                "levels; got "+str(delta))
    if T < 0.0:
        raise ValueError("T must not be negative; got "+str(T))
    tfs = _tf_per_site(tf, J, h, sites)
    ci = np.array([pairs[s][0] for s in sites])
    fi = np.array([pairs[s][1] for s in sites])
    hkgen = h.get_hk_gen()
    ks = kmeshtk.kmesh(h.dimensionality, nk=nk)
    nsel = len(sites)
    degenerate = pairstk.is_spin_degenerate(h) # one spin block is enough
    spectra = None # cc, ff, cf (complex)
    for k in ks:
        # weights of every eigenstate on c and f of each pair, over spin,
        # from one diagonalization
        es, wcc, wff, wcf = pairstk.pair_weights(
                np.asarray(algebra.todense(hkgen(k))), ci, fi, degenerate)
        if spectra is None:
            energies = _energies(energies, es, delta, ne, emax)
            spectra = np.zeros((3, nsel, len(energies)), dtype=np.complex128)
        lor = thermal_lorentzian(energies[:, None]-es[None, :], delta, T)
        spectra[0] += wcc@lor.T
        spectra[1] += wff@lor.T
        spectra[2] += wcf@lor.T
    spectra /= len(ks)
    cc = tc**2*spectra[0].real
    ff = np.abs(tfs)[:, None]**2*spectra[1].real
    cf = 2*(tc*np.conjugate(tfs)[:, None]*spectra[2]).real
    didv = cc+ff+cf
    if site is not None and np.ndim(site) == 0: # one pair, one array
        didv, cc, ff, cf = didv[0], cc[0], ff[0], cf[0]
    if return_parts:
        return energies, didv, {"cc": cc, "ff": ff, "cf": cf}
    return energies, didv


def _energies(energies, es, delta, ne, emax):
    """The energies of the spectrum: the given ones, or a grid that covers
    the bands"""
    if energies is not None: return np.array(energies, dtype=float)
    if emax is None: emax = 1.2*np.max(np.abs(es))+10*delta
    return np.linspace(-emax, emax, ne)
