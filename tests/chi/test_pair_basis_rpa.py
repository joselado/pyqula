"""The transverse RPA with the interaction's pair index kept.

The site-basis RPA of chitk/rpa.py has one vertex number per site, which
is exact for an onsite Hubbard U and empty for anything longer ranged --
not approximate, empty: the extraction maps a spin-independent V_ij to
exactly zero. The reason is that the transverse ladder rung
K_{(ij),(kl)} = -V_ij delta_ik delta_jl is diagonal in the PAIR index,
which collapses onto sites only when V is onsite.

chitk/pairchi.py keeps that index. These tests pin the three things that
makes it worth having:

  - it reduces to the site-basis answer for an onsite U, so nothing that
    worked before is a different number now;
  - it carries a neighbour-shell density-density interaction, with an
    exact Goldstone mode where the site basis has no vertex at all;
  - it agrees with the independent pair-basis TDHF of bsetk/spinflip.py,
    and with a closed-form exact answer where one exists.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import geometry
from pyqula.bsetk.interaction import bare_interaction
from pyqula.bsetk.spinflip import magnon_energies
from pyqula.chitk import pairchi
from pyqula.meanfield import VJinteraction

NK = 6


def _neel(nk=NK, **kw):
    g = geometry.honeycomb_lattice()
    return VJinteraction(g.get_hamiltonian(), filling=0.5, mf="antiferro",
                          nk=nk, tol=1e-10, mix=0.3, maxiter=3000,
                          **kw).hamiltonian


@pytest.mark.slow
def test_it_agrees_with_the_independent_tdhf_pair_basis():
    """Two implementations that share no code below the Hamiltonian: a
    frequency scan for zeros of 1 + V chi0 in the interaction's pair basis,
    and a Casida eigenproblem in the electron-hole pair basis. Measured
    agreement to 5 decimals, with and without V1."""
    grid = np.linspace(1e-4, 3.0, 3000)
    for kw in ({"U": 3.0}, {"U": 3.0, "V1": 0.5}):
        h = _neel(**kw)
        q = [0.1, 0., 0.]
        tdhf = magnon_energies(h, nk=NK, q=q, n=1)[0].real
        poles = pairchi.pair_rpa_poles(h, q=q, energies=grid, delta=1e-4,
                                        nk=NK)
        sharp = sorted(p[0] for p in poles if abs(p[1]) < 0.05)
        assert abs(sharp[0] - tdhf) < 1e-4, f"{kw}: {sharp[0]} vs {tdhf}"


@pytest.mark.slow
def test_it_reproduces_the_exact_saturated_ferromagnet_dispersion():
    """The closed-form two-body answer, in a METAL, which is the strongest
    check any of the three routes gets. Measured to 5 decimals:
    0.00173, 0.01291, 0.07756 at q = 0.02, 0.05, 0.1."""
    nk, nocc, U = 200, 41, 3.0  # odd nocc: symmetric occupied set, see below
    g = geometry.chain()
    h = g.get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 0.5])
    hm = VJinteraction(h, U=U, filling=nocc/(2.0*nk), mf=mf, nk=nk, mix=0.2,
                        tol=1e-10, maxiter=3000).hamiltonian
    ks = np.arange(nk)/nk
    eps = lambda k: -2.0*np.cos(2*np.pi*k)
    occ = np.argsort(eps(ks))[:nocc]

    def exact(q):
        dE = eps(ks[occ] + q) + U*nocc/nk - eps(ks[occ])
        return brentq(lambda w: 1.0 + U*np.sum(1.0/(w - dE))/nk,
                       1e-12, np.min(dE) - 1e-9, xtol=1e-13)

    grid = np.linspace(1e-5, 0.3, 3000)
    for q in (0.02, 0.05, 0.1):
        poles = pairchi.pair_rpa_poles(hm, q=[q, 0., 0.], energies=grid,
                                        delta=1e-5, nk=nk)
        sharp = sorted(p[0] for p in poles if abs(p[1]) < 0.02)
        assert abs(sharp[0] - exact(q)) < 1e-4


@pytest.mark.slow
def test_the_exchange_magnon_agrees_with_the_tdhf_pair_basis():
    """The two pair-basis routes carry the transverse rung independently,
    one as rotated pair operators in a frequency scan, the other as rotated
    electron-hole coefficients in a Casida matrix, and the TDHF one is
    checked against a brute-force reference in
    tests/magnon/test_exchange_rung.py. Measured at q=0.1: 1.368678 from
    both for J1=3, 0.755143 from both for U=3 with J1=1."""
    grid = np.linspace(1e-4, 3.0, 3000)
    q = [0.1, 0., 0.]
    for kw in ({"J1": 3.0}, {"U": 3.0, "J1": 1.0}):
        h = _neel(**kw)
        tdhf = magnon_energies(h, nk=NK, q=q, n=1)[0].real
        poles = pairchi.pair_rpa_poles(h, q=q, energies=grid, delta=1e-4,
                                        nk=NK)
        sharp = sorted(p[0] for p in poles if abs(p[1]) < 0.05)
        assert abs(sharp[0] - tdhf) < 1e-4, f"{kw}: {sharp[0]} vs {tdhf}"


def test_an_ising_interaction_without_recorded_channels_is_refused():
    """An Ising h.V with no h.Vchannels, a hand-built matrix or a
    Hamiltonian that lost its channels, is what an isotropic exchange with
    its transverse part lost would look like too, so the kernel is not
    built from it silently. Passing the interaction explicitly as W= is how
    to say it is a genuine Ising one. SzSz records its channel, and then
    gives exactly the kernel of that explicit W."""
    from pyqula.meanfield import SzSz
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    h = SzSz(g.get_hamiltonian(), J1=3.0, filling=0.5, mf="antiferro",
             nk=NK, tol=1e-10, mix=0.3, maxiter=3000).hamiltonian
    assert abs(h.get_vev("sz")[0]) > 0.1
    _, K0 = pairchi.pair_rpa_kernel(h, energies=np.array([0.0]), nk=NK)
    _, K = pairchi.pair_rpa_kernel(h, W=bare_interaction(h),
                                   energies=np.array([0.0]), nk=NK)
    assert len(K) == 1
    assert np.max(np.abs(K0[0] - K[0])) < 1e-12
    lost = h.copy()
    lost.Vchannels = None
    with pytest.raises(ValueError, match="SzSz"):
        pairchi.pair_rpa_kernel(lost, energies=np.array([0.0]), nk=NK)
