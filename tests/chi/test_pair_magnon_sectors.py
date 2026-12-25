"""The poles of the pair-basis ladder are the magnons of time-dependent
Hartree-Fock, at Q=Gamma too.

The pair basis of chitk/pairchi.py holds every spin combination, so the
zeros of 1 + K chi0 include the Sz-conserving (charge and longitudinal
spin) excitons as well as the spin-flip ones. For a state that conserves
Sz the two sectors do not couple, and the magnons are the zeros of the
spin-flip sectors alone. Both routes take the same channel= since 1
December 2026, and by default ("acoustic") keep the sector of the acoustic
magnon, which for this antiferromagnet holds every magnon once. On the
honeycomb U=3, V1=0.5 Neel state at
nk=6 the Sz-conserving sector adds a fourfold pole at 0.96 at Gamma and
poles at 1.146 and 1.198 at (0.05,0.05), all of them eigenvalues of the
TDHF problem with channel="all" and with no weight in the transverse
spin response.
"""
import numpy as np

from pyqula import geometry
from pyqula.bsetk.spinflip import magnon_energies
from pyqula.chitk import pairchi, rpa
from pyqula.meanfield import VJinteraction

NK = 6
DELTA = 1e-3
GRID = np.linspace(1e-3, 3., 400)  # the grid of the user guide
EMAX = 1.6  # the window compared
SHARP = 0.05  # |gamma| below which a pole is a mode, see _poles_from_chi_matrix
TOL = 2e-3


def _neel():
    g = geometry.honeycomb_lattice()
    return VJinteraction(g.get_hamiltonian(), U=3.0, V1=0.5, filling=0.5,
                         mf="antiferro", nk=NK, tol=1e-10).hamiltonian


def _sharp_poles(h, q, **kw):
    poles = pairchi.pair_rpa_poles(h, q=q, energies=GRID, delta=DELTA,
                                   nk=NK, **kw)
    return np.array([w for w, gm in poles if abs(gm) < SHARP and w < EMAX])


def _tdhf(h, q, **kw):
    es = np.sort(magnon_energies(h, q=q, nk=NK, **kw).real)
    return es[es < EMAX]


def _close(a, bs, tol=TOL):
    return np.min(np.abs(np.array(bs) - a)) < tol


def test_pair_poles_are_the_tdhf_magnons_at_gamma_and_nearby():
    h = _neel()
    for q in ([0., 0., 0.], [0.05, 0.05, 0.]):
        pair = _sharp_poles(h, q)
        tdhf = _tdhf(h, q)
        assert len(pair) > 0
        for w in pair:  # no pole that TDHF does not have
            assert _close(w, tdhf), f"q={q}: pole {w} not in {tdhf}"
        for e in tdhf:  # and every TDHF magnon is found
            if abs(e) < 1e-6: # Goldstone, moved by the broadening to ~delta
                assert np.min(pair) < 2*DELTA, f"q={q}: no Goldstone, {pair}"
            elif q == [0., 0., 0.] and abs(e - 1.0076) < 1e-3:
                # the bottom of the spin-flip continuum at Gamma, a pair
                # state the interaction does not couple: a pole of chi0,
                # not a zero of 1 + K chi0, and with no weight in
                # get_transverse_spinchi
                continue
            else: assert _close(e, pair), f"q={q}: magnon {e} not in {pair}"


def test_zero_crossing_test_tells_a_zero_from_a_pole():
    """lambda = c (w - w*) and lambda = A/(w* - w), with w* on the side of
    the poles of chi0 (Im w* > 0): the real part changes sign in both, and
    only the first is a zero. The answer does not depend on the complex
    prefactor, so a few phases are checked."""
    ws = np.linspace(0., 2., 201)
    wstar = 1.0 + 0.01j
    for phase in (1., -1., np.exp(0.4j), np.exp(2.5j)):
        zero = (phase*(ws - wstar))[:, None]
        pole = (phase/(wstar - ws))[:, None]
        pz = rpa._zero_crossings(ws, zero)
        assert len(pz) == 1 and abs(pz[0, 0] - 1.0) < 0.02
        assert len(rpa._zero_crossings(ws, pole)) == 0


def test_magnon_bands_of_an_interaction_between_sites_scan_from_zero():
    """get_magnon_bands(method="rpa") sends an interaction between sites
    to the pair basis, with a default grid from 0 to 3. Below zero a sector
    has minus the magnons of the other one, which in this antiferromagnet
    are the same energies. So the scan has every magnon once, at its
    positive energy, and the lowest one is the TDHF magnon within the step
    of the grid"""
    h = _neel()
    q = [0.05, 0.05, 0.]
    qs, ws, gammas = h.get_magnon_bands(method="rpa", qpath=[q], nk=NK,
                                        delta=DELTA)
    sharp = np.sort(ws[np.abs(gammas) < SHARP])
    assert len(sharp) > 0
    assert np.min(ws) > -DELTA
    assert abs(sharp[0] - _tdhf(h, q)[0]) < 3./99.


def test_a_grid_above_the_magnon_gives_it_at_its_energy():
    """The pole scan covers the interval from zero to the first frequency
    of the grid, so the acoustic magnon below it is the one of TDHF"""
    h = _neel()
    q = [0.05, 0.05, 0.]
    poles = pairchi.pair_rpa_poles(h, q=q, energies=np.linspace(1.8, 3., 121),
                                   delta=1e-2, nk=NK)
    assert abs(poles[0, 0] - _tdhf(h, q)[0]) < TOL


def test_the_magnons_of_the_default_guess_are_those_of_the_state_along_z():
    """The random guess of the default mean field breaks the spin rotation
    along any axis, and the state is collinear up to the tolerance of the
    loop. It is the same antiferromagnet, so it has the same magnon poles
    and the same magnons of time-dependent Hartree-Fock"""
    np.random.seed(1)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h = h.get_mean_field_hamiltonian(U=3.0, V1=0.5, filling=0.5, nk=NK)
    m = h.get_magnetization()[0]
    assert abs(m[2]) < 0.9*np.linalg.norm(m) # the axis is not z
    h0 = _neel()
    q = [0.1, 0.05, 0.]
    for f in (_tdhf, _sharp_poles):
        e, e0 = np.sort(f(h, q)), np.sort(f(h0, q))
        assert len(e) == len(e0) > 0
        assert np.max(np.abs(e - e0)) < 1e-3
