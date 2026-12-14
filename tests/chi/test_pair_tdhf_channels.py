"""channel= of the pair-basis ladder (chitk/pairchi.py) means what it
means for the TDHF magnons (bsetk/spinflip.py).

A collinear magnet has two spin-flip channels. For a state polarized up,
S^- creates the acoustic magnon, whose generator has positive Casida norm,
and S^+ the exchange mode of a ferrimagnet, gapped by the exchange between
its two sublattices; polarized down, the two exchange roles. The pair basis
holds the two channels as the two sectors of pair operators that lower and
raise Sz, and at positive frequency each sector has the poles of one
channel. Since 1 December 2026 both routes take "acoustic" (the default),
"exchange", "both" and "all", from one registry.

The two routes share no code below the Hamiltonian: a frequency scan for
the zeros of 1 + K chi0 against a Casida eigenproblem. They are compared
on the lowest modes of each channel, below the continuum, on the Lieb
ferrimagnet of tests/magnon/test_spin_flip_channels.py and on a saturated
ferromagnetic chain, both polarized up. The Goldstone zero of TDHF is
found by the scan at about the broadening, see pair_rpa_poles.

The names refer to positive frequencies. At negative frequency a sector
has minus the energies of the other channel, so the scans use grids that
start at zero. This needs states whose magnons are all at positive
energy, so both magnets are stable: the Hubbard chain at half filling
alone is not, since its saturated state has a magnon at -0.39 at q=1/4,
and the ferromagnetic exchange of the chain below makes it stable.
"""
import functools
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk import spinflip
from pyqula.chitk import pairchi
from pyqula.meanfield import VJinteraction

NK = 6
DELTA = 1e-3
GRID = np.linspace(1e-3, 2., 800)
SHARP = 0.05  # |gamma| below which a pole is a mode
TOL = 2e-3


def _flip(h1):
    """The exact image of a collinear mean field under a spin flip: the
    up and down indices swapped in every hopping and in h.V"""
    h1 = h1.get_multicell()
    n = h1.intra.shape[0]
    P = np.zeros((n, n))
    for i in range(n//2): P[2*i, 2*i+1] = P[2*i+1, 2*i] = 1.
    h2 = h1.copy()
    h2.intra = P@h1.intra@P.T
    for t in h2.hopping: t.m = P@t.m@P.T
    h2.V = {k: P@np.array(m)@P.T for k, m in h1.V.items()}
    return h2


def _polarized(h, polarization):
    if np.sum(h.get_vev("sz")) < 0.: h = _flip(h) # polarized up first
    return h if polarization == "up" else _flip(h)


@functools.lru_cache(maxsize=None)
def _lieb(polarization):
    """A ferrimagnet, net spin 1/2 per cell"""
    g = geometry.lieb_lattice()
    scf = VJinteraction(g.get_hamiltonian(), filling=0.5, mf="ferro", nk=NK,
                        tol=1e-10, mix=0.3, maxiter=3000, U=3.0, verbose=0)
    return _polarized(scf.hamiltonian, polarization)


@functools.lru_cache(maxsize=None)
def _ferromagnet(polarization):
    """A saturated ferromagnetic chain at half filling, U=10 and a
    ferromagnetic exchange J1=-1 between first neighbors: the majority
    band is full and the minority one empty, so it is an insulator with no
    minority electron. Without J1 the saturated state is not stable, the
    superexchange 4t^2/U of the Hubbard chain is antiferromagnetic. With
    J1 the TDHF magnon at nk=6 is at zero at q=0, the Goldstone mode, and
    positive on the whole path, 0.598 at q=1/4 and 1.128 at q=1/2"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 3.0])
    h = h.get_mean_field_hamiltonian(U=10.0, J1=-1.0, filling=0.5, mf=mf,
                                     nk=NK, tol=1e-10)
    return _polarized(h, polarization)


def _pair(h, q, channel, n, grid=GRID):
    """The n lowest sharp poles of the pair-basis ladder"""
    poles = pairchi.pair_rpa_poles(h, q=q, energies=grid, delta=DELTA,
                                   nk=NK, channel=channel)
    return np.sort([w for w, gm in poles if abs(gm) < SHARP])[:n]


def _tdhf(h, q, channel, n):
    """The n lowest TDHF magnons"""
    return np.sort(spinflip.magnon_energies(h, q=q, nk=NK,
                                            channel=channel).real)[:n]


def _agree(pair, tdhf):
    assert len(pair) == len(tdhf), (pair, tdhf)
    for a, b in zip(pair, tdhf):
        if abs(b) < 1e-6: assert abs(a) < 2*DELTA, (pair, tdhf) # Goldstone
        else: assert abs(a - b) < TOL, (pair, tdhf)


# the number of modes compared in each channel, all below the continuum
LIEB_MODES = {"acoustic": 2, "exchange": 1, "both": 3}


@pytest.mark.parametrize("polarization", ["up"])
@pytest.mark.parametrize("q", [[0.2, 0.1, 0.]])
@pytest.mark.parametrize("channel", ["exchange"])
def test_the_routes_agree_on_a_ferrimagnet(polarization, q, channel):
    h = _lieb(polarization)
    n = LIEB_MODES[channel]
    _agree(_pair(h, q, channel, n), _tdhf(h, q, channel, n))


def test_the_routes_agree_on_a_ferromagnet():
    """The acoustic magnon at q=1/4, the one magnon of the saturated
    state below the continuum, with the Fock rung of the exchange between
    neighbors in both routes"""
    h = _ferromagnet("up")
    q = [0.25, 0., 0.]
    tdhf = _tdhf(h, q, "acoustic", 1)
    assert tdhf[0] > 0.1 # a stable ferromagnet
    _agree(_pair(h, q, "acoustic", 1), tdhf)


@pytest.mark.parametrize("polarization", ["up"])
def test_the_exchange_channel_of_a_ferromagnet_is_refused(polarization):
    """No minority electron to promote, so no exchange mode: both routes
    raise, and name the channel that has the magnons"""
    h = _ferromagnet(polarization)
    for call in (lambda: pairchi.pair_rpa_poles(h, q=[0.25, 0., 0.],
                    energies=GRID, delta=DELTA, nk=NK, channel="exchange"),
                 lambda: spinflip.magnon_energies(h, q=[0.25, 0., 0.], nk=NK,
                    channel="exchange")):
        with pytest.raises(ValueError, match="channel='acoustic'"):
            call()


def test_the_default_grid_shows_one_channel_of_a_ferrimagnet():
    """The default grid of the scan starts at zero. At Q=0 the acoustic
    channel of the Lieb ferrimagnet then has its own modes alone, the
    Goldstone mode at zero and the magnon at 0.73, which are the TDHF ones.
    The exchange magnon at 0.91 would show at -0.91 on a grid that goes
    below zero, and here it does not show"""
    h = _lieb("up")
    q = [0., 0., 0.]
    poles = pairchi.pair_rpa_poles(h, q=q, delta=DELTA, nk=NK)
    ws = np.sort([w for w, gm in poles if abs(gm) < SHARP])
    tdhf = _tdhf(h, q, "acoustic", 2)
    exchange = _tdhf(h, q, "exchange", 1)[0]
    assert 0.5 < tdhf[1] < exchange < 1. # both inside the default grid
    assert np.min(ws) > -DELTA # nothing of the other channel
    assert abs(ws[0]) < 2*DELTA # the Goldstone mode
    step = 1./99. # of the default grid
    assert abs(ws[1] - tdhf[1]) < step
    assert np.min(np.abs(np.abs(ws) - exchange)) > step
