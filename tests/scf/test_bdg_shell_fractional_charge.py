"""The fill of the shell of a gapless Bogoliubov-de Gennes state
(scftk.superscf.ShellFilling) holds the requested charge also when the
vectors of the shell carry a fractional charge, as they do when the
pairing is still alive and the edge of the shell cuts an electron-hole
pair. The root equation of the fill once counted the charge of the
emptied shell twice: the density matrix then held N0 minus that charge,
and close to the bottom of the jump the bracket of the root never closed,
so the fill did nothing. The shells here are built by hand on one Nambu
site, whose electron components are the first two."""
import numpy as np
import pytest

from pyqula.scftk import superscf

TAU = np.array([1., 1., -1., -1.]) # electron and hole components


def _shell(charge0, levels, nkpoints, tol=4e-3):
    """an armed ShellFilling at the requested charge with the given levels,
    (k, energies, vectors as columns, occupations) per k-point"""
    sf = superscf.ShellFilling(charge0)
    sf.nkpoints, sf.tol = nkpoints, tol
    sf.ts = sf.tol/sf.width
    sf.tau = TAU
    sf.levels = [(np.array(k, dtype=float), np.array(e), np.array(v),
        np.array(o)) for (k, e, v, o) in levels]
    return sf


def _dm(levels, nkpoints):
    """the onsite density matrix of the levels with their occupations"""
    dm = np.zeros((4, 4), dtype=np.complex128)
    for (k, e, v, o) in levels:
        dm += np.einsum("in,n,jn->ij", np.conj(v), o, v)/nkpoints
    return {(0, 0, 0): dm}


def _random_pairs():
    """two generic k-points (their Bloch phases are complex), each with two
    levels of a random unitary basis, so
    that their charges are generic fractions, at energies inside the
    shell and with occupations in [0,1]"""
    rng = np.random.default_rng(3)
    levels = []
    for k in ((0.13, 0., 0.), (0.37, 0.21, 0.)):
        a = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
        q, r = np.linalg.qr(a)
        levels.append((k, np.array([-2e-5, 3e-5]), q[:, :2],
            rng.random(2)))
    return levels, 2


@pytest.mark.parametrize("build", [_random_pairs])
def test_the_fill_holds_every_charge_the_shell_can_hold(build):
    """For every N0 strictly between the charges of the shell emptied and
    filled in charge, test() says the shell can hold it, the fill fires,
    and the filled density matrix holds exactly N0"""
    levels, nkpoints = build()
    probe = _shell(-1., levels, nkpoints) # not held, so test() runs
    probe.test(_dm(levels, nkpoints))
    c0, c1 = probe.c0, probe.c1
    assert c1-c0 > 0.1 # a shell that can hold some charge
    for x in (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
        N0 = c0+x*(c1-c0)
        sf = _shell(N0, levels, nkpoints)
        dm = _dm(levels, nkpoints)
        dm = sf.fill(dm)
        assert sf.fired
        assert 0. < sf.fraction < 1.
        assert abs(superscf.get_charge_bdg(dm)-N0) < 1e-12
        assert np.max(np.abs(dm[(0, 0, 0)]-dm[(0, 0, 0)].conj().T)) < 1e-14
