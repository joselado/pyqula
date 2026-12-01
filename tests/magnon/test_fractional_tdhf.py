"""The TDHF of a mean field that holds a fraction of an electron.

A loop at filling 0.3 of the 12 states of a small island holds 3.6
electrons, with a doublet at the Fermi level filled to 0.8 each. The
real-space TDHF keeps those occupations at any temperature, at T=0 too,
and its Goldstone mode is the check that they are the occupations of the
loop. The pair basis of the TDHF magnons and the excitons takes step
occupations, which cannot hold the fraction, so it refuses the state.
"""
import numpy as np
import pytest

from pyqula import islands
from pyqula.bsetk import spinflip
from pyqula.bsetk.realspace import TruncatedTDHF, gamma_hamiltonian


def _seed():
    """The seed field on the island, which picks the magnetic solution,
    as a matrix"""
    g = islands.get_geometry(name="honeycomb", n=1.2, nedges=3)
    h = g.get_hamiltonian()
    v = np.random.default_rng(0).random(3) - 0.5 # a generic direction
    v = v/np.sqrt(v.dot(v))
    h0 = h.copy()
    h.add_exchange(1e-2*v)
    return h, v, (gamma_hamiltonian(h) - gamma_hamiltonian(h0)).toarray()


def _island(filling=0.3):
    h, v, _ = _seed()
    mf = h.copy(); mf.add_exchange(0.5*v)
    return h.get_mean_field_hamiltonian(U=3.0, filling=filling, mf=mf,
            tol=1e-8, T=1e-7)


@pytest.fixture(scope="module")
def island():
    return _island()


@pytest.mark.parametrize("T", [None, 0.])
def test_the_operator_holds_the_charge_of_the_loop(island, T):
    """rho0 holds 3.6 electrons, at the temperature of the loop and at
    T=0, and is not a projector, so the default does not project"""
    t = TruncatedTDHF(island, T=T)
    assert abs(np.trace(t.rho.toarray()).real - 3.6) < 1e-10
    assert not t.project


def _larmor_residual(t, Hs):
    """max over the spin generators G of ||L[X_G] - X_[Hs,G]|| / ||X_G||.
    The seed field Hs is the one term of H that does not commute with a
    global spin rotation, so for the exact operator L of a self-consistent
    state, with an interaction invariant under spin rotations, the uniform
    rotation X_G = [G, rho0] is not a zero mode but precesses:
    L[X_G] = [[Hs, G], rho0]. Every other term cancels between [H, X_G]
    and the mean field of the rotated state, which is the Goldstone
    theorem, and holds only when rho0 is the density matrix the loop was
    converged with"""
    out = []
    for G in t.spin_generators():
        G = G.toarray()
        x = t.drive(G)
        y = t.drive(Hs@G - G@Hs)
        out.append(np.linalg.norm(t.apply(x) - y)/np.linalg.norm(x))
    return max(out)


@pytest.mark.parametrize("T", [None, 0.])
def test_the_goldstone_mode_of_the_fractional_state(island, T):
    """With no truncation and the occupations of the loop, the uniform
    spin rotation of the state only precesses in the seed field, see
    _larmor_residual. Without the seed term the residual is 4e-3 of the
    bandwidth, the Larmor frequency of the seed (measured)"""
    t = TruncatedTDHF(island, T=T)
    assert _larmor_residual(t, _seed()[2]) < 1e-6


def test_the_projection_is_refused(island):
    with pytest.raises(ValueError, match="project=False"):
        TruncatedTDHF(island, T=0., project=True)


def test_the_pair_basis_refuses_a_partly_filled_level(island):
    with pytest.raises(ValueError, match="only in part"):
        spinflip.magnon_energies(island)


def test_a_whole_count_keeps_the_projection():
    """At filling 1/3, 4 electrons in a gapped state, rho0 is the
    projector and the default projects, as before"""
    h = _island(filling=1./3.)
    t = TruncatedTDHF(h)
    assert t.project
    assert abs(np.trace(t.rho.toarray()).real - 4.) < 1e-10
    assert _larmor_residual(t, _seed()[2]) < 1e-6
