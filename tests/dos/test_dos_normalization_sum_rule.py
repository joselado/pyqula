import numpy as np
import pytest

from pyqula import geometry, dos

# The density of states obeys an exact sum rule: its integral over all
# energies is the number of states per unit cell, whatever the algorithm
# used to compute it. That is the oracle used throughout this file,
# rather than a recorded number, because it is the one statement that is
# true of every DOS mode simultaneously and so pins them against each
# other.
#
# dostk.eigtodos.calculate_dos returns sum_i delta/(delta^2+(E-E_i)^2),
# which is pi times a normalized Lorentzian; the caller is the one that
# applies the 1/pi. dos_kmesh (mode="ED") and calculate_dos_hkgen did,
# the adaptive DOS and both energy-window routines did not, so they came
# out exactly pi too large.


def _integral(x, y):
    return np.trapezoid(np.array(y), np.array(x))


def test_ed_and_adaptive_dos_obey_the_sum_rule():
    """A spinless chain has exactly one state per cell."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    energies = np.linspace(-8., 8., 1000)
    (xe, ye) = h.get_dos(mode="ED", energies=energies, nk=400, delta=2e-2,
                         write=False)
    (xa, ya) = h.get_dos(mode="adaptive", energies=energies, delta=2e-2,
                         error=1e-3)
    assert abs(_integral(xe, ye) - 1.0) < 3e-2
    assert abs(_integral(xa, ya) - 1.0) < 3e-2


def test_adaptive_dos_agrees_pointwise_with_exact_diagonalization():
    """Same system, same broadening, two independent integrators: the
    curves must coincide, not differ by a constant factor. Converged on
    both sides they agree to machine precision, so this also rules out the
    pi being hidden in a k-mesh discrepancy."""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    energies = np.linspace(-3., 3., 60)
    (_, ye) = h.get_dos(mode="ED", energies=energies, nk=2000, delta=5e-2,
                        write=False)
    (_, ya) = h.get_dos(mode="adaptive", energies=energies, delta=5e-2,
                        error=1e-5)
    ye, ya = np.array(ye), np.array(ya)
    assert np.linalg.norm(ya - ye)/np.linalg.norm(ye) < 1e-6


def test_adaptive_dos_reaches_its_target_at_the_defaults():
    """The DOS of the infinite chain at E + i delta is
    -Im 1/(sqrt(z-2) sqrt(z+2))/pi, and the default broadening gives peaks
    in k much narrower than the first intervals of the quadrature. An
    operator whose DOS vanishes by symmetry, sz without magnetism,
    converges too"""
    h = geometry.chain().get_hamiltonian()
    energies = np.array([-1.7, 0.5, 1.3])
    (_, d) = h.get_dos(mode="adaptive", energies=energies)
    z = energies + 1e-2j
    exact = -np.imag(1./(np.sqrt(z-2.)*np.sqrt(z+2.)))/np.pi
    assert np.max(np.abs(d - 2.*exact)) < 1e-6 # two spins
    (_, ds) = h.get_dos(mode="adaptive", energies=energies, operator="sz")
    assert np.max(np.abs(ds)) < 1e-10


def _ewindow_dos(h, tmp_path, **kwargs):
    """dos_ewindow writes its result and returns None."""
    dos.dos_ewindow(h, **kwargs)
    out = np.genfromtxt(tmp_path/"DOS.OUT").T
    return (out[0], out[1])


def test_dos1d_ewindow_obeys_the_sum_rule(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = geometry.chain().get_hamiltonian(has_spin=False)
    energies = np.linspace(-8., 8., 600)
    (x, y) = _ewindow_dos(h, tmp_path, energies=energies, delta=2e-2,
                          use_green=False, nk=400)
    assert abs(_integral(x, y) - 1.0) < 3e-2


def test_dos2d_ewindow_obeys_the_sum_rule(tmp_path, monkeypatch):
    """Honeycomb: two orbitals per cell, so two states per cell."""
    monkeypatch.chdir(tmp_path)
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    energies = np.linspace(-8., 8., 400)
    (x, y) = _ewindow_dos(h, tmp_path, energies=energies, delta=5e-2,
                          use_green=False, nk=40)
    assert abs(_integral(x, y) - 2.0) < 6e-2


def test_ewindow_green_branch_runs_and_matches_the_diagonalization_one(
        tmp_path, monkeypatch):
    """dos1d_ewindow declared use_green and then opened its body with
    `if True: # do not use green function`, so the argument was dead,
    while dos2d_ewindow's own Green branch indexed the scalar returned by
    np.trace and raised IndexError. Both now run, and both are the same
    DOS as the diagonalization branch."""
    monkeypatch.chdir(tmp_path)
    energies = np.linspace(-1., 1., 8)
    for h in [geometry.chain().get_hamiltonian(has_spin=False),
              geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)]:
        (_, yg) = _ewindow_dos(h, tmp_path, energies=energies, delta=0.2,
                               use_green=True, nk=60)
        (_, yd) = _ewindow_dos(h, tmp_path, energies=energies, delta=0.2,
                               use_green=False, nk=60)
        yg, yd = np.array(yg), np.array(yd)
        assert np.linalg.norm(yg - yd)/np.linalg.norm(yd) < 0.1


def test_adaptive_dos_of_a_sparse_supercell():
    """A supercell comes out sparse. Its DOS weighted by sz, on a chain with
    Rashba spin-orbit coupling and a tilted exchange field, is three times
    the one of the primitive cell, the resolvent summed here with numpy"""
    h = geometry.chain().get_hamiltonian()
    h.add_rashba(0.4)
    h.add_exchange([0.1, 0.2, 0.3])
    (delta, energies) = (0.1, np.array([-1.7, -0.4, 0.5, 1.9]))
    ref = np.zeros(len(energies))
    for k in np.arange(400)/400.:
        m = np.array(h.get_hk_gen()([k, 0., 0.]))
        for (i, e) in enumerate(energies):
            g = np.linalg.inv((e+1j*delta)*np.identity(2)-m)
            ref[i] -= (g[0, 0]-g[1, 1]).imag/np.pi/400
    hs = h.get_supercell(3)
    assert hs.is_sparse
    d = hs.get_dos(energies=energies, delta=delta, mode="adaptive",
                   operator="sz", write=False)[1]
    assert np.max(np.abs(ref)) > 1e-2
    assert np.allclose(d, 3.*ref, atol=1e-5)
