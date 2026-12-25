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


def test_adaptive_dos_of_a_narrow_peak():
    """The two peaks in k of the chain at E=0.48 have a width of the order of
    delta=1e-4, and none is missed. A broadening too small for the quadrature
    is refused"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    E, delta = 0.48, 1e-4
    (_, d) = h.get_dos(mode="adaptive", energies=[E], delta=delta)
    z = E + 1j*delta
    exact = -np.imag(1./(np.sqrt(z-2.)*np.sqrt(z+2.)))/np.pi
    assert abs(d[0] - exact) < 1e-5*exact
    with pytest.raises(ValueError):
        h.get_dos(mode="adaptive", energies=[0.14], delta=3e-5)


@pytest.mark.parametrize("name,has_spin,nk,states", [
        ("island", True, None, 12), ("chain", False, 400, 1),
        ("honeycomb", False, 40, 2), ("diamond", False, 12, 2)])
def test_ewindow_dos_obeys_the_sum_rule(name, has_spin, nk, states):
    """One state per orbital of the cell, from zero to three dimensions"""
    if name=="island":
        g = geometry.chain().get_supercell(6)
        g.set_finite()
    else:
        g = dict(chain=geometry.chain, honeycomb=geometry.honeycomb_lattice,
                 diamond=geometry.diamond_lattice)[name]()
    h = g.get_hamiltonian(has_spin=has_spin)
    (x, y) = dos.dos_ewindow(h, energies=np.linspace(-8., 8., 600),
                             delta=3e-2, use_green=False, nk=nk, write=False)
    assert abs(_integral(x, y) - states) < 3e-2*states


def test_ewindow_dos_of_a_3d_crystal_at_its_default_broadening():
    """The default broadening is a tenth of the spacing of the energies,
    0.02 here, much narrower than the level spacing of the k-mesh. The
    reference is the histogram of the levels of the simple cubic lattice at
    4e6 k-points, convolved with the Lorentzian of the same width"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    energies = np.linspace(-4., 4., 40)
    (_, y) = dos.dos_ewindow(h, energies=energies, nk=40, write=False)
    k = 2.*np.pi*(np.arange(160)+0.5)/160
    c = 2.*np.cos(k)
    e = (c[:, None, None]+c[None, :, None]+c[None, None, :]).ravel()
    n, x = np.histogram(e, bins=4000, range=(-6.5, 6.5), density=True)
    x = (x[1:]+x[:-1])/2.
    delta = 0.1*8./40
    ref = [np.sum(n*delta/((w-x)**2+delta**2))/np.pi*(x[1]-x[0])
           for w in energies]
    assert np.max(np.abs(y-ref)) < 3e-2*np.max(ref)


def test_ewindow_green_function_matches_the_diagonalization():
    """The Green's function integrated over the Brillouin zone and the
    states of a k-mesh give the same DOS, in one and two dimensions"""
    energies = np.linspace(-1., 1., 8)
    for h in [geometry.chain().get_hamiltonian(has_spin=False),
              geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)]:
        (yg, yd) = [dos.dos_ewindow(h, energies=energies, delta=0.2, nk=60,
                                    use_green=ug, write=False)[1]
                    for ug in (True, False)]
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
