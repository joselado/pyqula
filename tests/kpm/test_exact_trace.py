"""The stochastic trace of the KPM on a small cell. With at least as many
random vectors as orbitals the basis vectors give the trace without noise."""
import numpy as np

from pyqula import geometry


def _haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    h.add_haldane(0.1)
    return h


def test_the_default_trace_of_a_small_cell_has_no_noise():
    """The default response of a two-site cell is the one of the exact trace,
    and the KPM DOS of the cell weighted with a sublattice projector or with
    the sublattice operator is the sum over the eigenstates."""
    h = _haldane()
    kw = dict(nk=4, delta=0.3, component="xx")
    s = h.get_dc_conductivity(fermi=1.0, **kw)
    assert abs(s - h.get_dc_conductivity(fermi=1.0, trace="exact", **kw)) < 1e-12
    h0 = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(has_spin=False)
    h0.add_sublattice_imbalance(0.5)
    h0 = h0.set_finite_system(periodic=True)
    es, vs = np.linalg.eigh(np.array(h0.intra))
    n = len(es)
    for A in (None, np.diag([1.] + [0.]*(n - 1)), np.diag(np.arange(n)/n - 0.2)):
        a = np.eye(n) if A is None else A
        w = np.sum(np.conj(vs)*(a@vs), axis=0).real
        x = np.linspace(-3.4, 3.4, 1500)
        (x, y) = h0.get_dos(mode="KPM", energies=x, delta=0.05, operator=A)
        for m in range(4): # moments of the energy, free of the broadening
            exact = np.sum(w*es**m)
            assert abs(np.trapezoid(y*x**m, x) - exact) < 2e-2*(1. + abs(exact)), (A, m)


def test_the_band_resolved_dos_of_a_small_cell_has_no_noise():
    """The mean energy of the KPM spectral function at one k-point is the
    trace of H(k), which random vectors gave with an error of a tenth."""
    h = _haldane()
    k = [0.1, 0.2, 0.]
    x = np.linspace(-4., 4., 2000)
    y = h.get_kdos_bands(kpath=[k], energies=x, delta=0.05, mode="KPM",
            write=False)[2].real
    assert abs(np.trapezoid(y*x, x) - np.trace(h.get_hk_gen()(k)).real) < 1e-3
