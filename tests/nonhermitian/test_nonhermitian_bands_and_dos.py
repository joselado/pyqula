"""The non-Hermitian copies of get_bands_nd and get_dos drifted from the
Hermitian originals they were copied from: the bands ignored write and
output_file (so h.get_bands(write=True) wrote nothing where the Hermitian
sibling writes BANDS.OUT) and died with NameError on num_bands, and the
DOS overwrote the caller's mode with 'ED' unconditionally, so a typo was
absorbed silently where the Hermitian twin lists the accepted values."""

import numpy as np
import pytest

from pyqula import geometry


def _nh(n=4):
    """A non-Hermitian chain: a complex onsite, which is what makes the
    spectrum complex and sends h.get_bands down the non-Hermitian path."""
    g = geometry.chain().get_supercell(n)
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(0.3j)  # a uniform decay rate: the spectrum is complex
    assert h.non_hermitian
    return h


def test_non_hermitian_dos_refuses_a_mode_it_does_not_implement(tmp_path,
                                                                monkeypatch):
    """Every mode string, typos included, used to return the same ED
    array. The Hermitian twin raises a ValueError listing what it takes;
    an unimplemented mode here must not be silently swapped for another
    one."""
    monkeypatch.chdir(tmp_path)
    h = _nh()
    energies = np.linspace(-2., 2., 10)
    (x, y) = h.get_dos(energies=energies, mode="ED")  # the one that works
    assert len(y) == len(energies)
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="bogus")
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="KPM")
    with pytest.raises((ValueError, NotImplementedError)):
        h.get_dos(energies=energies, mode="KPM")


def test_the_response_functions_refuse_gain_and_loss():
    """The Lindhard sums diagonalize H(k) with a Hermitian solver, which
    reads one triangle and the real part of the diagonal, so the response
    of a chain with gain and loss would be the one of the chain without
    them. Every route refuses it"""
    from pyqula.chitk import localspinchi, pairchi
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(non_hermitian=True)
    x0 = np.mean(g.r[:, 0])
    h.add_onsite(lambda r: 0.5j*np.sign(r[0] - x0))
    kw = dict(q=[0.1, 0., 0.], energies=[0.5], nk=4, delta=0.1)
    pairs = [(0, 0, (0, 0, 0))]
    for f in (lambda: h.get_chi(**kw),
              lambda: h.get_kpm_chi(trace="exact", **kw),
              lambda: localspinchi.bare_spin_chi(h, **kw),
              lambda: pairchi.pair_chi0(h, pairs, **kw)):
        with pytest.raises(NotImplementedError):
            f()


def test_the_electron_hole_pairs_refuse_gain_and_loss():
    """The polarizability, the excitons and the magnons are built from
    electron-hole pairs of orthogonal states with real energies. A
    Hermitian solver drops an imaginary onsite energy, so a gapped chain
    with gain and loss would return the numbers of the chain without
    them. The gapped chain without them has them all"""
    from pyqula.bsetk.oracle import PairOracle
    from pyqula.bsetk.realspace import TruncatedTDHF

    def chain(gain):
        g = geometry.bichain()
        h = g.get_hamiltonian(non_hermitian=gain != 0.)
        h.add_antiferromagnetism(1.0)
        h.add_onsite(lambda r: 1j*gain*np.sign(r[0] - np.mean(g.r[:, 0])))
        h.V = {(0, 0, 0): 0.75*np.kron(np.eye(2), [[0., 1.], [1., 0.]])}
        return h
    for f in (lambda h: h.get_polarizability(nk=4),
              lambda h: h.get_exciton_energies(nk=4, n=1),
              lambda h: h.get_magnon_energies(nk=4, n=1),
              lambda h: PairOracle(h, nk=4),
              lambda h: TruncatedTDHF(h)):
        f(chain(0.))
        with pytest.raises(NotImplementedError):
            f(chain(0.5))


def test_the_ldos_of_a_lossy_state_keeps_its_weight(tmp_path, monkeypatch):
    """At a real energy each state is a Lorentzian around Re(E) that
    integrates to one, whatever its loss, so the LDOS summed over the sites
    is the DOS. At a complex energy e = E_n the state is selected in the
    complex plane, and it gives its full peak 1/(pi delta) there"""
    monkeypatch.chdir(tmp_path)
    from pyqula.ldos import ldosmap
    delta = 0.05
    g = geometry.chain()
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(-0.2j)  # one site with loss
    for e in (0., -0.2j):
        d = h.get_ldos(e=e, delta=delta, nrep=1)[2]
        assert np.allclose(d, 1./(np.pi*delta), rtol=1e-10)
    es = np.linspace(-0.3, 0.3, 7)
    d = ldosmap(h, energies=es, delta=delta)[1][:, 0]
    assert np.allclose(d, delta/(es**2 + delta**2)/np.pi, rtol=1e-10)
    # points e and e* of the complex plane, whose mean is real
    es = np.array([0.1 - 0.2j, 0.1 + 0.2j])
    d = ldosmap(h, energies=es, delta=delta)[1][:, 0]
    assert np.allclose(d, delta/(np.abs(es + 0.2j)**2 + delta**2)/np.pi,
                       rtol=1e-10)
    # a chain with gain on one sublattice and loss on the other one
    h = geometry.bichain().get_hamiltonian(has_spin=False, non_hermitian=True)
    h.add_onsite(lambda r: 0.6j*np.sign(r[0]))
    for e in (0.2, 0.8):
        d = h.get_ldos(e=e, delta=delta, nk=12, nrep=1)[2]
        dos = h.get_dos(energies=[e], delta=delta, nk=12)[1][0]
        assert abs(np.sum(d) - dos) < 1e-10*dos
