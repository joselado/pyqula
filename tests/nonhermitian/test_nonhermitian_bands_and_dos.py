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
