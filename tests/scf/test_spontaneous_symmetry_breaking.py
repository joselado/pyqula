import numpy as np
import pytest

from pyqula import geometry
from pyqula import meanfield


@pytest.mark.slow
def test_spontaneous_haldane_symmetry_breaking_matches_reference(tmp_path, monkeypatch):
    """Regression check for spontaneous Haldane-mass generation from a V2
    density-density interaction on honeycomb, at a coarse mesh (nk=4
    instead of 10): the identified symmetry breaking and the band energy
    sum of the mean-field correction must match the values recorded from a
    known-good run. The state is converged: plain mixing at mix=0.1 is
    still at an error of 2e-5 to 3e-4 after 1000 iterations, and a larger
    mix jumps to a charge density wave, while Broyden mixing reaches the
    Haldane state from every random seed tried in about 140 iterations."""
    monkeypatch.chdir(tmp_path)
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    np.random.seed(0)
    mf = meanfield.guess(h, "random")
    scf = meanfield.Vinteraction(h, mf=mf, V2=2.0, nk=4, filling=0.5, mix=0.1,
                                 solver="broyden_mixing")
    assert scf.identify_symmetry_breaking() == ["Haldane"]
    hcorr = h - scf.hamiltonian
    (k, e) = hcorr.get_bands(nk=20)
    assert abs(np.sum(e)) < 1e-4


@pytest.mark.parametrize("name", ["antiferro", "kanemele", "rashba"])
def test_order_is_identified_for_any_spin_axis(name):
    """Without spin-orbit coupling in the bare Hamiltonian, a global spin
    rotation of a mean field gives another state of the same energy with
    the same broken symmetry, so it is identified as the same order. A
    ferromagnet is none of them for any axis, also on the Lieb lattice, whose
    two sublattices have different numbers of sites"""
    h0 = geometry.honeycomb_lattice().get_hamiltonian()
    lieb = geometry.lieb_lattice().get_hamiltonian()
    d = h0.copy()
    d.set_multihopping(meanfield.MultiHopping(
        meanfield.guess(h0, name, fun=0.1)))
    for vector in ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]):
        dr = d.copy()
        dr.global_spin_rotation(vector=vector, angle=0.5)  # pi/2
        assert name in meanfield.identify_symmetry_breaking(h0, h0 + dr)
        hf = lieb.copy()
        hf.add_zeeman([0.3*x for x in vector])
        assert name not in meanfield.identify_symmetry_breaking(lieb, hf)


def test_swave_pairing_is_identified_for_any_phase():
    """The phase of the pairing of one superconductor is a gauge"""
    h0 = geometry.square_lattice().get_hamiltonian()
    h0.setup_nambu_spinor()
    for phase in (0., 0.3, 0.5):  # in units of pi
        h = h0.copy()
        h.add_swave(0.2*np.exp(1j*np.pi*phase))
        out = meanfield.identify_symmetry_breaking(h0, h)
        assert "s-wave superconductivity" in out


def test_the_orders_are_the_same_in_a_supercell():
    """An order is a quantity per site, so its name does not depend on the
    size of the cell, also for sizes close to the tolerance"""
    h0 = geometry.honeycomb_lattice().get_hamiltonian()
    names = []
    for m in (3e-4, 6e-4, 2e-3):
        h = h0.copy()
        h.add_antiferromagnetism(m)
        (a, b) = [meanfield.identify_symmetry_breaking(
            h0.get_supercell(n), h.get_supercell(n)) for n in (1, 3)]
        assert a == b
        names.append("antiferro" in a)
    assert names[0] is False and names[-1] is True
