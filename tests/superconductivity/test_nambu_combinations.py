"""Combinations of the Nambu (electron-hole) degree of freedom with the
rest of the library that used to crash on the extra doubling."""
import numpy as np
import pytest

from pyqula import geometry


def test_orbital_field_commutes_with_turning_the_hamiltonian_nambu():
    """add_peierls indexed the site of an orbital assuming two orbitals per
    site, which is wrong for a Nambu Hamiltonian (four), and died with an
    IndexError. The hole block also has to pick up the *conjugate* Peierls
    phase, since it carries the opposite charge -- so adding the field
    before or after turn_nambu must give the same Bloch Hamiltonian.

    The test runs on a ribbon, where the Landau gauge is periodic for any
    field. It used to run on a periodic 3x3 honeycomb supercell, where a
    flux of 0.02 breaks the periodicity of the gauge, so it compared two
    non-Hermitian Bloch matrices; the smallest flux that keeps the gauge
    periodic on that cell is two flux quanta per hexagon, no field at all.
    It compares the matrices and not the spectra: the spectrum of this
    ribbon is even in k, so a hole block with the field reversed has the
    same eigenvalues, and a spectrum test passes with the wrong phase."""
    g = geometry.honeycomb_zigzag_ribbon(6)
    before = g.get_hamiltonian()
    before.add_peierls(0.02)
    before.turn_nambu()
    after = g.get_hamiltonian()
    after.turn_nambu()
    after.add_peierls(0.02)
    for k in [[0.1, 0., 0.], [0.37, 0., 0.]]:
        m1 = np.array(before.get_hk_gen()(k))
        m2 = np.array(after.get_hk_gen()(k))
        for m in (m1, m2):  # a physical field gives a Hermitian H(k)
            assert np.max(np.abs(m - m.conj().T)) < 1e-12
        assert np.max(np.abs(m1 - m2)) < 1e-12


def test_orbital_field_refuses_an_already_paired_hamiltonian():
    """There is no single Peierls phase for the anomalous term (a Cooper
    pair carries charge 2e, and an orbital field means vortices)."""
    h = geometry.honeycomb_lattice().supercell(3).get_hamiltonian()
    h.add_swave(0.2)
    with pytest.raises(NotImplementedError):
        h.add_peierls(0.02)


def test_filling_of_a_spinful_bdg_hamiltonian():
    """get_filling hit a bare `raise` for a spinful Nambu Hamiltonian. The
    Nambu spectrum is particle-hole symmetric, so counting negative
    eigenvalues is meaningless; the filling is the electron weight of the
    occupied BdG states, and at zero pairing it must reproduce the
    normal-state filling exactly."""
    g = geometry.chain()
    for shift in [0.0, -1.0, 0.7]:
        hn = g.get_hamiltonian()
        hn.add_onsite(shift)
        hb = hn.copy()
        hb.turn_nambu()
        assert abs(hn.get_filling(nk=40) - hb.get_filling(nk=40)) < 1e-9, shift
    hs = g.get_hamiltonian()
    hs.add_swave(0.3)
    assert abs(hs.get_filling(nk=40) - 0.5) < 1e-6  # half filled by symmetry


def test_berry_curvature_with_an_empty_occupied_manifold():
    """Every band above the Fermi energy leaves no occupied state at all;
    the Berry curvature is then zero, not an opaque TypeError from
    multiplying empty overlap matrices."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(10.0)
    assert np.allclose(h.get_berry_curvature(nk=4)[2], 0.0)
    assert abs(h.get_chern(nk=4)) < 1e-8


def test_expectation_values_are_the_same_with_and_without_nambu_doubling():
    """At zero pairing the BdG description of a state is the same physics
    as the normal-state description of it, so every one-body expectation
    value must agree. The sum runs over the whole particle-hole-redundant
    set of negative-energy BdG states, so each physical quantity used to
    be counted twice: the site occupation came out as 2 where the normal
    Hamiltonian gives 1, and the moment twice as large."""
    g = geometry.chain()
    for v in ([0., 0., 0.5], [0.3, 0.4, 0.5]):
        hn = g.get_hamiltonian()
        hn.add_exchange(v)
        hb = g.get_hamiltonian()
        hb.add_exchange(v)
        hb.turn_nambu()
        assert np.allclose(hn.get_vev(nk=60), hb.get_vev(nk=60),
                           atol=1e-10), ("occupation", v)
        assert np.allclose(hn.get_vev("sz", nk=60), hb.get_vev("sz", nk=60),
                           atol=1e-10), ("sz", v)
        assert np.allclose(hn.get_magnetization(nk=60),
                           hb.get_magnetization(nk=60), atol=1e-10), v
