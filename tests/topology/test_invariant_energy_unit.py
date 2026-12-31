"""The topological invariant of a Hamiltonian does not depend on the unit of
energy, nor on whether its matrices are stored dense or sparse, as those of a
supercell are.

get_topological_invariant gives the Chern number when time reversal is broken
and the Z2 index when it is not, so a Haldane term of 0.05 t has to count as
broken at t=1e-3 as at t=1. The noise that a mean-field loop leaves, which
follows its tolerance and grows near a magnetic transition, is not a broken
symmetry.
"""

import numpy as np
import pytest

from pyqula import geometry, meanfield, topology


def test_haldane_model_in_small_units():
    for t in (1., 1e-3):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False,
                tij=[t])
        h.add_haldane(0.05*t)
        assert not h.has_time_reversal_symmetry()
        c = h.get_topological_invariant(nk=20)
        assert abs(c - h.get_chern(nk=20)) < 1e-6 and abs(c) > 0.99


def test_kane_mele_mean_field_keeps_time_reversal():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    for tol in (1e-3, 1e-5):
        h1 = h.get_mean_field_hamiltonian(U=1.5, nk=4, filling=0.5, tol=tol)
        for a in (1., 1e3): # also in another unit
            assert (a*h1).has_time_reversal_symmetry()
    h1.add_exchange([0., 0., 1e-3]) # above the noise of the loop
    assert not h1.has_time_reversal_symmetry()
    # close to the antiferromagnet, which starts at U=2.9
    h1 = h.get_mean_field_hamiltonian(U=2.7, nk=4, filling=0.5, tol=1e-9,
            mf="antiferro")
    assert abs(h1.get_topological_invariant(nk=20) + 1) < 1e-6


def test_symmetries_of_a_mean_field_state():
    """The paramagnetic state of the Kane-Mele model has inversion, the
    mirror of the plane and a conserved s_z up to the error of the loop,
    which starts here from a random guess that breaks them all"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    np.random.seed(3)
    h1 = h.get_mean_field_hamiltonian(U=1., nk=4, filling=0.5, tol=1e-4,
            mf="random")
    assert h1.get_parity_z2() == h.get_parity_z2() == 1
    assert np.isclose(h1.get_mirror_chern(nk=8), h.get_mirror_chern(nk=8))
    cs = [topology.get_chern_operator_sector(x, operator=x.get_operator("sz"),
            sector=1., nk=8, write=False) for x in (h, h1)]
    assert abs(abs(cs[0]) - 1.) < 1e-6 and np.isclose(cs[0], cs[1])
    # a loose tolerance and a guess that keeps the symmetries exactly
    h1 = h.get_mean_field_hamiltonian(U=0.5, nk=6, filling=0.5, tol=1e-2,
            mf=meanfield.guess(h, mode="ferro", fun=0.))
    assert h1.get_parity_z2() == 1
    # a sublattice mass above the spin-orbit gap, below what the loop resolves:
    # the state is trivial, its parities alone are those of the topological one
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(5e-5)
    h.add_sublattice_imbalance(4.5e-4)
    np.random.seed(1)
    h1 = h.get_mean_field_hamiltonian(U=0.3, nk=5, filling=0.5, mf="random")
    assert abs(h1.get_spin_chern(nk=60)) < 1e-6
    with pytest.raises(ValueError): h1.get_parity_z2()
    with pytest.raises(ValueError): topology.chern_mod_n(h1)


def test_symmetry_eigenvalues_of_a_supercell():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    hs = h.get_supercell(3)
    assert hs.is_sparse
    assert hs.get_chern_mod_n() == h.get_chern_mod_n()


def test_green_curvature_in_small_units():
    """The curvature of the Green's function and the Kubo sum have no unit
    of energy, so the default broadening follows the scale of H"""
    k = [[0.3, 0.4, 0.]]
    out = []
    for t in (1., 1e-4, 1e3):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
        h.add_haldane(0.1)
        h = h*t
        out.append([h.get_chern(mode="Green", nk=6, write=False),
            h.get_chern(mode="Green", nk=8, integration="qtci", write=False),
            h.get_berry_curvature_path(kpath=k, mode="Green",
                                       write=False)[1][0],
            np.mean(h.get_berry_curvature(nk=4, mode="Green",
                                          write=False)[2]),
            topology.operator_berry(h, k=k[0]),
            np.sum(topology.Omega_rmap(h, k=k[0], write=False))])
    out = np.array(out)
    assert np.min(np.abs(out[0])) > 0.1
    assert np.max(np.abs(out[1:]/out[0] - 1.)) < 5e-3


def test_green_curvature_with_a_strong_potential():
    """Two sites pushed to a very high energy leave the gap and the hopping
    as they are, so the default broadening must not grow with their
    potential, and the Chern number stays the one of the Wilson loop"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.2)
    h = h.get_supercell(3)
    n = len(h.geometry.r)
    v = np.zeros(n)
    v[0] = 1e3
    v[1] = 1e3
    h.add_onsite(v)
    h.turn_dense()
    c = h.get_chern(mode="Green", nk=8, write=False)
    assert abs(h.get_chern(nk=8, write=False) - 1.) < 1e-6
    assert abs(c - 1.) < 0.02


def test_a_strong_onsite_energy_does_not_hide_a_small_exchange():
    """A rotation of the spin leaves rounding of the size of the onsite energy
    in the elements that break time reversal, and only on that site. An
    exchange field above that rounding is seen, on either site"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    h.add_onsite(lambda r: 1e6*(r[0] > 0.))
    h.global_spin_rotation(vector=[0.3, 0.5, 0.7], angle=0.123)
    assert h.get_supercell(2).has_time_reversal_symmetry()
    for (side, m) in [(1., 1e-5), (-1., 1e-8)]: # the strong site, the other
        h1 = h.copy()
        h1.add_exchange(lambda r: [0., 0., m*(side*r[0] > 0.)])
        assert not h1.has_time_reversal_symmetry()
