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

from pyqula import geometry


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


def test_symmetry_eigenvalues_of_a_supercell():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    hs = h.get_supercell(3)
    assert hs.is_sparse
    assert hs.get_chern_mod_n() == h.get_chern_mod_n()
