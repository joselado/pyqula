import numpy as np

from pyqula import geometry


def _away_from_gamma(q, qpi_q, tol=1e-8):
    mask = np.sum(q * q, axis=1) > tol
    return qpi_q[mask]


def test_clean_supercell_has_no_qpi_weight_away_from_gamma():
    """Physical invariant: with no impurities, the supercell is exactly
    as periodic as the primitive cell, so its real-space LDOS is uniform
    site-to-site and its Fourier transform must vanish at every q except
    Gamma (q=0, the DOS itself). num_waves=71 out of 72 sites already
    gets there without growing; qpitk.ldosmap's degenerate-boundary
    guard (see test_ldos_is_independent_of_arpack_starting_vector below)
    is what makes this hold at much smaller num_waves too."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    r, ldos_r, q, qpi_q = h.get_qpi_impurity(nsuper=6, impurities=[],
            energies=0.3, num_waves=71, nk=4, delta=0.2, write=False)
    assert np.allclose(ldos_r, ldos_r[0], atol=1e-10)  # uniform LDOS
    assert np.max(_away_from_gamma(q, qpi_q)) < 1e-8


def test_vacancy_impurity_runs_and_differs_from_onsite_impurity():
    """A vacancy spec (modeled as a strong onsite potential, see
    qpitk.impurity.build_impurity_hamiltonian) should produce a
    different LDOS map than a moderate onsite impurity at the same
    site, not silently do nothing or crash."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    r, ldos_a, q, qpi_a = h.get_qpi_impurity(nsuper=6,
            impurities=[{"position": [0., 0., 0.], "onsite": 0.5}],
            energies=0.3, num_waves=20, nk=2, delta=0.2, write=False)
    r, ldos_v, q, qpi_v = h.get_qpi_impurity(nsuper=6,
            impurities=[{"position": [0., 0., 0.], "vacancy": True}],
            energies=0.3, num_waves=20, nk=2, delta=0.2, write=False)
    assert np.all(np.isfinite(ldos_v)) and np.all(np.isfinite(qpi_v))
    assert not np.allclose(ldos_a, ldos_v)
