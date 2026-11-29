import numpy as np

from pyqula import geometry
from pyqula import specialhamiltonian


def _flux_spectrum(n=4, m=1, nk=41):
    """Sorted band energies of specialhamiltonian.flux2d, which puts m flux
    quanta through an n-cell supercell of a honeycomb lattice by a Peierls
    substitution."""
    g = geometry.honeycomb_lattice()
    h = specialhamiltonian.flux2d(g, n=n, m=m)
    (k, e) = h.get_bands(nk=nk)
    return np.sort(np.array(e))


def test_flux2d_spectrum_is_chiral_and_time_reversal_symmetric(tmp_path,
                                                                monkeypatch):
    """Two exact symmetries of a Peierls-substituted bipartite lattice.

    The Peierls phases sit on the bonds, which all connect the two
    sublattices, so the chiral symmetry survives the field and the spectrum
    stays symmetric under E -> -E. That symmetry is the whole content of the
    old sum(e) reference (sum(e) = sum_k Tr H(k) = 0), and it holds for
    every flux, every supercell and every hopping -- so the old assertion
    saw nothing about the field. Asserted here directly, next to the second
    symmetry it does *not* imply: reversing the field leaves the spectrum
    unchanged."""
    monkeypatch.chdir(tmp_path)  # get_bands writes BANDS.OUT to cwd
    e = _flux_spectrum(n=4, m=1)
    assert np.allclose(e, -e[::-1], atol=1e-9)
    assert np.allclose(e, _flux_spectrum(n=4, m=-1), atol=1e-9)


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def test_flux2d_is_a_uniform_field_periodic_on_the_cell():
    """flux2d used to pass B = 2 pi m/(a2)_y to add_peierls, whose gauge is
    not periodic on the cell, so H(k) was not Hermitian (max|H-H^dag| of
    0.86 at n=4). Now H(k) is Hermitian, and the field is uniform on every
    hexagon: the rectangular cell holds two hexagons, so m+2n flux quanta
    put one more quantum through each hexagon of the supercell and leave
    the spectrum unchanged."""
    g = geometry.honeycomb_lattice()
    for (n, m) in [(4, 1), (4, 2), (6, 1)]:
        h = specialhamiltonian.flux2d(g, n=n, m=m)
        h2 = specialhamiltonian.flux2d(g, n=n, m=m + 2*n)
        for k in ([0.13, 0.37, 0.], [0.71, 0.29, 0.]):
            hk = _hk(h, k)
            assert np.max(np.abs(hk - hk.conj().T)) < 1e-12
            assert np.allclose(np.linalg.eigvalsh(hk),
                               np.linalg.eigvalsh(_hk(h2, k)), atol=1e-10)
    # no field: the supercell refolds the pristine bands, of half-width 3t
    e0 = np.linalg.eigvalsh(_hk(specialhamiltonian.flux2d(g, n=4, m=0),
                                [0., 0., 0.]))
    assert np.isclose(np.max(np.abs(e0)), 3.0, atol=1e-6)


def test_flux2d_has_two_zero_modes_per_flux_quantum_at_low_flux():
    """the n=0 Landau level of graphene holds one state per flux quantum
    and valley"""
    g = geometry.honeycomb_lattice()
    h = specialhamiltonian.flux2d(g, n=40, m=1)
    e = np.sort(np.abs(np.linalg.eigvalsh(_hk(h, [0.13, 0.37, 0.]))))
    assert e[1] < 1e-6
    assert e[2] > 0.2
