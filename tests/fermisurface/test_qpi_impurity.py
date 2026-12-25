import numpy as np
import pytest

from pyqula import geometry


def _away_from_gamma(q, qpi_q, tol=1e-8):
    mask = np.sum(q * q, axis=1) > tol
    return qpi_q[mask]


def test_clean_supercell_has_no_qpi_weight_away_from_gamma():
    """Physical invariant: with no impurities, the supercell is exactly
    as periodic as the primitive cell, so its real-space LDOS is uniform
    site-to-site and its Fourier transform must vanish at every q except
    Gamma (q=0, the DOS itself). The value is the DOS of the primitive
    cell on the mesh that folds on the one of the supercell, with the
    Lorentzian tails of every band. The levels of this supercell are
    highly degenerate, and at the Dirac point the tails are a large part
    of the LDOS, so a map from part of the spectrum fails both."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    r, ldos_r, q, qpi_q = h.get_qpi_impurity(nsuper=5, impurities=[],
            energies=0.0, nk=2, delta=0.05, write=False)
    assert np.allclose(ldos_r, ldos_r[0], atol=1e-10)  # uniform LDOS
    assert np.max(_away_from_gamma(q, qpi_q)) < 1e-8
    ref = h.get_ldos(e=0.0, nk=10, delta=0.05, nrep=1, write=False)[2]
    assert np.allclose(ldos_r, ref[0], rtol=1e-8)


def test_vacancy_impurity_runs_and_differs_from_onsite_impurity():
    """A vacancy spec (modeled as a strong onsite potential, see
    qpitk.impurity.build_impurity_hamiltonian) should produce a
    different LDOS map than a moderate onsite impurity at the same
    site, not silently do nothing or crash."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    r, ldos_a, q, qpi_a = h.get_qpi_impurity(nsuper=6,
            impurities=[{"position": [0., 0., 0.], "onsite": 0.5}],
            energies=0.3, nk=2, delta=0.2, write=False)
    r, ldos_v, q, qpi_v = h.get_qpi_impurity(nsuper=6,
            impurities=[{"position": [0., 0., 0.], "vacancy": True}],
            energies=0.3, nk=2, delta=0.2, write=False)
    assert np.all(np.isfinite(ldos_v)) and np.all(np.isfinite(qpi_v))
    assert not np.allclose(ldos_a, ldos_v)


def test_vacancy_is_a_removed_site_in_any_unit_of_energy():
    """The LDOS around a vacancy is the one of the lattice without the site,
    from the Green's function of the matrix without its row and column, and
    zero on the vacancy. A common factor t in H, in the energy and in the
    broadening only divides the LDOS by t"""
    from pyqula.qpitk.impurity import build_impurity_hamiltonian
    kw = dict(nsuper=3, impurities=[{"index": 0, "vacancy": True}], nk=1,
            write=False)
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    m = build_impurity_hamiltonian(h, 3, []).get_hk_gen()([0., 0., 0.])
    m = np.array(m.todense())[1:, 1:]
    ldos = -np.diag(np.linalg.inv((0.3 + 0.1j)*np.eye(len(m)) - m)).imag/np.pi
    for t in (1., 2700.):
        d = (t*h).get_qpi_impurity(energies=0.3*t, delta=0.1*t, **kw)[1]*t
        assert np.allclose(d[1:], ldos, rtol=1e-3)
        assert d[0] < 1e-6


def test_impurity_at_a_position_is_on_that_site_of_the_crystal():
    """An impurity at the position of a site of the lattice, plus any lattice
    vector, gives the QPI of an impurity on the same site by its index, for
    an even and an odd supercell. The two sublattices are different here, so
    the impurity on the other one has another map"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    def qpi(nsuper, imp):
        return h.get_qpi_impurity(nsuper=nsuper, energies=0.6, delta=0.1,
                impurities=[{"onsite": 3., **imp}], nk=1, write=False)[3]
    for n in (4, 5):
        ref = [qpi(n, {"index": i}) for i in (0, 1)]
        assert np.max(np.abs(ref[0] - ref[1])) > 1e-2
        for i in (0, 1):
            r = g.r[i] + 7*g.a1 - 3*g.a2
            assert np.allclose(qpi(n, {"position": r}), ref[i], atol=1e-9)


def test_nambu_map_is_the_electron_ldos():
    """STM measures the electron part of the LDOS, and the T-matrix QPI
    takes that part only. A Nambu Hamiltonian with zero pairing is the
    normal state, so its real-space QPI is the normal-state one at a
    positive and at a negative energy, not rho(E)+rho(-E). With pairing,
    the real-space QPI of one impurity on the nk x nk torus (nk=1 on the
    supercell) is the T-matrix QPI on the nk x nk mesh, as in
    test_qpi_tmatrix.test_tmatrix_is_exact_on_the_torus. The whole
    spectrum is kept, so the maps are exact"""
    from pyqula.qpitk import tmatrix
    g = geometry.square_lattice()
    hn = g.get_hamiltonian()
    hn.add_onsite(0.4) # no particle-hole symmetry around zero energy
    hb = hn.copy()
    hb.setup_nambu_spinor() # zero pairing
    n, v = 4, 1.0
    kw = dict(nsuper=n, impurities=[{"index": 0, "onsite": v}],
            nk=1, delta=0.1, write=False)
    (r, dn, q, qn) = hn.get_qpi_impurity(energies=[0.5, -0.5], **kw)
    (r, db, q, qb) = hb.get_qpi_impurity(energies=[0.5, -0.5], **kw)
    assert np.allclose(db, dn, atol=1e-10)
    assert np.allclose(qb, qn, atol=1e-10)
    assert abs(dn[0, 0] - dn[1, 0]) > 0.1 # the two energies differ
    # with pairing, the two QPI routes agree
    hs = hn.copy()
    hs.add_swave(0.2)
    (r, ds, q, qs) = hs.get_qpi_impurity(energies=0.5, **kw)
    b = tmatrix.reciprocal_vectors(g)
    qred = np.linalg.solve(b.T, (q[:, 0:2]/(2*np.pi)).T).T
    qred = np.concatenate([qred, 0*qred[:, :1]], axis=1)
    out = tmatrix.get_qpi_tmatrix(hs, qred, [0.5], nk=n, delta=0.1,
            impurity=v)
    mask = np.linalg.norm(q, axis=1) > 1e-6 # q=0 also holds the clean DOS
    assert np.max(qs[mask]) > 1e-2 # a real signal
    assert np.allclose(out[0][0][mask], qs[mask], rtol=1e-6, atol=1e-9)


def test_an_impurity_with_loss_is_refused():
    """The Hermitian solver of the supercell would drop the loss and return
    the map of the clean system, while the T-matrix sees it"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    for imp in ({"onsite": 0.5 - 0.5j}, {"vacancy": True, "strength": -0.5j}):
        with pytest.raises(ValueError, match="tmatrix"):
            h.get_qpi_impurity(nsuper=3, impurities=[{"index": 0, **imp}],
                    energies=0.4, nk=1, delta=0.2, write=False)
    out = h.get_qpi(mode="tmatrix", impurity=-0.5j, energies=[0.4], nk=6,
            delta=0.2, write=False)
    assert np.max(np.abs(out[2])) > 1e-2
