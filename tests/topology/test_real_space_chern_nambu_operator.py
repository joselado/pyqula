"""real_space_chern(operator=) on a Nambu flake, against h.get_chern(operator=).

A helical p-wave superconductor on the square lattice (an in-plane d-vector,
first neighbors) conserves the spin: spin up pairs as p_x - i p_y and spin
down as p_x + i p_y, so each spin sector is a chiral p-wave superconductor,
with Chern numbers -1 and +1 inside the band (|mu| < 4) and 0 outside. The
two sectors are labelled by sigma_z tau_z, diag(1,-1,-1,1) on the Nambu
spinor (c_up, c_dn, c^dag_dn, -c^dag_up) of every site, so the Chern number
weighted by sigma_z tau_z is C_up - C_dn = -2 for mu = -2, the total one is
0, and the one weighted by the physical spin "sz" is 0 as well.

The k-space route weights the Berry curvature of the infinite crystal by the
operator, the real-space route weights the local marker of a finite flake by
it, so the two are independent. The bulk marker of the flake approaches the
k-space number as the flake grows: -1.47, -1.82 and -1.95 for L = 12, 16 and
20 at mu = -2, against -2.006 on the nk = 20 mesh.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import topology
from pyqula.operators import Operator
from pyqula.sctk.dvector import dvector2delta


def _helical(r1, r2):
    """first-neighbor helical p-wave, d(dr) = i*(dr_x, dr_y, 0)"""
    dr = r1 - r2
    if abs(dr.dot(dr) - 1.) < 1e-4:
        d = dvector2delta([dr[0], dr[1], 0.])
        return 1j*np.array([[d[2], d[0]], [d[1], -d[2]]], dtype=complex)
    return np.zeros((2, 2), dtype=complex)


def _helical_pwave(g, mu):
    h = g.get_hamiltonian()
    h.add_onsite(-mu)
    h.add_pairing(mode=_helical, delta=0.3)
    return h


def _sz_tz(h):
    """sigma_z tau_z, built from the spin and the electron and hole
    projectors of h, so that it follows the ordering of any cell"""
    sz = h.get_operator("sz").get_matrix()
    tz = h.get_operator("electron").get_matrix() \
            - h.get_operator("hole").get_matrix()
    m = sz@tz
    return Operator(m.toarray() if hasattr(m, "toarray") else np.asarray(m))


def _flake(L, mu):
    g = geometry.square_lattice().get_supercell(L)
    g.dimensionality = 0 # an open square flake
    return _helical_pwave(g, mu)


def _bulk(h, c, L):
    """mean marker over the central sites of the flake"""
    r = np.array(h.geometry.r)
    r = r - np.mean(r, axis=0)
    core = np.max(np.abs(r[:, :2]), axis=1) < L/6.
    assert core.sum() >= 16
    return np.mean(np.array(c)[core])


def test_the_operator_is_sigma_z_tau_z_in_the_unit_cell():
    h = _helical_pwave(geometry.square_lattice(), -2.)
    m = np.asarray(_sz_tz(h).get_matrix())
    assert np.allclose(m, np.diag([1., -1., -1., 1.]))


@pytest.mark.slow
@pytest.mark.parametrize("mu", [-2., 2.])
def test_the_spin_sector_marker_of_a_flake_matches_k_space(mu):
    hk = _helical_pwave(geometry.square_lattice(), mu)
    ck = hk.get_chern(operator=_sz_tz(hk), nk=20)
    assert abs(ck - 2.*np.sign(mu)) < 2e-2 # C_up - C_dn, -2 at mu = -2
    L = 16
    h = _flake(L, mu)
    (_, c) = topology.real_space_chern(h, operator=_sz_tz(h), write=False)
    marker = _bulk(h, c, L)
    assert abs(marker - ck) < 0.25, (marker, ck) # -1.82 at L = 16
    assert np.sign(marker) == np.sign(ck)
    # the total and the physical-spin weighted numbers vanish in both routes
    assert abs(hk.get_chern(nk=20)) < 1e-6
    assert abs(hk.get_chern(operator="sz", nk=20)) < 1e-6
    (_, c0) = topology.real_space_chern(h, write=False)
    # on the flake it is zero up to its size, 1e-3 at L = 16
    assert abs(_bulk(h, c0, L)) < 1e-2
    # the equal-spin pairing does not conserve the physical spin, so the
    # real-space marker refuses it
    with pytest.raises(ValueError, match="does not commute"):
        topology.real_space_chern(h, operator=h.get_operator("sz"),
                write=False)


def test_the_spin_sector_marker_vanishes_outside_the_band():
    """mu = -5 is below the band, a trivial superconductor in both routes"""
    hk = _helical_pwave(geometry.square_lattice(), -5.)
    assert abs(hk.get_chern(operator=_sz_tz(hk), nk=20)) < 1e-5
    L = 12
    h = _flake(L, -5.)
    (_, c) = topology.real_space_chern(h, operator=_sz_tz(h), write=False)
    assert abs(_bulk(h, c, L)) < 1e-3 # 4e-5 at L = 12
