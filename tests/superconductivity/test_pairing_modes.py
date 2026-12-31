import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import pairing


def test_every_advertised_pairing_mode_builds_a_bdg_hamiltonian():
    """Every name the mode dispatch advertises must actually build a pairing.
    "deltaud" was listed and dispatched to a function that does not exist, so
    it raised NameError -- and the self-diagnosing error of the else-branch
    pointed the user straight back at the list it was in. The invariant asked
    of each mode is the defining property of a BdG Hamiltonian: H(k) is
    Hermitian and its spectrum is particle-hole symmetric, E_n(k) = -E_n(-k)."""
    g = geometry.honeycomb_lattice()
    k = np.array([0.137, 0.291, 0.])
    assert len(pairing.pairing_modes) > 0
    for mode in pairing.pairing_modes:
        h = g.get_hamiltonian()
        h.add_pairing(delta=0.3, mode=mode, d=[0., 0., 1.])
        hk = h.get_hk_gen()
        m1 = np.array(hk(k))
        assert np.max(np.abs(m1 - np.conjugate(m1.T))) < 1e-10, mode
        e1 = np.sort(np.linalg.eigvalsh(m1))
        e2 = np.sort(np.linalg.eigvalsh(np.array(hk(-k))))
        assert np.max(np.abs(e1 + e2[::-1])) < 1e-10, mode


# particle-hole operator tau_y sigma_y in the per-site Nambu order
# (e_up, e_dn, h_dn, -h_up)
_U4 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]],
               dtype=complex)


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


@pytest.mark.parametrize("lattice", [geometry.honeycomb_lattice])
def test_every_pairing_mode_obeys_fermi_antisymmetry(lattice):
    """The spectrum check above cannot see a pairing that breaks Fermi
    antisymmetry: an odd spin-singlet gives E(k) = -E(-k) all the same. The
    defining identity is on the matrix, U H_R^* U^dag = -H_R for every
    real-space block. The part of a BdG matrix that breaks it adds only a
    constant to the many-body Hamiltonian, yet it shows up in the BdG
    spectrum: "swavez" on a single site with mu=0.4 and delta=0.3 gave a gap
    of 0.5 where exact diagonalization of the many-body operator gives 0.4,
    no pairing at all. "haldane", "antihaldane", "swavez" and "SnnAB" (on a
    lattice that is not bipartite) failed this and were removed."""
    for mode in pairing.pairing_modes:
        h = lattice().get_hamiltonian()
        h.add_onsite(0.3)
        h.add_rashba(0.2)
        h.add_zeeman([0.1, -0.2, 0.3])
        try:
            h.add_pairing(delta=0.3, mode=mode, d=[0.3, -0.5, 0.8])
        except ValueError:  # only a sublattice-resolved mode may refuse
            assert not h.geometry.has_sublattice, mode
            continue
        dd = h.get_multihopping().get_dict()
        n = h.intra.shape[0]//4
        U = np.kron(np.identity(n), _U4)
        for key in dd:
            m = _dense(dd[key])
            assert np.max(np.abs(U@np.conj(m)@U.T + m)) < 1e-12, (mode, key)


@pytest.mark.parametrize("lattice", [geometry.square_lattice,
                                     geometry.kagome_lattice])
@pytest.mark.parametrize("mode", ["swaveA"])
def test_sublattice_modes_need_a_sublattice(lattice, mode):
    """The mode pairs the sites labeled +1. The square lattice has no labels,
    and the three sublattices of the kagome lattice are labeled 0,1,2, where
    +1 is not the first of two sublattices"""
    for g in [lattice(), lattice().supercell(2)]:
        h = g.get_hamiltonian()
        with pytest.raises(ValueError, match="sublattice"):
            h.add_pairing(delta=0.2, mode=mode)


def test_sublattice_modes_pair_one_sublattice_on_honeycomb():
    """Control for the guard above: on a bipartite lattice swaveA pairs the
    A sites only, and swaveB the B sites only"""
    from pyqula.sctk.extract import extract_singlet_pairing
    g = geometry.honeycomb_lattice()
    for mode, sub in [("swaveA", 1.), ("swaveB", -1.)]:
        h = g.get_hamiltonian()
        h.add_pairing(delta=0.2, mode=mode)
        ud = np.diag(extract_singlet_pairing(h.intra))
        assert np.allclose(ud, 0.2*(np.array(g.sublattice) == sub)), mode


def test_inplane_harmonics_leave_the_vertical_bonds_of_a_cubic_lattice():
    """The angular modes are harmonics of the angle in the xy plane, and a
    bond along z has none, so on the cubic lattice they give the gap of the
    square lattice at every kz: 2 delta (cos kx - cos ky) for dx2y2, which
    changes sign under C4, and 2 delta |sin kx + i sin ky| for chiral_pwave.
    The extended s-wave (L=0) keeps the vertical bonds"""
    delta = 0.1
    def gap(mode, k): # the up-dn block of H(k), 1x1
        h = geometry.cubic_lattice().get_hamiltonian()
        h.add_pairing(delta=delta, mode=mode, d=[0., 0., 1.])
        return _dense(h.get_hk_gen()(np.array(k)))[0, 2]
    for k in [(0.125, 0.125, 0.), (0.1, 0.23, 0.3), (-0.23, 0.1, 0.3)]:
        (cx, cy, cz) = np.cos(2*np.pi*np.array(k))
        (sx, sy, sz) = np.sin(2*np.pi*np.array(k))
        for mode in ["dx2y2", "chiral_dwave", "nodal_dwave"]:
            assert abs(gap(mode, k) - 2*delta*(cx - cy)) < 1e-12, (mode, k)
        assert abs(abs(gap("chiral_pwave", k)) - 2*delta*abs(sx + 1j*sy)) < 1e-12
        assert abs(gap("extended_swave", k) - 2*delta*(cx + cy + cz)) < 1e-12


def test_chiral_dwave_is_dx2y2_plus_i_dxy():
    """dx2y2 and dxy are cos(2 phi) and sin(2 phi), both real, so
    dx2y2 + i dxy is the chiral state exp(2 i phi)"""
    def bloch(pairings):
        h = geometry.triangular_lattice().get_hamiltonian()
        for (mode, delta) in pairings:
            h.add_pairing(mode=mode, delta=delta)
        return _dense(h.get_hk_gen()([0.13, 0.29, 0.]))
    m = bloch([("dx2y2", 0.3), ("dxy", 0.3j)])
    assert np.allclose(m, bloch([("chiral_dwave", 0.3)]), atol=1e-12)
