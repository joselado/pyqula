import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import pairing


@pytest.mark.parametrize("mode", pairing.get_pairing_modes())
def test_every_pairing_mode_refuses_an_unknown_keyword(mode):
    """swave, px, snn and C3nn dropped the keyword bag, so a typo such as
    detla=0.3 added no pairing at all and raised nothing. Every registered
    mode must refuse a keyword it does not use, and name it"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(TypeError, match="detla"):
        h.add_pairing(delta=0.3, mode=mode, detla=0.3)


def _anomalous(h):
    """Every electron-hole block of a BdG Hamiltonian, as dense arrays"""
    out = []
    for m in h.get_multihopping().get_dict().values():
        m = np.array(m.todense()) if hasattr(m, "todense") else np.array(m)
        n = m.shape[0]//4
        idx_e = [4*i + s for i in range(n) for s in (0, 1)]
        idx_h = [4*i + s for i in range(n) for s in (2, 3)]
        out.append(m[np.ix_(idx_e, idx_h)])
    return out


@pytest.mark.parametrize("pair", [("px", "pwave"), ("C3nn", "chiral_pwave")])
def test_triplet_modes_follow_the_d_vector(pair):
    """px and C3nn kept their d-vector along z whatever d was. With the
    d-vector honoured, rotating d from z to x must change the pairing,
    and C3nn is the chiral p-wave of the first shell"""
    mode, ref = pair
    g = geometry.triangular_lattice()
    blocks = dict()
    for d in ([0., 0., 1.], [1., 0., 0.]):
        h = g.get_hamiltonian()
        h.add_pairing(delta=0.3, mode=mode, d=d)
        blocks[tuple(d)] = _anomalous(h)
    zz = np.concatenate([b.ravel() for b in blocks[(0., 0., 1.)]])
    xx = np.concatenate([b.ravel() for b in blocks[(1., 0., 0.)]])
    assert np.max(np.abs(zz - xx)) > 1e-3
    # with d along z the weight is the one these modes always had, dx (px)
    # or exp(i phi) (C3nn) times tau_z on the first shell
    df = pairing.pairing_generator(g.get_hamiltonian(), delta=1.0, mode=mode,
                                   d=[0., 0., 1.])
    tauz = np.diag([1., -1.])
    r1 = np.zeros(3)
    for phi in np.linspace(0., 2.*np.pi, 6, endpoint=False):
        r2 = -np.array([np.cos(phi), np.sin(phi), 0.]) # r1 - r2 at angle phi
        old = (np.cos(phi) if mode == "px" else np.exp(1j*phi))*tauz
        assert np.max(np.abs(df(r1, r2) - old)) < 1e-12, (mode, phi)
        assert np.max(np.abs(df(r1, 1.5*r2))) == 0. # first shell only
    if mode == "C3nn":
        h1 = g.get_hamiltonian()
        h1.add_pairing(delta=0.3, mode=mode, d=[1., 0., 0.])
        h2 = g.get_hamiltonian()
        h2.add_pairing(delta=0.3, mode=ref, d=[1., 0., 0.])
        k = np.array([0.13, 0.27, 0.])
        assert np.max(np.abs(h1.get_hk_gen()(k) - h2.get_hk_gen()(k))) < 1e-12


def _shell_amplitudes(mode, nn):
    """Largest pairing on the first and on the second neighbor shell of a
    finite triangular flake"""
    g = geometry.triangular_lattice().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_pairing(delta=0.2, mode=mode, nn=nn)
    m = np.array(h.intra.todense()) if hasattr(h.intra, "todense") \
        else np.array(h.intra)
    r = np.array(g.r)
    d1, d2 = g.get_neighbor_distances(n=2)[:2]
    a1, a2 = 0., 0.
    for i in range(len(r)):
        for j in range(len(r)):
            dij = np.linalg.norm(r[i] - r[j])
            v = np.max(np.abs(m[4*i:4*i+2, 4*j+2:4*j+4]))
            if abs(dij - d1) < 1e-3: a1 = max(a1, v)
            if abs(dij - d2) < 1e-3: a2 = max(a2, v)
    return a1, a2


@pytest.mark.parametrize("mode", ["extended_swave", "triplet", "pwave",
                                  "chiral_pwave"])
def test_second_shell_pairing(mode):
    """With nn=2, extended_swave stopped with 'multiple values for keyword
    nn' and triplet, pwave and chiral_pwave with 'unexpected keyword nn'.
    The pairing now sits on the second shell and nowhere else"""
    a1, a2 = _shell_amplitudes(mode, 2)
    assert a2 > 1e-3 and a1 < 1e-12, (mode, a1, a2)


@pytest.mark.parametrize("mode", ["px", "snn", "C3nn", "swaveA", "swaveB",
                                  "swavesublattice"])
def test_modes_without_a_shell_refuse_nn(mode):
    """px, snn and C3nn are first-neighbor pairings by definition and
    swaveA, swaveB and swavesublattice are onsite; nn=2 was ignored by all
    of them, which stayed on their own shell"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    with pytest.raises(TypeError, match="nn"):
        h.add_pairing(delta=0.3, mode=mode, nn=2)
