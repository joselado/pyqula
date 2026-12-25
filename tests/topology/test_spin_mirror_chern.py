"""Spin Chern number with the occupied states split by the sign of P s_z P
(Prodan), and mirror Chern number with the mirror z -> -z found by the
point-group code (h.get_spin_chern, h.get_mirror_chern).

The spin Chern number the package had, topology.spin_chern, integrates an
s_z-weighted Berry curvature, which is C_up - C_down only while s_z is
conserved; with Rashba coupling it is no longer an integer. The checks here
are the relations the split invariants have to obey with the independent
routes that exist: the s_z-weighted integral where s_z is conserved, the
Z2 invariant (C_s modulo 2) where time reversal holds, and the counting of
copies in a bilayer."""
import numpy as np
import pytest

from testutils import with_semiconductor
from pyqula import geometry
from pyqula import topology
from pyqula.topologytk.topologicalsector import operator_gap


def _kane_mele(rashba=0., mass=0., exchange=0.):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    if rashba:
        h.add_rashba(rashba)
    if mass:
        h.add_sublattice_imbalance(mass)
    if exchange:
        h.add_exchange([0., 0., exchange])
    return h


def test_spin_chern_stays_quantized_with_rashba(tmp_path, monkeypatch):
    """Rashba coupling breaks s_z conservation and the mirror, and C_s is
    still an integer whose parity is the Z2 invariant"""
    monkeypatch.chdir(tmp_path)
    h = _kane_mele(rashba=0.1)
    cs = h.get_spin_chern(nk=16)
    assert np.isclose(cs, 1.)
    assert (-1)**int(round(cs)) == topology.z2_invariant(h, nk=30, nt=30)
    with pytest.raises(ValueError, match="no mirror"):
        h.get_mirror_chern(nk=16)


def test_split_invariants_survive_broken_time_reversal(tmp_path,
                                                      monkeypatch):
    """An out-of-plane exchange field breaks time reversal, so there is no
    Z2 invariant, but it keeps the mirror, and until the gap closes both
    split invariants stay where they were, with a vanishing Chern number"""
    monkeypatch.chdir(tmp_path)
    h = _kane_mele(exchange=0.3)
    assert not h.has_time_reversal_symmetry()
    assert np.isclose(h.get_spin_chern(nk=16), 1.)
    assert np.isclose(h.get_mirror_chern(nk=16), -1.)
    assert np.isclose(h.get_chern(nk=16), 0., atol=1e-8)


@pytest.mark.parametrize("mass,exchange,nks", [
    (0.14, 0.32, (10, 20)),  # came out as a wrong integer, -1
])
def test_split_invariants_refuse_a_metal_between_the_mesh_points(
        tmp_path, monkeypatch, mass, exchange, nks):
    """At half filling these are metals with a small band overlap, and a
    coarse k-mesh misses their Fermi pockets, so the number of occupied
    states is the same on every point of the mesh. The split invariants
    returned a non-integer or a wrong integer there instead of raising"""
    monkeypatch.chdir(tmp_path)
    h = _kane_mele(mass=mass, exchange=exchange)
    h.set_filling(0.5)
    for nk in nks:
        with pytest.raises(ValueError, match="between the points of the"):
            h.get_mirror_chern(nk=nk)
        with pytest.raises(ValueError, match="between the points of the"):
            h.get_spin_chern(nk=nk)


def test_a_metal_is_refused_next_to_a_wider_valley(tmp_path, monkeypatch):
    """The valence band of a semiconductor layer has its top at -0.02 at
    Gamma, in a wide valley, and the one of the Kane-Mele layer reaches
    +0.01 at K, in a narrow one that no point of the mesh of 40 sees above
    zero. It is a metal, and its Chern numbers are not defined"""
    monkeypatch.chdir(tmp_path)
    h = with_semiconductor(_kane_mele(mass=0.4), 0.04, 0.02, shift=0.06)
    with pytest.raises(ValueError, match="between the points of the"):
        h.get_spin_chern(nk=40)


@pytest.mark.parametrize("rashba,exchange,nk", [
    (0.5, 0.6, 20),  # one eigenvalue changes sign over the mesh
    (0.3, 0.1, 10),  # it changes sign between the points of the mesh
])
def test_spin_chern_refuses_a_spin_gap_that_closes(rashba, exchange, nk):
    """With Rashba and exchange the two occupied bands of the honeycomb
    lattice have one state of positive P s_z P in most of the zone and none
    in the rest, checked here by diagonalizing P s_z P by hand. The
    crystal is an insulator and its Chern number is an integer, but the two
    spin halves are not separated, so the spin Chern number is refused"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(rashba)
    h.add_exchange([0., 0., exchange])
    hk = h.get_hk_gen()
    sz = np.diag([1., -1., 1., -1.]) # the order of the basis is site, spin
    npos = set()
    for x in np.arange(40)/40.:
        for y in np.arange(40)/40.:
            es, vs = np.linalg.eigh(np.array(hk([x, y, 0.])))
            w = vs[:, es < 0.]
            assert w.shape[1] == 2 # an insulator
            ls = np.linalg.eigvalsh(np.conjugate(w).T@sz@w)
            npos.add(int(np.sum(ls > 0.)))
    assert npos == {0, 1}
    with pytest.raises(ValueError, match="cannot be split"):
        h.get_spin_chern(nk=nk, write=False)


def test_spin_gap_of_an_island():
    """The gap of P s_z P in a finite system, whose only k-point is Gamma,
    against the diagonalization of P s_z P in the occupied states"""
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian()
    h = h.set_finite_system(n=1)
    h.add_sublattice_imbalance(0.5)
    h.add_rashba(0.5)
    h.add_zeeman([0.1, 0., 0.2])
    es, vs = np.linalg.eigh(np.array(h.get_hk_gen()([0., 0., 0.])))
    w = vs[:, es < 0.]
    sz = np.kron(np.identity(len(es)//2), np.diag([1., -1.]))
    ref = np.min(np.abs(np.linalg.eigvalsh(np.conjugate(w).T@sz@w)))
    assert h.dimensionality == 0 and ref < 0.99  # s_z is not conserved
    assert np.isclose(operator_gap(h, "sz"), ref)


def test_green_curvature_refuses_a_sector():
    """Each spin of the Kane-Mele model has a Chern number +1 or -1 in the
    Wilson mode. The curvature of the Green's function takes all the occupied
    states, whose Chern number is zero, so it refuses the sector"""
    from pyqula import topology
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(0.1)
    op = h.get_operator("sz")
    kw = dict(operator=op, nk=6, write=False)
    cs = [topology.get_chern_operator_sector(h, sector=s, **kw)
          for s in (1., -1.)]
    assert np.allclose(np.abs(cs), 1.) and np.isclose(np.sum(cs), 0.)
    for f in (topology.get_chern_operator_sector,
              topology.get_berry_curvature_operator_sector):
        with pytest.raises(ValueError, match="sector"):
            f(h, mode="Green", **kw)


def test_a_sector_that_does_not_exist_has_no_chern_number():
    """The eigenvalues of s_z are +1 and -1, so sector=0.5 holds no state and
    its Chern number would be a zero. In a fully polarized magnet the sector
    of the empty spin exists, and its Chern number is zero"""
    kw = dict(operator="sz", nk=6, write=False)
    with pytest.raises(ValueError, match="eigenvalue"):
        topology.get_chern_operator_sector(_kane_mele(), sector=0.5, **kw)
    h = _kane_mele(exchange=10.)
    cs = [topology.get_chern_operator_sector(h, sector=s, **kw)
          for s in (1., -1.)]
    assert np.allclose(cs, 0., atol=1e-6)


def test_split_invariants_refuse_a_dirac_point():
    """The bands of graphene touch at K, so no state is separated as occupied
    and there is no split Chern number: a rotation of the spin by pi would
    also change its sign. The mesh of nk=9 has the point K"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    for f in (h.get_spin_chern, h.get_mirror_chern):
        with pytest.raises(ValueError):
            f(nk=9)
