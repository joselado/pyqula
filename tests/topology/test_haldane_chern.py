from pyqula import geometry
from pyqula import topology


def test_haldane_chern_number_is_quantized(tmp_path, monkeypatch):
    """The Chern number of the Haldane model must be an integer: zero with a
    gap opened by a sublattice imbalance (time-reversal symmetric), and
    nonzero with one opened by the Haldane flux."""
    monkeypatch.chdir(tmp_path)  # topology.chern writes *.OUT files to cwd
    g = geometry.honeycomb_lattice()
    g = g.get_supercell(2)

    h_trivial = g.get_hamiltonian()
    h_trivial.add_sublattice_imbalance(0.5)
    c_trivial = topology.chern(h_trivial, nk=8)
    assert abs(round(c_trivial) - c_trivial) < 1e-6
    assert round(c_trivial) == 0

    h_topological = g.get_hamiltonian()
    h_topological.add_haldane(0.2)
    c_topological = topology.chern(h_topological, nk=8)
    assert abs(round(c_topological) - c_topological) < 1e-6
    assert round(c_topological) != 0


def test_two_spins_have_twice_the_chern_number_at_a_small_gap():
    """The Haldane term is the same for both spins, so the spinful crystal
    has twice the Chern number of one spin on any mesh. At a small gap the
    flux of each spin through the plaquette at the Dirac point is close to
    pi, and the flux of the two together is above it"""
    for t2 in (0.01, -0.01, 0.005):
        c = []
        for has_spin in (False, True):
            h = geometry.honeycomb_lattice().get_hamiltonian(
                has_spin=has_spin)
            h.add_haldane(t2)
            c.append(h.get_chern(write=False))
        assert abs(abs(c[0]) - 1.) < 1e-6
        assert abs(c[1] - 2.*c[0]) < 1e-6
