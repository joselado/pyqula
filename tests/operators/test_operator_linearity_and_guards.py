import numpy as np
import pytest
from scipy.sparse import identity, kron, diags

from pyqula import geometry, operators


def _honeycomb(has_spin=False):
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)


@pytest.mark.parametrize("name", ["ipr", "velocity"])
def test_state_dependent_operators_are_not_linear(name):
    """ipr and the 2d velocity |<v>| depend on the state they act on"""
    assert not _honeycomb().get_operator(name).linear


def test_berry_operator_is_linear_at_fixed_energy():
    """B(k,e) is linear at a fixed energy; applied to a matrix it needs e"""
    h = _honeycomb()
    op = h.get_operator("berry")
    assert op.linear and op.energy_dependent
    with pytest.raises(ValueError, match="energy"):
        op(np.identity(h.intra.shape[0]), k=[0.1, 0.2, 0.])


def test_velocity_1d_stays_linear():
    """In 1d the velocity is the matrix dH/dk applied to the state"""
    h = geometry.chain().get_hamiltonian()
    assert h.get_operator("velocity").linear


@pytest.mark.parametrize("name", ["ipr", "velocity"])
def test_fermi_surface_full_mode_agrees_with_eigen(name):
    """With linear=True the full (Green's function) mode applied the
    operator to the Green's function: ipr gave 100487 instead of 51.5"""
    h = _honeycomb()
    out = [h.get_fermi_surface(e=0.5, nk=8, delta=0.2, operator=name,
                               mode=mode, write=False)[-1]
           for mode in ["eigen", "full"]]
    assert np.allclose(out[0], out[1])


def test_nonlinear_operator_refuses_a_matrix():
    """The kdos in Green's function mode times "ipr" was 300 times too
    large, with no error"""
    h = _honeycomb()
    with pytest.raises(ValueError, match="not linear"):
        h.get_kdos_bands(operator="ipr", mode="green", delta=0.2, nk=3,
                         energies=np.linspace(-1, 1, 3), write=False)
    op = h.get_operator("ipr")
    w = np.ones(h.intra.shape[0])/np.sqrt(h.intra.shape[0])
    assert np.allclose(op(w), np.sum(np.abs(w)**4)*w)  # one state is fine


def test_operator_of_another_dimension_is_named():
    """An operator built before setup_nambu_spinor() has half the
    dimension, and failed with a bare matmul error"""
    h = _honeycomb(has_spin=True)
    sz = h.get_operator("sz")
    h.setup_nambu_spinor()
    with pytest.raises(ValueError, match="setup_nambu_spinor"):
        h.get_bands(operator=sz, nk=4, write=False)
    with pytest.raises(ValueError, match="setup_nambu_spinor"):
        h.get_operator(sz.get_matrix())


def test_wavefunction_callable_gets_a_clear_error():
    """A callable is a function of the position; f(w,k) has to be wrapped"""
    h = _honeycomb()
    f = lambda w, k=None: 2.*w
    with pytest.raises(TypeError, match=r"operators\.Operator\(f\)"):
        h.get_operator(f)
    (k, e, c) = h.get_bands(operator=operators.Operator(f), nk=4,
                            write=False)
    assert np.allclose(c, 2.)


def test_valley_spin_matrix_operator_in_0d():
    """In 0d get_valley returns a matrix, which was then called"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    n = h.intra.shape[0]
    v = operators.get_valley(h, projector=True)
    m = np.random.random((n, n))
    sz = operators.get_sz(h)
    out = operators.get_matrix_operator(h, "sz_valley")(m)
    assert np.allclose(out, v@m@sz)
    assert np.allclose(operators.get_matrix_operator(h, "valley")(m), v@m)


def test_vev_operator_takes_a_raw_matrix():
    h = _honeycomb(has_spin=True)
    h.setup_nambu_spinor()
    sz = operators.get_sz(h)
    a = operators.vev_operator(h, sz).get_matrix()
    b = operators.vev_operator(h, operators.Operator(sz)).get_matrix()
    assert np.allclose(a.toarray(), b.toarray())


def test_sum_of_matrix_operators():
    h = _honeycomb(has_spin=True)
    a, b = h.get_operator("sx"), h.get_operator("sz")
    c = a + b
    w = np.random.random(h.intra.shape[0])
    assert np.allclose(c(w), a(w) + b(w))
    assert np.allclose(c.get_matrix().toarray(),
                       (a.get_matrix() + b.get_matrix()).toarray())


def test_correlator_is_sparse():
    h = _honeycomb(has_spin=True)
    op = h.get_operator("correlator", i=0, j=1)
    m = op.get_matrix()
    assert m.nnz == 2  # one entry for each spin
    assert m[0, 2] == 1. and m[1, 3] == 1.


@pytest.mark.parametrize("spin,nambu", [(False, False), (True, False),
                                        (True, True)])
def test_site_diagonal_operators(spin, nambu):
    """The diagonal builders, against a kron over the site components"""
    g = geometry.honeycomb_zigzag_ribbon(3)
    h = g.get_hamiltonian(has_spin=spin)
    if nambu: h.setup_nambu_spinor()
    rep = h.intra.shape[0]//len(g.r)

    def ref(values):
        return kron(diags(np.asarray(values, dtype=np.complex128)),
                    identity(rep)).toarray()
    s = np.asarray(g.sublattice, dtype=float)
    cases = [(operators.get_position(h, mode="y"), g.y),
             (operators.get_rop(h, lambda r: r[1]**2), g.y**2),
             (operators.get_sublattice(h, mode="both"), s),
             (operators.get_sublattice(h, mode="A"), (s+1.)/2.),
             (operators.get_sublattice(h, mode="B"), (1.-s)/2.),
             (operators.interface1d(h, cut=1.), 1.*(np.abs(g.y) < 1.))]
    for (m, values) in cases:
        assert np.allclose(m.toarray(), ref(values))


@pytest.mark.parametrize("g,coordinate", [
    (geometry.honeycomb_lattice(), "z coordinate"),
    (geometry.chain(), "y coordinate")])
def test_bulk_of_a_system_with_no_width_raises(g, coordinate):
    """A monolayer has no extent along z, a chain none along y: the bulk
    operator divided by zero, made every site bulk and the edge zero"""
    h = g.get_hamiltonian()
    for name in ["bulk", "edge"]:
        with pytest.raises(ValueError, match=coordinate):
            h.get_operator(name)


def test_bulk_and_edge_of_a_ribbon():
    h = geometry.honeycomb_zigzag_ribbon(6).get_hamiltonian()
    b = h.get_operator("bulk").get_matrix().toarray()
    e = h.get_operator("edge").get_matrix().toarray()
    assert np.allclose(b + e, np.identity(h.intra.shape[0]))
    assert 0 < np.trace(e).real < h.intra.shape[0]
