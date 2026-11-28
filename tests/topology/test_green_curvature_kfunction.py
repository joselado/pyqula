"""The Green's-function Berry curvature, topologytk.green.berry_green_kfunction,
which every mode="Green" and operator= route of topology.py goes through.

Three invariants: the integrand with one inversion per energy equals the
older four-inversion berry_green on the same contour; the result does not
change when the Hamiltonian is multiplied by a number (the contour starts
from the spectrum at each k, it used to start at a fixed -10); and a sparse
Hamiltonian gives the same number as its dense copy (it used to raise)."""
import numpy as np
import pytest

from pyqula import geometry, topology, klist, limits
from pyqula.topologytk import green


def _haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.2)
    h.add_onsite(0.05)
    return h


def _valley_model():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    return h


@pytest.mark.parametrize("model,op", [(_haldane, None),
                                      (_valley_model, "valley")])
def test_one_inversion_integrand_equals_berry_green(model, op):
    """Same contour (emin=-10), same quad, same delta. The curvature is close
    to zero at most k, so the difference is measured against the largest
    |b| of the set: measured 3.7e-7 (Haldane) and 8.7e-7 (valley) of it at
    delta=1e-4 and 1e-3."""
    h = model()
    operator = topology.get_operator(h, op)
    delta = 1e-4
    f = h.get_gk_gen(delta=delta)
    def gI(e=0., k=[0., 0., 0.]): return f(e=e, k=k, inv=True)
    fk = green.berry_green_kfunction(h, delta=delta, operator=operator)
    ks = klist.kmesh(2, nk=8)
    old = np.array([green.berry_green(f, k=k, operator=operator, gI=gI)
                    for k in ks])
    new = np.array([fk(k, emin=-10.) for k in ks])
    assert np.max(np.abs(old - new)) < 1e-5*np.max(np.abs(old))


@pytest.mark.parametrize("model,kw", [(_haldane, dict(mode="Green")),
                                      (_valley_model, dict(operator="valley"))])
def test_green_chern_does_not_change_with_the_energy_scale(model, kw):
    """h*6 reaches -17.7, below the old fixed start of the contour at -10,
    and gave 0.978 against 0.99997. Measured now at nk=10: 0.999974 and
    1.000070 (Haldane), 0.564101 and 0.564208 (valley weighted), so 1e-4,
    the fixed delta against a gap six times larger. Only the Haldane case
    catches the old start at -10 (0.022); the valley-weighted number moved
    by 3.4e-4 there, inside the tolerance, and is here for the operator
    path."""
    h = model()
    c1 = topology.chern(h, nk=10, write=False, **kw)
    c6 = topology.chern(h*6., nk=10, write=False, **kw)
    assert abs(c1 - c6) < 1e-3


@pytest.mark.parametrize("model,kw", [(_haldane, dict(mode="Green")),
                                      (_valley_model, dict(operator="valley"))])
def test_green_chern_of_a_sparse_hamiltonian_equals_its_dense_copy(model, kw):
    """get_supercell returns a sparse Hamiltonian, whose Green's function
    generator returns an Operator; both calls used to raise (TypeError for
    the valley operator, ValueError in mode='Green'). Measured difference
    0.0: the route works on a dense copy."""
    hs = model().get_supercell(2)
    assert hs.is_sparse
    hd = hs.copy()
    hd.turn_dense()
    cs = hs.get_chern(nk=6, write=False, **kw)
    cd = hd.get_chern(nk=6, write=False, **kw)
    assert abs(cs - cd) < 1e-10
    assert abs(cs) > 0.5 # a non-trivial number, not two zeros


def test_green_curvature_with_degenerate_levels():
    """At the Dirac point of the massless model all the levels coincide and
    the bandwidth is 1e-16, not zero; the contour must still start below
    the pole, and the curvature there is zero."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(-0.3)
    m = h.get_hk_gen()(np.array([1/3., 1/3., 0.]))
    assert green.contour_start(m) < -1.2 # -0.3 minus a margin of 1
    fk = green.berry_green_kfunction(h, delta=0.)
    assert abs(fk([1/3., 1/3., 0.])) < 1e-8


def test_green_curvature_refuses_a_matrix_too_large_to_invert(monkeypatch):
    hs = _haldane().get_supercell(2)
    monkeypatch.setattr(limits, "densedimension", 4)
    with pytest.raises(ValueError, match="densedimension"):
        green.berry_green_kfunction(hs, delta=1e-4)


def test_green_curvature_is_zero_where_nothing_is_occupied():
    """Shifted above zero, the model has no occupied state at any k, and
    the function returns zero without integrating."""
    h = _haldane()
    h.add_onsite(10.)
    fk = green.berry_green_kfunction(h, delta=1e-4)
    assert fk([0.1, 0.2, 0.]) == 0.0
