"""get_vev and get_magnetization take the site profile from the row sums of
A*dm, O(nnz) per operator. Here they are checked against the trace with
one projector per site, Tr(rho P_i A), through spectrum.ev."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import operators
from pyqula import spectrum


def _hamiltonian(nambu):
    g = geometry.honeycomb_lattice().get_supercell(2)
    g.dimensionality = 0 # an 8-site island
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.3)
    h.add_zeeman([0.1, 0.2, 0.3])
    h.add_onsite(0.2)
    if nambu: h.add_swave(0.2)
    return h


def _with_site_projectors(h, name):
    """Tr(rho P_i A) on every site i, A the operator get_vev contracts"""
    op = operators.vev_operator(h, h.get_operator(name))
    idx = [operators.index(h, n=[i]) for i in range(len(h.geometry.r))]
    if op is None: ops = [o.get_matrix() for o in idx]
    else: ops = [(o*op).get_matrix() for o in idx]
    return spectrum.ev(h, operator=ops, nk=1).real


@pytest.mark.parametrize("nambu", [False, True])
def test_get_vev_is_the_trace_with_one_projector_per_site(nambu):
    h = _hamiltonian(nambu)
    for name in [None, "sx", "sy", "sz"]:
        ref = _with_site_projectors(h, name)
        out = h.get_vev(name, nk=1)
        assert out.shape == (len(h.geometry.r),)
        assert np.max(np.abs(out-ref)) < 1e-12
        assert np.max(np.abs(ref)) > 1e-3 # not a trivial zero


@pytest.mark.parametrize("nambu", [False, True])
def test_get_magnetization_is_the_three_site_resolved_vevs(nambu):
    h = _hamiltonian(nambu)
    m = h.get_magnetization(nk=1)
    ref = np.array([_with_site_projectors(h, s) for s in ["sx", "sy", "sz"]]).T
    assert np.max(np.abs(m-ref)) < 1e-12
