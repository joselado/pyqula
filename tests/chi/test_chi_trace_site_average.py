"""The trace mode of chiAB_q gives the mean over the site projectors.

With the default site projectors, chiAB_q(mode="trace") (the mode of
h.get_chi) averages the products of the projected matrix elements over the
sites before the Lindhard sum, which is linear in them; passing the same
projectors as projs= runs the sum once per projector instead. The two must
agree to roundoff, here for the sz response of a spinful supercell."""
import numpy as np
import pytest

from pyqula import geometry, operators
from pyqula.chitk import gridchi
from pyqula.chitk.chiAB import chiAB_q


def _spinful():
    h = geometry.honeycomb_lattice().get_supercell(2).get_hamiltonian(
        has_spin=True)
    h.add_onsite(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_rashba(0.2)
    return h


@pytest.mark.parametrize("case", ["sz"])
def test_trace_is_the_mean_over_the_site_projectors(case, monkeypatch):
    h = _spinful()
    kw = dict(A=case, B=case)
    projs = [operators.index(h, n=[i]) for i in range(len(h.geometry.r))]
    es = np.linspace(-2., 2., 13)
    q = [0.1, 0.03, 0.]
    _, fast = chiAB_q(h, energies=es, q=q, nk=3, mode="trace", **kw)
    _, ref = chiAB_q(h, energies=es, q=q, nk=3, mode="trace", projs=projs,
                     **kw)
    assert np.max(np.abs(ref)) > 1e-3 # a response that is not zero
    assert np.max(np.abs(fast - ref)) < 1e-12*max(1., np.max(np.abs(ref)))
    # a large cell sums the sites in blocks, here 3 of the 8 at a time
    monkeypatch.setattr(gridchi, "_BATCH_ENTRIES", 6*h.intra.shape[0]**2)
    _, blocks = chiAB_q(h, energies=es, q=q, nk=3, mode="trace", **kw)
    assert np.max(np.abs(blocks - ref)) < 1e-12*max(1., np.max(np.abs(ref)))


def test_response_matrix_from_the_hamiltonian():
    """h.get_chi(mode="matrix") is the response between every two sites, and
    the mean of its diagonal is the default of h.get_chi"""
    h = _spinful()
    kw = dict(energies=np.linspace(-2., 2., 5), q=[0.1, 0.03, 0.], nk=3,
              A="sz", B="sz")
    m = np.array(h.get_chi(mode="matrix", **kw)[1])
    s = np.array(h.get_chi(**kw)[1])
    assert np.max(np.abs(s)) > 1e-3
    assert np.max(np.abs(np.trace(m, axis1=1, axis2=2)/m.shape[1] - s)) < 1e-12
