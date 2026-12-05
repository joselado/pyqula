"""The magnons of a mean field with an interaction between different sites
are dressed in the pair basis, and their Goldstone zero is exact only when
the bubble has the occupations the mean field was converged with. So the
pair-basis bubble, and the routes of chitk/spinchi.py that send such an
interaction there, take T=None as h.temperature, the temperature of the
self-consistent loop (decided on 28 November 2026). A Hamiltonian that does
not come from a loop keeps the old default: a step in the bubble, and
T=delta on the spinchi routes, as in the site basis."""

from pyqula import geometry
from pyqula.chitk.spinchi import _pair_route_kwargs
from pyqula.meanfield import VJinteraction

NK = 40


def _metal_ferro(T):
    """a ferromagnetic chain metal ordered by V1, converged at T"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 0.5])
    return VJinteraction(h, V1=1.1, filling=0.1, mf=mf, nk=NK, mix=0.2,
            tol=1e-10, maxiter=3000, T=T).hamiltonian


def test_the_spinchi_pair_route_reads_the_temperature_of_the_loop():
    hm = _metal_ferro(T=0.02)
    assert _pair_route_kwargs(hm, {"delta": 0.1})["T"] == 0.02
    assert _pair_route_kwargs(hm, {"delta": 0.1, "T": 0.3})["T"] == 0.3
    h = hm.copy()
    h.temperature = None
    assert _pair_route_kwargs(h, {"delta": 0.1})["T"] == 0.1 # T=delta
