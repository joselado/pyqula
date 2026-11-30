"""The Fermi level of get_fermi4filling_kpm is the one at which the density
matrix of the shifted Hamiltonian H - mu holds the filling. The search used
to read the filling on the expansion of the unshifted H, whose scale is
different, and the density matrix of the shifted H at that level missed the
charge by 0.2 to 0.5 electrons on this 66-site flake."""
import numpy as np
import pytest

from pyqula import islands
from pyqula.kpmtk import densitymatrix_kpm as D


def _flake():
    g = islands.get_geometry(name="honeycomb", n=2, nedges=3)
    h = g.get_hamiltonian()
    h.add_sublattice_imbalance(0.2)
    return h


@pytest.mark.parametrize("filling", [0.25, 16/66, 0.3])
def test_density_matrix_at_kpm_fermi_level_holds_filling(filling):
    h = _flake()
    n = h.intra.shape[0]
    mu = D.get_fermi4filling_kpm(h, filling, nk=1, npol=200)
    hs = h.copy()
    hs.shift_fermi(-mu)
    dm = D.get_dm_kpm(hs, {(0, 0, 0): np.eye(n)}, nk=1, npol=200)
    charge = np.trace(dm[(0, 0, 0)]).real
    assert abs(charge - filling*n) < 1e-4


@pytest.mark.parametrize("filling", [0., 1.])
def test_kpm_fermi_level_stays_at_the_edge_of_the_spectrum(filling):
    """At a filling of 0 or 1 the count is clamped at the edge of the
    expansion, so a refinement step would move the level by the scale of
    the shifted Hamiltonian, about twice the last one: the level walked to
    -+1586 on this chain. The level stays in the window of the first
    expansion, at the edge of the band, about -+2.2"""
    from pyqula import geometry
    h = geometry.chain().get_hamiltonian(has_spin=False)
    mu = D.get_fermi4filling_kpm(h, filling, nk=20, npol=100)
    assert abs(mu) < 2.5


def test_kpm_fermi_refinement_stops_at_the_floor_of_single_precision(
        monkeypatch):
    """In single precision the filling error stops falling near 1e-8, above
    the target of the refinement, and the loop used every step"""
    calls = []
    trace = D._kpm_trace
    def counted(*args, **kwargs):
        calls.append(1)
        return trace(*args, **kwargs)
    monkeypatch.setattr(D, "_kpm_trace", counted)
    D.get_fermi4filling_kpm(_flake(), 0.25, nk=1, npol=200,
            kpm_prec="single")
    assert len(calls) <= 6
