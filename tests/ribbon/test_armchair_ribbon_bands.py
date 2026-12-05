import numpy as np

from pyqula import geometry


def _bands(h, nk=61, operator=None):
    """Band energies (and, optionally, an operator expectation value) along
    the ribbon k-path, as flat arrays with one entry per (k, band)."""
    if operator is None:
        (k, e) = h.get_bands(nk=nk)
        return np.array(k), np.array(e)
    (k, e, c) = h.get_bands(nk=nk, operator=operator)
    return np.array(k), np.array(e), np.array(c)


def _armchair_gap(n, nk=61):
    """Gap of a pristine armchair ribbon. The lattice is bipartite with no
    onsite term, so the spectrum is particle-hole symmetric and the gap is
    2*min|E| -- here we only need whether min|E| vanishes."""
    g = geometry.honeycomb_armchair_ribbon(n)
    h = g.get_hamiltonian()
    (k, e) = _bands(h, nk=nk)
    return np.min(np.abs(e))


def test_armchair_ribbon_metallic_when_width_is_3m_plus_2(tmp_path, monkeypatch):
    """An armchair graphene ribbon is metallic when its number of dimer
    lines is N = 3m+2 and semiconducting otherwise (Nakada et al., PRB 54,
    17954 (1996)). geometry.honeycomb_armchair_ribbon(n) puts 4n sites in
    the unit cell, i.e. N = 2n dimer lines, so n=10 (N=20=3*6+2) must be
    gapless while n=9 (N=18) and n=11 (N=22) must not be.

    This replaces a recorded sum(e) constant. sum(e) over a k-path is
    sum_k Tr H(k), which vanishes for *any* width on this bipartite
    lattice, so it pinned nothing about the ribbon."""
    monkeypatch.chdir(tmp_path)  # get_bands writes BANDS.OUT to cwd
    assert _armchair_gap(10) < 1e-8
    assert _armchair_gap(9) > 1e-2
    assert _armchair_gap(11) > 1e-2
