import numpy as np

from pyqula import geometry


def _resolved_bands(h, nk):
    """Band energies together with the <y>, <sz> and <velocity> expectation
    values of the same states. The three operators go in one call: inside a
    degenerate level (here the twofold levels of the edge bands, one state on
    each edge) each call fixes the basis with its first operator, so three
    separate calls would give y, sz and v on three different bases and pair
    them state by state at random. In one call yposition fixes the states,
    the edge states, and sz and v are measured on them."""
    (k, e, y, sz, v) = h.get_bands(nk=nk,
                                   operator=["yposition", "sz", "velocity"])
    return np.array(e), np.array(y), np.array(sz), np.array(v)


def _kane_mele_zigzag_ribbon(soc, n=4):
    g = geometry.honeycomb_zigzag_ribbon(n)
    h = g.get_hamiltonian()
    if soc != 0.: h.add_kane_mele(soc)
    return h


def test_kane_mele_turns_the_zigzag_flat_edge_band_helical(tmp_path, monkeypatch):
    """A pristine zigzag ribbon has the well-known *flat* zero-energy edge
    band: its states sit on the edges but carry no velocity. Kane-Mele SOC
    turns that flat band into a pair of counter-propagating helical edge
    modes, so the edge states acquire a finite velocity whose sign is tied
    to the edge and the spin: sign(<v>*<y>*<sz>) is the same for all of
    them and reverses with the sign of the SOC.

    Replaces recorded sum(e) and sum(c) constants. sum(e) = sum_k Tr H(k) =
    0 on this bipartite lattice for any SOC and any width, and sum(c) for a
    full band structure is nk*Tr(velocity) = 0 whatever the Hamiltonian is
    -- the velocity operator the test names was never actually probed."""
    monkeypatch.chdir(tmp_path)
    soc = 0.2

    # pristine: the edge band is flat, so the edge states have no velocity
    (e0, y0, sz0, v0) = _resolved_bands(_kane_mele_zigzag_ribbon(0.), nk=61)
    edge0 = (np.abs(e0) < 0.1) & (np.abs(y0) > 1.5)
    assert np.sum(edge0) > 0
    assert np.max(np.abs(v0[edge0])) < 1e-8

    (e, y, sz, v) = _resolved_bands(_kane_mele_zigzag_ribbon(soc), nk=61)
    edge = (np.abs(e) < 0.1) & (np.abs(y) > 1.5)
    assert np.sum(edge) > 4
    assert np.max(np.abs(v[edge])) > 0.5  # now dispersive
    assert np.all(np.sign(v[edge] * y[edge] * sz[edge]) > 0.)

    (e, y, sz, v) = _resolved_bands(_kane_mele_zigzag_ribbon(-soc), nk=61)
    edge = (np.abs(e) < 0.1) & (np.abs(y) > 1.5)
    assert np.sum(edge) > 4
    assert np.all(np.sign(v[edge] * y[edge] * sz[edge]) < 0.)
