import numpy as np
import pytest

from pyqula import geometry
from pyqula import superconductivity
from pyqula.sctk.pairing import pairing_generator, get_pairing_modes


def _geometries():
    g0 = geometry.honeycomb_lattice().get_supercell(3)
    g0.dimensionality = 0 # an island
    return {"honeycomb island": g0,
            "honeycomb": geometry.honeycomb_lattice(),
            "square": geometry.square_lattice().get_supercell(2),
            "triangular": geometry.triangular_lattice(),
            "chain": geometry.chain()}


def _blocks(g, df, rcut):
    """The electron-hole blocks add_pairing builds, inside the cell and
    towards every neighboring cell"""
    r = g.r
    out = [superconductivity.pairing_block(df, r1=r, r2=r, rcut=rcut)]
    if g.dimensionality > 0:
        for d in g.neighbor_directions():
            if d.dot(d) < 1e-4: continue
            r2 = g.replicas(d=d)
            out.append(superconductivity.pairing_block(df, r1=r, r2=r2,
                rcut=rcut))
    return out


@pytest.mark.parametrize("nn", [None])
def test_every_registered_pairing_vanishes_beyond_its_range(nn):
    """pairing_block evaluates a registered pairing only on the pairs within
    the range pairing_generator reports for it, which is what makes
    add_pairing linear in the number of sites. That range is a statement
    about the weight functions, so it is checked here against the
    evaluation of every pair, for every registered mode: a new weight that
    reaches further would lose its distant pairs without this"""
    kw = {} if nn is None else {"nn": nn}
    built = 0
    for gname, g in _geometries().items():
        h = g.get_hamiltonian(has_spin=True)
        for mode in get_pairing_modes():
            try:
                df = pairing_generator(h, delta=0.3, mode=mode, **kw)
                full = _blocks(g, df, None)
            except (ValueError, TypeError): continue # not on this lattice
            assert df.rcut is not None, mode
            near = _blocks(g, df, df.rcut)
            for a, b in zip(full, near):
                assert np.max(np.abs((a - b).toarray()), initial=0.) < 1e-12, \
                        (gname, mode, nn)
            built += 1
    assert built > 20 # the comparison actually ran
