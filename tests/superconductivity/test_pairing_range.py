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


def test_a_weak_pairing_scales_with_its_amplitude():
    """The pairing block of H(k) is linear in delta, whatever its size next
    to the hopping: on the square lattice the extended s-wave is
    delta*(2cos(kx)+2cos(ky)), and hopping2deltaud with the hoppings times
    delta gives the same. A pairing whose bonds between cells are left out
    gives zero here. The shell at distance zero is the site itself, so its
    structure factor is one"""
    from pyqula.superconductivity import hopping2deltaud
    k = np.array([0.1, 0.23, 0.])
    f = 2*np.cos(2*np.pi*k[0]) + 2*np.cos(2*np.pi*k[1]) # structure factor
    g = geometry.square_lattice()
    h0 = g.get_hamiltonian()
    for delta in [1e-1, 1e-4, 1e-6, 1e-8]:
        h = h0.copy()
        h.add_pairing(delta=delta, mode="extended_swave")
        ht = hopping2deltaud(h0.copy(), h0*delta)
        for hi in [h, ht]:
            D = np.array(hi.get_hk_gen()(k))[0, 2]/delta
            assert abs(D - f) < 1e-7, (delta, D, f)
    h0.add_pairing(delta=0.1, mode="extended_swave", dist2=0.)
    assert abs(np.array(h0.get_hk_gen()(k))[0, 2] - 0.1) < 1e-12


def test_add_pairing_keeps_a_weak_normal_hopping():
    """A pairing leaves the normal state as it is, also a third-neighbor
    hopping of 5e-7"""
    t3 = 5e-7
    h = geometry.chain().get_hamiltonian(tij=[1., 0., t3])
    h.add_pairing(delta=0.1, mode="extended_swave")
    k = 0.2
    e = np.array(h.get_hk_gen()([k, 0., 0.]))[0, 0].real
    assert abs(e - 2*np.cos(2*np.pi*k) - 2*t3*np.cos(6*np.pi*k)) < 1e-12
