import numpy as np
import pytest

from pyqula import geometry
from pyqula import specialhopping

# The neighbor shells V1/V2/V3 and J1/J2/J3 of an interaction were built
# with the multicell builder of get_hamiltonian, which looks two cells away.
# On a cell smaller than the third shell (the one-site chain, a rectangular
# cell, a skewed basis) the pairs further away were dropped, with no
# warning, in every route that takes the shells: the mean field (exact
# diagonalization, triangle, jax, dense KPM, BdG, the exchange channels),
# the density and spin RPA, the Bethe-Salpeter kernel and the spinon mean
# field. The tail Vr/Jr sized its range from the distance and was right
# everywhere. So the oracle here is: the shell keyword must give exactly
# what Vr or Jr gives when it is the same coupling on the same shell, and
# the one-site chain must give what its cell of three sites gives, where
# the third shell is one cell away.


def shell(V, dist):
    """A coupling V on the pairs at distance dist only"""
    return lambda r1, r2: V if abs(np.linalg.norm(r1 - r2) - dist) < 1e-3 \
            else 0.


def skewed():
    g = geometry.square_lattice()
    g.a2 = g.a2 + 3*g.a1 # the same lattice in a skewed basis
    return g


def test_shells_reach_every_cell():
    """The shells against the KD-tree builder of the sparse mean field,
    which reaches every cell that holds a pair: the same couplings in the
    same directions, and every pair of each shell kept (z_n per site on the
    shell n). The square lattice in a skewed basis puts the pairs of the
    shells several cells away"""
    from pyqula.scftk import sparsemeanfield
    g = skewed()
    vs = [1., 10., 100.]
    v = specialhopping.shell_interaction(g, vs)
    h = g.get_hamiltonian(has_spin=False)
    ref = sparsemeanfield.interaction(h, V1=vs[0], V2=vs[1], V3=vs[2])
    ref = {d: 2*np.array(m.todense()) for d, m in ref.items()} # halved there
    keys = {d for d in set(v) | set(ref)
            if np.max(np.abs(v.get(d, 0.))) > 0 or np.max(np.abs(ref.get(d, 0.))) > 0}
    for d in keys:
        a, b = v.get(d, 0.), ref.get(d, 0.)
        assert np.max(np.abs(a - b)) < 1e-10, d
    # the third shell is there, in every site
    third = sum(np.sum(np.abs(m - 100.) < 1e-12, axis=1) for m in v.values())
    assert np.all(third > 0), third


def chain(spin=False, n=1):
    g = geometry.chain()
    if n > 1: g = g.get_supercell(n)
    return g.get_hamiltonian(has_spin=spin)


MF = dict(filling=0.5, T=0.05, tol=1e-9, mix=0.5)


def energy(h, nk, **kw):
    np.random.seed(1)
    return h.get_mean_field_hamiltonian(nk=nk, return_total_energy=True,
            **MF, **kw)[1]


@pytest.mark.parametrize("spin", [True])
def test_third_shell_mean_field_against_the_cell_of_three_sites(spin):
    """V3 on the one-site chain is a bond three cells away; in the cell of
    three sites it is one cell away. The energy per site must agree, and
    differ from the energy without V3, which is what the chain gave
    before"""
    e1 = energy(chain(spin), 60, V3=1.0)
    e3 = energy(chain(spin, 3), 20, V3=1.0)
    e0 = energy(chain(spin), 60, V3=0.0)
    assert abs(e1 - e3/3) < 1e-8, (e1, e3/3)
    assert abs(e1 - e0) > 0.1
