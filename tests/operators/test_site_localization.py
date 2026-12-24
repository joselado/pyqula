"""The localization of a state is the one of its density on the sites, which
sums the spin and the electron and hole components, so it cannot depend on
the direction of a uniform exchange field, which commutes with the rest"""
import numpy as np
import pytest

from pyqula import geometry


def _chain(n, onsite, exchange=None, tij=None):
    g = geometry.chain(n)
    x0 = g.r[0][0]
    g.r[:, 0] -= x0
    g.r2xyz()
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=exchange is not None, tij=tij)
    h.add_onsite(lambda r: onsite[int(round(r[0]))])
    if exchange is not None: h.add_exchange(exchange)
    return h


def _site_density(h):
    """Density of every state on the sites, and the energies"""
    es, ws = np.linalg.eigh(np.array(h.intra))
    n = len(h.geometry.r)
    return es, np.sum(np.abs(ws).reshape(n, -1, len(es))**2, axis=1)


def test_ipr_in_a_tilted_field_and_with_pairing():
    v = np.random.RandomState(0).uniform(0., 2., 30)
    _, d = _site_density(_chain(30, v)) # the spinless chain
    h = _chain(30, v, [0.11, 0.07, 0.15])
    assert abs(np.mean(h.get_ipr()[1]) - np.mean(np.sum(d**2, axis=0))) < 1e-10
    # a pairing that is not uniform, so the density is not the one of the
    # normal state
    h.add_swave(lambda r: 0.3 + 0.2*np.cos(r[0]))
    es, d = _site_density(h)
    e, p = h.get_ipr()
    assert np.allclose(e, es) and np.allclose(p, np.sum(d**2, axis=0))


def test_ipr_operator_does_not_depend_on_the_spin_axis():
    """In a periodic crystal, on the bands and inside the degenerate levels:
    the operator gives the sum over the sites of the squared density"""
    out = []
    for m in ([0., 0., 0.3], [0.2, 0.1, 0.2], [0., 0., 0.]):
        h = geometry.honeycomb_lattice().get_hamiltonian()
        h.add_sublattice_imbalance(0.4)
        h.add_exchange(m)
        out.append(np.sort(h.get_bands(operator="ipr", nk=7, write=False)[2]))
    assert np.max(out[0]) > 0.5
    assert np.allclose(out[0], out[1]) and np.allclose(out[0], out[2])


def test_ipr_of_a_crystal_and_of_its_supercell():
    """A Bloch state is normalized in the unit cell, so the same state in a
    supercell of M cells has its IPR divided by M. The k-mesh of 5 points of
    the cell is the Gamma point of the supercell of 5 cells. The spin-orbit
    coupling and the exchange field leave no degenerate level. Without them
    each level is a spin doublet, each state with the IPR of the spinless chain"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    e0, p0 = h.get_ipr(nk=5)
    h.turn_spinful()
    e, p = h.get_ipr(nk=5)
    assert np.allclose(e, np.repeat(e0, 2)) and np.allclose(p, np.repeat(p0, 2))
    h.add_rashba(0.4)
    h.add_exchange([0.1, 0.35, 0.2])
    e, p = h.get_ipr(nk=5)
    e1, p1 = h.get_supercell(5).get_ipr(nk=1)
    i, j = np.argsort(e), np.argsort(e1)
    assert np.min(np.diff(e[i])) > 1e-2 and np.ptp(p) > 0.1
    assert np.allclose(e[i], e1[j]) and np.allclose(p[i], 5*p1[j])


def test_localization_length_of_an_ssh_edge_state_and_of_a_spinful_chain():
    """The zero mode of a chain with hoppings 0.5 and 1 lives on one
    sublattice and falls by 1/4 in density every two sites (the maximum counts
    twice in the fit, since the two sides are added, hence the bound). In the
    localized phase of the Aubry-Andre chain the length is ln(V/2t) for the
    amplitude, 2 ln(V/2t) for the density, along any spin axis"""
    def tij(r1, r2):
        i, j = sorted([int(round(r1[0])), int(round(r2[0]))])
        return (0.5 if i % 2 == 0 else 1.) if j - i == 1 else 0.
    e, l = _chain(61, np.zeros(61), tij=tij).get_tails()
    assert abs(l[np.argmin(np.abs(e))] - np.log(2.)) < 0.05
    # without the hopping 0.5 the zero mode is the last site alone, which has
    # no decay to fit, and every other state is a dimer
    e, l = _chain(21, np.zeros(21),
                  tij=lambda r1, r2: tij(r1, r2)*(tij(r1, r2) > 0.7)).get_tails()
    zero = np.abs(e) < 1e-8
    assert np.sum(zero) == 1 and np.isinf(l[zero][0])
    assert np.all(np.isfinite(l[~zero]))
    v = 4.*np.cos(np.pi*(np.sqrt(5.) - 1.)*np.arange(120) + 0.7)
    l0 = np.mean(_chain(120, v).get_tails()[1])
    assert abs(l0 - 2.*np.log(2.)) < 0.15
    l1 = np.mean(_chain(120, v, [2.1, 1.3, 3.2]).get_tails()[1])
    assert abs(l1 - l0) < 1e-3
