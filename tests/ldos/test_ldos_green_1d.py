import numpy as np
import pytest

from pyqula import geometry, algebra

# The Green's function route of h.get_ldos(), a chain of two sites per cell
# with Rashba spin-orbit coupling, a tilted exchange field and a sublattice
# imbalance, against the average over a fine k-mesh of the resolvent written
# here with numpy.

E0, DELTA = 0.6, 0.1


def _chain(finite=False):
    g = geometry.bichain()
    if finite:
        g = g.get_supercell(3)
        g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_sublattice_imbalance(0.4)
    return h


@pytest.mark.parametrize("finite", [False, True])
def test_green_ldos_is_the_resolvent_averaged_over_k(finite):
    h = _chain(finite)
    hk = h.get_hk_gen()
    n = h.intra.shape[0]
    sz = np.diag([1., -1.]*(n//2))
    sites = np.zeros((2, n//2))
    ks = [0.] if finite else np.arange(400)/400.
    for k in ks:
        m = np.array(algebra.todense(hk([k, 0., 0.])))
        g = np.linalg.inv((E0+1j*DELTA)*np.identity(n)-m)
        rho = 1j*(g-g.conj().T)/(2.*np.pi)  # sum_n |n><n| times a Lorentzian
        for (i, a) in enumerate([np.identity(n), sz]):
            sites[i] += np.diag(a@rho).real.reshape(-1, 2).sum(axis=1)/len(ks)
    assert np.max(np.abs(sites[1])) > 1e-2  # the exchange polarizes the map
    kw = dict(e=E0, delta=DELTA, mode="green", nrep=1, write=False)
    for (ref, op) in zip(sites, [None, "sz"]):
        assert np.allclose(h.get_ldos(operator=op, **kw)[2], ref, atol=1e-4)
        assert np.allclose(h.get_ldos(operator=op, nk=400, **kw)[2], ref,
                           atol=1e-10)


def test_an_unknown_keyword_is_refused():
    """A misspelled delta= gave the map of the default broadening"""
    h = _chain()
    for kw in (dict(), dict(mode="green"), dict(projection="atomic"),
               dict(projection="TBRS"), dict(num_bands=2)):
        with pytest.raises(TypeError):
            h.get_ldos(e=E0, detla=DELTA, write=False, **kw)


def test_green_ldos_of_a_3d_crystal():
    """In three dimensions the Green's function comes from the tetrahedra of
    the k-mesh. Its map is the one of the bands and weights interpolated in
    the same tetrahedra, and the average of the resolvent over a fine
    k-mesh, also weighted with a spin operator that is not diagonal"""
    h = geometry.diamond_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.4)
    h.add_exchange([0.1, 0.2, 0.3])
    h.add_kane_mele(0.1)
    for op in (None, "sy"):
        kw = dict(e=E0, delta=0.4, operator=op, nrep=1, write=False)
        d = h.get_ldos(mode="green", nk=16, **kw)[2]
        tri = h.get_ldos(integration="triangle", nk=16, **kw)[2]
        assert np.max(np.abs(d - tri)) < 1e-12
        grid = h.get_ldos(nk=16, **kw)[2]
        assert np.max(np.abs(d - grid)) < 3e-2*np.max(np.abs(grid))
        assert np.abs(d[0] - d[1]) > 1e-2 # the two sites differ
