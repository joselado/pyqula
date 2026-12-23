import numpy as np

from pyqula import embedding, geometry, heterostructures


def _bulk_dos(energy, delta, nk=4000):
    """The local density of states of the square lattice, the average over
    k of the one of a chain with the onsite energy 2 cos(2 pi k)"""
    z = energy + 1j*delta - 2.*np.cos(2.*np.pi*np.arange(nk)/nk)
    return np.mean(np.abs(np.imag(1./np.sqrt(z**2-4.+0j))))/np.pi


def test_the_mean_over_k_counts_every_kpoint_once():
    """A transparent junction of the square lattice is the crystal, so the
    LDOS of its central cells is the one of the bulk, and so is the bulk
    density of states of embedding.bulk_and_surface (without its 1/pi).
    The mean over a periodic mesh converges exponentially at a finite
    broadening, and counting k=0 and k=1, the same point, as two leaves an
    error of 1/nk"""
    energy, delta = -3.5, 0.1
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    ref = _bulk_dos(energy, delta)
    ht = heterostructures.build(h, h, central=[h, h])
    d = ht.get_ldos(energy=energy, delta=delta, write=False)[2]
    assert np.max(np.abs(d - ref)) < 1e-3*ref
    db = embedding.bulk_and_surface(h, energies=np.array([energy]),
            delta=delta, write=False)[1]
    assert abs(db[0]/np.pi - ref) < 1e-3*ref
