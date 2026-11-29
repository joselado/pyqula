"""The k-resolved dI/dV and the DOS of a 2D junction are built from the 1D
junctions ht.generate(k). A list of energies gives what an array gives, the
k-resolved dI/dV at (k,E) is the dI/dV of the 1D junction at k, and the DOS
is the average over a periodic k mesh."""
import numpy as np

from pyqula import geometry
from pyqula import heterostructures


def _junction():
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    return heterostructures.build(h, h)


def test_kdidv_list_is_the_1d_didv():
    ht = _junction()
    es, ks = [0.1, 0.7], [0.1, 0.3]
    (k, e, d) = ht.kdidv(energies=es, kpath=ks, write=False)
    (k2, e2, d2) = ht.kdidv(energies=np.array(es), kpath=ks, write=False)
    assert np.allclose(d, d2, rtol=1e-12)
    ref = [ht.generate(ki).didv(energy=ei) for (ki, ei) in zip(k, e)]
    assert np.allclose(d, ref, rtol=1e-10)


def test_dos_is_the_periodic_k_average():
    ht = _junction()
    nk = 4
    (es, ds) = ht.get_dos(energies=[0.3], nk=nk, write=False)
    ks = np.linspace(0., 1., nk, endpoint=False)
    ref = np.mean([ht.generate(k).get_coupled_central_dos(energy=0.3)
                       for k in ks])
    assert np.isclose(ds[0], ref, rtol=1e-10)


def test_dos_default_energies_are_those_of_a_1d_junction():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    (e1, _) = heterostructures.build(h, h).get_dos(write=False)
    (e2, ds) = _junction().get_dos(nk=1, write=False)
    assert np.allclose(e1, e2)
    assert len(ds) == len(e2)
