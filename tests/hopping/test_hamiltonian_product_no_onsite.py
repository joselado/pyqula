"""The product of two Hamiltonians is the product of their Bloch matrices,
also when no block of the product lands on the cell 0 (a hopping-only
Hamiltonian times an onsite-only one)."""
import numpy as np

from pyqula import geometry


def test_product_without_an_intracell_block():
    g = geometry.chain()
    h1 = g.get_hamiltonian(has_spin=False) # hoppings only, zero intracell
    h2 = 0*h1
    h2.add_onsite(1.0) # onsite only
    h = h1*h2
    f, f1, f2 = h.get_hk_gen(), h1.get_hk_gen(), h2.get_hk_gen()
    for k in ([0.2,0.,0.], [0.37,0.,0.]):
        m = np.array(f(k)).reshape(1,1)
        m0 = np.array(f1(k))@np.array(f2(k))
        assert np.max(np.abs(m - m0)) < 1e-12
    # H1(k)H2(k) = 2 cos(2 pi k) up to the sign of the hopping
    assert abs(abs(np.array(f([0.2,0.,0.])).ravel()[0]) - 2*np.cos(0.4*np.pi)) < 1e-12
