"""The default k-mesh of the second-order response resolves the default
broadening: the shift current and the second harmonic of a polar chain at
nk=None are the ones of a mesh ten times finer."""
import numpy as np

from pyqula import geometry
from pyqula.multihopping import MultiHopping


def _rice_mele():
    """Chain of two sites with alternating hoppings and a staggered onsite
    energy, a polar insulator with a gap of 1.0"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.4)
    dd = {R:np.array(m,dtype=np.complex128)
            for (R,m) in h.get_multihopping().get_dict().items()}
    dd[(0,0,0)] = dd[(0,0,0)] + 0.3*np.array([[0.,1.],[1.,0.]])
    h.set_multihopping(MultiHopping(dd))
    return h


def test_default_mesh_of_the_second_order_response():
    h = _rice_mele()
    es = np.linspace(0.3,4.,40)
    for f in (h.get_shift_current,h.get_shg_conductivity):
        s = f(energies=es,components="xxx")[1]
        ref = f(energies=es,components="xxx",nk=1000)[1]
        assert np.max(np.abs(ref))>1e-2
        assert np.max(np.abs(s-ref))<1e-2*np.max(np.abs(ref))
