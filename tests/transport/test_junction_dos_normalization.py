"""The density of states of a clean chain is the same from the junction,
from the embedding and from the Hamiltonian.

The DOS is -Im Tr G/pi. The junction DOS (device_dos, behind get_dos and
the coupled DOS of a Heterostructure) and embedding.dos_impurity returned
-Im Tr G, pi times the DOS of h.get_dos at the same broadening."""
from pyqula import geometry, heterostructures, embedding

E, DELTA = 0.4, 0.05


def test_junction_and_impurity_dos_of_a_clean_chain_are_the_chain_dos():
    """at E=0.4 the junction gave 0.5101 against 0.1624 from h.get_dos"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    (es, ref) = h.get_dos(energies=[E], delta=DELTA, nk=2000, write=False)
    ht = heterostructures.build(h, h)
    (es, dj) = ht.get_dos(energies=[E], delta=DELTA, write=False)
    (d0, dv) = embedding.dos_impurity(h, energies=[E], delta=DELTA,
                                      write=False)
    assert abs(dj[0] - ref[0]) < 1e-4*ref[0]
    assert abs(d0[0] - ref[0]) < 1e-4*ref[0]
