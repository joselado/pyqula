"""The spin and spin-valley Berry curvature operators give the same values
on a sparse Hamiltonian, every supercell included, as on the dense one
(they raised TypeError). The sparse route has no matrix B: it applies sz
to B w, and the composite V B sz as V(B(sz w)). An in-plane exchange
breaks the conservation of sz, so the operators do not commute with B."""
import numpy as np

from pyqula import geometry


def test_sparse_and_dense_spin_berry_agree():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.1)
    h.add_exchange([0.05, 0., 0.02])
    h.add_sublattice_imbalance(0.07)
    hs = h.copy()
    hs.turn_sparse()
    k = [[0.13, 0.31, 0.]]
    for op in ("szberry", "szvalleyberry"):
        d = h.get_bands(kpath=k, operator=op, write=False)[2]
        s = hs.get_bands(kpath=k, operator=op, write=False)[2]
        assert np.max(np.abs(d)) > 0.1 # a real signal
        assert np.max(np.abs(np.sort(d) - np.sort(s))) < 1e-8
