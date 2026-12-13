"""With gf_mode="triangle" the energy sweeps of an embedding
(Embedding.multildos, Embedding.multidos, embedding.dos_impurity) take the
bulk selfenergy of the whole sweep from green.supercell_selfenergy_batch,
which diagonalizes the nk^3 mesh of a 3d crystal once instead of once per
energy, and then do the Dyson step energy by energy. The contract is that a
sweep answers what the single-energy calls answer: to rounding for the
tetrahedra, where the energies of the batch share their matrix products,
and exactly for every other mode, which still goes energy by energy."""
import numpy as np

from pyqula import geometry
from pyqula import embedding
from pyqula.greentk.selfenergy import bloch_selfenergy


ES = np.array([-1.1, -0.3, 0.05, 0.4, 1.3])
DELTA, NK = 0.05, 6


def _crystal():
    """Spinful diamond with a sublattice imbalance and an exchange field,
    so that the sz map is not zero"""
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.3)
    h.add_exchange([0., 0., 0.2])
    return h


def _defect(h):
    hv = h.copy()
    hv.add_onsite(lambda r: 2.0 if np.sum(np.abs(r)) < 1e-6 else 0.)
    return hv


def test_the_triangle_dos_impurity_matches_a_dyson_loop():
    h = _crystal()
    vc = _defect(h).intra
    ds, dv = embedding.dos_impurity(h, vc=vc, energies=ES, mode="triangle",
                                    delta=DELTA, nk=NK, write=False)
    iden = np.identity(h.intra.shape[0], dtype=np.complex128)
    for (e, d0, d1) in zip(ES, ds, dv):
        g, s = bloch_selfenergy(h, energy=e, delta=DELTA, nk=NK,
                                mode="triangle")
        gv = np.linalg.inv(iden*(e+1j*DELTA) - vc - s)
        assert abs(d0 + np.trace(g).imag/np.pi) <= 1e-10*abs(d0)
        assert abs(d1 + np.trace(gv).imag/np.pi) <= 1e-10*abs(d1)
    assert np.max(np.abs(ds-dv)) > 1e-2 # the defect changes the DOS
