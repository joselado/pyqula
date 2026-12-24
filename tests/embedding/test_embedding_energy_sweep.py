"""With gf_mode="triangle" the energy sweeps of an embedding
(Embedding.multildos, Embedding.multidos, embedding.dos_impurity) take the
bulk selfenergy of the whole sweep from green.supercell_selfenergy_batch,
which diagonalizes the nk^3 mesh of a 3d crystal once instead of once per
energy, and then do the Dyson step energy by energy. The contract is that a
sweep answers what the single-energy calls answer: to rounding for the
tetrahedra, where the energies of the batch share their matrix products,
and exactly for every other mode, which still goes energy by energy."""
import numpy as np
import pytest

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


def test_the_dos_at_many_energies_is_the_one_of_each_energy():
    """get_dos takes energies= as h.get_dos does, against the DOS of the
    defect site of a chain written by hand, G = 1/(1/G0 - V) with
    G0 = -i/sqrt(4 - z^2). A misspelled energy is refused, it would
    otherwise give the Green's function at zero energy"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hv = h.copy()
    hv.add_onsite(0.7)
    eb = embedding.Embedding(h, m=hv)
    es, ds = eb.get_dos(energies=[0.5, 1.], delta=0.2, write=False)
    z = np.array([0.5, 1.]) + 0.2j
    exact = -(1./(1j*np.sqrt(4. - z**2) - 0.7)).imag/np.pi
    assert np.allclose(es, [0.5, 1.]) and np.allclose(ds, exact, atol=1e-6)
    with pytest.raises(TypeError):
        eb.get_gf(energie=0.5, delta=0.2)
