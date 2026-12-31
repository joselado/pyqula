"""LocalProbe.get_dos is the local density of states of the probed site i
of the sample, in the presence of the probe. For a weak coupling the probe
barely changes the sample, so it must agree with the local density of
states taken directly from the Green's function of the bare sample, on
every site of a unit cell with more than one site."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.htk.extract import local_hamiltonian
from pyqula.transporttk.localprobe import LocalProbe


E, DELTA = 0.5, 1e-2


def _sample():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.3) # the two sites are different
    h.setup_nambu_spinor()
    return h


def _bare_ldos(h, i):
    """Electron LDOS of site i from the bulk Green's function"""
    g = h.get_dense().get_gf(energy=E, delta=DELTA, gtype="bulk", mode="adaptive")
    gi = local_hamiltonian(h, g, i=i)
    oi = local_hamiltonian(h, h.get_operator("electron").get_matrix(), i=i)
    return -np.trace(oi@gi).imag/np.pi


@pytest.mark.parametrize("i", [1])
def test_weak_probe_gives_the_bare_ldos(i):
    h = _sample()
    lp = LocalProbe(h, i=i, T=1e-3, delta=DELTA)
    assert np.isclose(lp.get_dos(energy=E), _bare_ldos(h, i), rtol=1e-3)


def _hanging_chain(h, t, z, n=3000):
    """Selfenergy of n cells of the chain h that hang from a cell by the
    hopping t, put together one by one"""
    g = np.zeros(h.intra.shape, dtype=complex)
    for i in range(n):
        g = np.linalg.inv(z*np.eye(len(g)) - h.intra - t@g@t.conj().T)
    return t@g@t.conj().T


def test_the_dos_under_a_superconducting_tip():
    """A tip with a gap has its own density of states at each energy, which
    enters the one of the site it touches. The reference is made of two long
    finite chains, whose ends are not seen at this broadening"""
    def chain(pairing):
        h = geometry.chain().get_hamiltonian()
        h.add_swave(pairing)
        return h.get_dense().get_no_multicell()
    tip, h = chain(0.3), chain(0.1)
    lp = LocalProbe(h, lead=tip, T=1., delta=0.02)
    (tt, t) = (np.array(tip.inter), np.array(h.inter))
    electron = np.diag([1., 1., 0., 0.])
    for e in [0.2, 0.6]: # inside the gap of the tip and outside
        z = e + 0.02j
        # the last cell of the tip has no broadening of its own
        g = np.linalg.inv(e*np.eye(4) - tip.intra
                          - _hanging_chain(tip, tt.conj().T, z))
        g = np.linalg.inv(z*np.eye(4) - h.intra - tt.conj().T@g@tt
                          - _hanging_chain(h, t, z)
                          - _hanging_chain(h, t.conj().T, z))
        ref = -np.trace(electron@g).imag/np.pi
        assert np.isclose(lp.get_dos(energy=e), ref, rtol=1e-4)
