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


@pytest.mark.parametrize("i", [0, 1])
def test_weak_probe_gives_the_bare_ldos(i):
    h = _sample()
    lp = LocalProbe(h, i=i, T=1e-3, delta=DELTA)
    assert np.isclose(lp.get_dos(energy=E), _bare_ldos(h, i), rtol=1e-3)


def test_the_two_sites_differ():
    h = _sample()
    assert abs(_bare_ldos(h, 0) - _bare_ldos(h, 1)) > 1e-2
