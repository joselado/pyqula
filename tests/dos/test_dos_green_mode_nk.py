import numpy as np

from pyqula import geometry

# green.green_operator -- the engine behind h.get_dos(mode="Green"/"RG")
# -- declared nk and then called bloch_selfenergy without it, so the
# k-mesh the caller asked for never reached the Brillouin-zone sum and
# h.get_dos(mode="Green",nk=4) and nk=80 returned byte-identical arrays.


def _honeycomb():
    return geometry.honeycomb_lattice().get_hamiltonian()


def test_green_mode_honours_nk(tmp_path, monkeypatch):
    """With gmode="full" the self-energy is an explicit nk x nk sum over
    the Brillouin zone, so the answer has to move with nk and has to
    converge to the exact-diagonalization DOS, which is the same integral
    evaluated by a different algorithm."""
    monkeypatch.chdir(tmp_path) # the Green branch always writes DOS.OUT
    h = _honeycomb()
    energies = np.linspace(-1., 1., 5)
    kw = dict(mode="Green", gmode="full", energies=energies, delta=0.2)
    (_, coarse) = h.get_dos(nk=2, **kw)
    (_, fine) = h.get_dos(nk=40, **kw)
    coarse, fine = np.array(coarse), np.array(fine)
    assert np.linalg.norm(fine - coarse)/np.linalg.norm(fine) > 0.1
    (_, ed) = h.get_dos(mode="ED", energies=energies, delta=0.2, nk=40,
                        write=False)
    ed = np.array(ed)
    assert np.linalg.norm(fine - ed)/np.linalg.norm(ed) < 0.05
