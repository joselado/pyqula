import numpy as np
import pytest

from pyqula import specialhamiltonian


def _kekule_bilayer(ktop, kbot, ti=0.2):
    """Bilayer graphene (layers at z=+1.5 and z=-1.5) with an independent
    Kekule distortion on each layer. The supercell(3) multiplier is what the
    Kekule periodicity requires; it folds K and K' onto Gamma, where the
    distortion opens the gap."""
    h = specialhamiltonian.multilayer_graphene(l=[0, 1], ti=ti)
    h = h.get_supercell(3)
    h.add_kekule(lambda r: (r[2] > 0) * ktop)
    h.add_kekule(lambda r: (r[2] < 0) * kbot)
    return h


@pytest.mark.slow
def test_kekule_distortion_gaps_each_layer_by_its_own_amplitude(tmp_path,
                                                                monkeypatch):
    """A Kekule distortion of amplitude t opens a gap 2t at the folded Dirac
    point, so with the layers decoupled (ti=0) the band edge of each layer
    sits at |E| = t for that layer's own amplitude -- and <zposition> says
    which layer each band edge belongs to.

    This is the assertion the old sum(e)/sum(c) pair could not make: sum(e)
    is sum_k Tr H(k) = 0 for any Kekule amplitude on either layer, and
    sum(c) over a full band structure is nk*Tr(zposition) = 0 because the
    two layers sit at +-1.5. Both are satisfied by swapping the two
    amplitudes, by setting them to zero, or by making them ten times
    larger."""
    monkeypatch.chdir(tmp_path)  # writes BANDS.OUT to cwd
    ktop, kbot = 0.1, 0.2
    h = _kekule_bilayer(ktop, kbot, ti=0.)
    (k, e, z) = h.get_bands(operator="zposition", nk=20)
    e, z = np.array(e), np.array(z)
    # band edge of the weakly distorted (top) layer
    assert np.isclose(np.min(np.abs(e)), ktop, atol=1e-6)
    assert np.all(z[np.abs(np.abs(e) - ktop) < 1e-6] > 0.)
    # and of the strongly distorted (bottom) one
    assert np.all(z[np.abs(np.abs(e) - kbot) < 1e-6] < 0.)
