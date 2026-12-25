import numpy as np
import pytest

from pyqula import specialhamiltonian
from pyqula.klist import kmesh


@pytest.mark.parametrize("am", [1.0])
@pytest.mark.parametrize("nk", [50])
def test_square_altermagnet_maximum_is_analytic(am, nk):
    """The d-wave altermagnet's splitting goes as am*(cos kx - cos ky) up to
    a factor, so its BZ maximum is exactly 4*am and does not depend on the
    mesh. Anything that broke the band-index pairing, the sign handling or
    the binning energy would move this number."""
    h = specialhamiltonian.square_altermagnet(am=am)
    E, D = h.get_spin_splitting_vs_energy(nk=nk, nbins=400)
    assert np.isclose(D.max(), 4.*am, atol=1e-10)
    # the extremum sits at the band center, not at a zone edge
    assert abs(E[np.argmax(D)]) < 0.05


def test_spin_splitting_density_integrates_to_the_squared_splitting():
    """The density broadens every band pair's squared splitting with a
    unit-area Lorentzian, so its integral over energy is the squared
    splitting summed over bands and averaged over the zone. It used to be
    pi times that, the one spectral routine that kept calculate_dos's
    factor of pi."""
    from pyqula import specialhamiltonian
    from pyqula.klist import kmesh
    h = specialhamiltonian.square_altermagnet(am=1.)
    nk = 8
    es = np.linspace(-40., 40., 40001)
    xs, ys = h.get_spin_splitting_density(nk=nk, delta=0.2, energies=es)
    integral = np.trapezoid(ys, xs)
    hup = h.copy(); hup.remove_spin(channel="up")
    hdn = h.copy(); hdn.remove_spin(channel="dn")
    ref = np.mean([np.sum((np.sort(np.linalg.eigvalsh(hup.get_hk_gen()(k)))
            - np.sort(np.linalg.eigvalsh(hdn.get_hk_gen()(k))))**2)
            for k in kmesh(2, nk=nk)])
    # the Lorentzian tails beyond +-40 hold 2*0.2/(pi*40) ~ 0.3% of it
    assert abs(integral/ref - 1.) < 1e-2


def test_the_dwave_bond_pattern_is_refused_where_it_is_no_altermagnet():
    """The first-neighbor pattern of the d-wave has zero net moment only
    with a fourfold axis, and it is not a harmonic of another order"""
    from pyqula import geometry
    from pyqula.specialhamiltoniantk.altermagnets import nwave_altermagnet
    with pytest.raises(NotImplementedError, match="xwave_magnet"):
        nwave_altermagnet(geometry.square_lattice(), n=4, am=0.4)
    with pytest.raises(ValueError, match="net magnetization"):
        nwave_altermagnet(geometry.triangular_lattice(), n=2, am=0.4)
