"""dielectric_function reads the name of integration= in any case, as
optical_conductivity does. integration="KPM" used to take the band branch,
which then reached the KPM conductivity with intraband=False and raised."""
import numpy as np

from pyqula import geometry
from pyqula import conductivity


def test_kpm_in_any_case():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    kw = dict(energies=[0.5, 1.0], thickness=3., nk=4, trace="exact",
              component="xx")
    (_, e0) = conductivity.dielectric_function(h, integration="kpm", **kw)
    (_, e1) = conductivity.dielectric_function(h, integration="KPM", **kw)
    assert np.allclose(e0, e1)
