import numpy as np

from pyqula import geometry
from pyqula import ldos

# 'ldos' is one of the names registry.get_operator_names() advertises,
# and the user guide promises that every routine taking an operator accepts
# any registered name. The projector was built from get_ldos_tb's *written*
# profile, which replicates the cell nrep times (nrep defaults to 5), so on
# any periodic Hamiltonian the matrix came out nrep^dim times too large and
# every consumer died with a shape error instead. The invariant asserted
# here is the one that makes an operator an operator at all: it has to act
# on the Hilbert space of the Hamiltonian it was built from.


def test_the_ldos_density_profile_has_one_entry_per_site():
    """ldos_density is documented as a normalized profile and is consumed
    by magneticexchange.NN_exchange as one value per site of the unit
    cell; it inherited the same nrep replication."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    d = ldos.ldos_density(h, nk=6, delta=1e-2)
    assert len(d) == len(h.geometry.r)
    assert abs(np.sum(d) - 1.0) < 1e-10
