"""The convergence check of a dense mean field is per site.

diff_mf used to take the mean of the change over all N^2 entries of a
dense matrix. A Hubbard mean field holds about 2N of them, so tol was
loosened by about N/2: at tol=1e-5 a spinful Hubbard island of 324 sites
stopped with its local moments 1e-2 away from the fixed point, and 36 sites
gave 1.1e-3. The change is now summed over the entries and divided by the
number of sites (future_development/mean_field_survey.md).
"""

import numpy as np

from pyqula import islands
from pyqula.scftk.densitydensity import diff_mf


def test_island_moments_at_the_default_tolerance():
    """A 36-site spinful Hubbard island converged at the default tol=1e-5
    has its local moments within 1e-4 of the ones at tol=1e-10. The
    diluted check left them 1.1e-3 away, and 9e-6 is measured now"""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=3, rot=np.pi/3,
            clean=False)
    h = g.get_hamiltonian()
    m = []
    for tol in [1e-5, 1e-10]:
        np.random.seed(1)
        hmf = h.get_mean_field_hamiltonian(U=2.0, filling=0.5,
                mf="antiferro", tol=tol, verbose=0, write=False)
        m.append(np.array(hmf.get_vev("sz")).real)
    assert np.max(np.abs(m[1])) > 0.5 # the island is magnetic
    assert np.max(np.abs(m[0] - m[1])) < 1e-4
