"""The convergence check of a dense mean field is per site, over every
direction.

diff_mf used to take the mean of the change over all N^2 entries of a
dense matrix. A Hubbard mean field holds about 2N of them, so tol was
loosened by about N/2: at tol=1e-5 a spinful Hubbard island of 324 sites
stopped with its local moments 1e-2 away from the fixed point, and 36 sites
gave 1.1e-3. The change is now summed over the entries and divided by the
number of sites (future_development/mean_field_survey.md).
"""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from pyqula import geometry, islands
from pyqula.scftk.densitydensity import Vinteraction, diff_mf
from pyqula.scftk.densitydensity_kpm import Vinteraction_kpm
from pyqula.scftk.spinspin import VJinteraction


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


@pytest.mark.parametrize("engine", ["ed", "kpm", "exchange"])
def test_onsite_guess_reaches_the_hopping_of_the_closed_loop(engine):
    """The Fock field of a chain with one site per cell lives on its bonds
    alone, t = t1 - g <c^dag_0 c_1>, so a loop that starts from an onsite
    matrix has its onsite field at rest in the first iteration and still
    has to converge the bond. The reference is the scalar equation for t
    iterated here, with g=V1 for spinless electrons and g=3*J1/4 for the
    Heisenberg exchange of a state without moment"""
    t2, nk, T, filling = 0.6, 24, 0.02, 0.3
    spinful = engine == "exchange"
    g = 1.5 if spinful else 2.0
    k = 2*np.pi*np.arange(nk)/nk
    t = 1.0
    for i in range(200): # the closed loop
        e = 2*t*np.cos(k) + 2*t2*np.cos(2*k)
        mu = brentq(lambda x: np.mean(expit((x-e)/T)) - filling, -10., 10.,
                xtol=1e-14)
        t = 0.5*t + 0.5*(1. - g*np.mean(expit((mu-e)/T)*np.cos(k)))
    h = geometry.chain().get_hamiltonian(tij=[1.0, t2], has_spin=spinful)
    kw = dict(nk=nk, filling=filling, T=T, tol=1e-6, verbose=0, write=False)
    if spinful:
        scf = VJinteraction(h, J1=2.0, mf=np.zeros((2, 2)), **kw)
    else: # without the Hartree term, which is a shift of the energies
        run = Vinteraction_kpm if engine == "kpm" else Vinteraction
        scf = run(h, V1=2.0, mf=np.zeros((1, 1)), constraints=["no_charge"],
                **kw)
    t_scf = scf.hamiltonian.get_dict()[(1, 0, 0)][0, 0]
    assert abs(t_scf - t) < (3e-3 if engine == "kpm" else 1e-5)
