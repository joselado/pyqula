import numpy as np

from pyqula import geometry, heterostructures
from pyqula.keldyshtk.current import dc_current
from pyqula.transporttk.didv import keldysh_didv

# The relative tolerance of the quasienergy integral of dc_current follows
# the tol of the call, epsrel=min(1e-3,tol). Before, it was fixed at 1e-3,
# so a tighter tol tightened only the sideband loop. The finite difference
# of keldysh_didv divides by Ip-Im, about 1/50 of the current on this
# normal-normal junction, so the 1e-3 integral left dI/dV 4.5e-5 away from
# the reference however small tol was. The sidebands are held fixed with
# fixed_nmax, so only the integral changes between the calls.


def _normal_normal_junction():
    h1 = geometry.chain().get_hamiltonian(); h1.turn_nambu()
    h2 = geometry.chain().get_hamiltonian(); h2.turn_nambu()
    HT = heterostructures.build(h1, h2)
    HT.set_coupling(0.6)
    HT.delta = 1e-3
    return HT


def test_tight_tol_converges_the_conductance_to_the_reference():
    """dI/dV at tol=1e-5 must agree with a fine composite Gauss-Legendre
    reference to 1e-5, and must differ from dI/dV at the default tol by
    less than the old 1e-3 tolerance. A tol looser than 1e-3 must not
    loosen the integral: tol=1e-2 gives the same number as the default."""
    ht = _normal_normal_junction()
    V, nmax = 0.3, 20
    dv = max(abs(V)*1e-2, 1e-3) # the default step of keldysh_didv
    kw = dict(delta=ht.delta, fixed_nmax=nmax)
    fine = dict(quadrature="fixed", quad_panel_width=0.002, quad_order=16)
    Ip = dc_current(ht, V+dv, **fine, **kw)
    Im = dc_current(ht, V-dv, **fine, **kw)
    Gref = (Ip-Im)/(2*dv)
    G = {tol: keldysh_didv(ht, voltage=V, tol=tol, **kw)
         for tol in (1e-2, 1e-3, 1e-5)}
    assert abs(G[1e-5]-Gref) <= 1e-5*abs(Gref)
    assert abs(G[1e-5]-G[1e-3]) <= 1e-3*abs(Gref)
    assert G[1e-2] == G[1e-3]
