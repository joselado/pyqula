"""mu= of the nonlinear Drude conductivity is the deprecated name of
fermi=, the chemical potential keyword of the other conductivities"""
import numpy as np
import pytest

from pyqula import specialhamiltonian, conductivity
from pyqula.keywords import PyqulaDeprecationWarning


def test_mu_is_fermi_in_the_nonlinear_drude_conductivity():
    h = specialhamiltonian.xwave_magnet(wave="d",J=0.3,t=-1.)
    kw = dict(field="x",current="y",nk=12,T=0.05)
    s_new = h.get_nonlinear_drude_conductivity(fermi=-3.,**kw)
    with pytest.warns(PyqulaDeprecationWarning,match="mu="):
        s_old = h.get_nonlinear_drude_conductivity(mu=-3.,**kw)
    assert np.isclose(s_new,s_old)
    with pytest.raises(TypeError,match="both"):
        h.get_nonlinear_drude_conductivity(mu=-3.,fermi=-3.,**kw)
    v_new = conductivity.fermi_volume(h,nk=12,fermi=-3.)
    with pytest.warns(PyqulaDeprecationWarning,match="mu="):
        v_old = conductivity.fermi_volume(h,nk=12,mu=-3.)
    assert np.isclose(v_new,v_old)
    with pytest.warns(PyqulaDeprecationWarning,match="mu="):
        o_old = h.get_nonlinear_drude_orders(lmax=2,nk=12,mu=-3.)
    assert np.allclose(o_old,h.get_nonlinear_drude_orders(lmax=2,nk=12,
        fermi=-3.))
