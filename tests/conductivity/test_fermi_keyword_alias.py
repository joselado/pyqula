"""mu= of the nonlinear Drude conductivity was the old name of fermi=, the
chemical potential keyword of the other conductivities. Since 28 November
2026 it raises a TypeError that names fermi="""
import pytest

from pyqula import specialhamiltonian, conductivity


def test_mu_is_refused_in_the_nonlinear_drude_conductivity():
    h = specialhamiltonian.xwave_magnet(wave="d",J=0.3,t=-1.)
    kw = dict(field="x",current="y",nk=12,T=0.05)
    h.get_nonlinear_drude_conductivity(fermi=-3.,**kw)
    match = "mu=, which was renamed fermi="
    with pytest.raises(TypeError,match=match):
        h.get_nonlinear_drude_conductivity(mu=-3.,**kw)
    with pytest.raises(TypeError,match=match):
        conductivity.fermi_volume(h,nk=12,mu=-3.)
    with pytest.raises(TypeError,match=match):
        h.get_nonlinear_drude_orders(lmax=2,nk=12,mu=-3.)
