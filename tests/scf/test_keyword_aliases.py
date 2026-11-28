"""The renamed keywords of the mean field keep their old names as
deprecated aliases: the old and the new name give the same mean field,
the old one warns with a PyqulaDeprecationWarning, and passing both
raises TypeError."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.keywords import PyqulaDeprecationWarning


def _chain():
    h = geometry.chain().get_hamiltonian()
    h.turn_spinful()
    return h


def _same(h1,h2):
    for k in ([0.,0.,0.],[0.23,0.,0.]):
        assert np.allclose(h1.get_hk_gen()(k),h2.get_hk_gen()(k))


def _check_alias(call,old,new,value):
    """call(**kw) with new=value, with old=value, and with both"""
    h_new = call(**{new:value})
    with pytest.warns(PyqulaDeprecationWarning,match=old+"="):
        h_old = call(**{old:value})
    _same(h_new,h_old)
    with pytest.raises(TypeError,match="both"):
        call(**{old:value,new:value})


def test_constrains_is_constraints():
    h = _chain()
    def call(**kw):
        return h.get_mean_field_hamiltonian(U=2.,V1=0.5,filling=0.5,
                mf="ferro",nk=4,**kw)
    _check_alias(call,"constrains","constraints",["no_charge"])


@pytest.mark.parametrize("old,new",[("Jz1","J1z"),("Jx1","J1x"),
    ("Jy2","J2y")])
def test_exchange_names_are_shell_then_axis(old,new):
    h = _chain()
    def call(**kw):
        return h.get_exchange_mean_field_hamiltonian(mf="ferroZ",nk=4,
                filling=0.5,**kw)
    _check_alias(call,old,new,-1.)


@pytest.mark.parametrize("method",["get_mean_field_hamiltonian",
    "get_exchange_mean_field_hamiltonian"])
def test_mu_is_fermi(method):
    h = _chain()
    kw = dict(U=2.) if method=="get_mean_field_hamiltonian" else dict(J1z=-1.)
    def call(**k):
        return getattr(h,method)(mf="ferroZ",nk=4,**kw,**k)
    _check_alias(call,"mu","fermi",0.1)


@pytest.mark.parametrize("old,new,value",[("maxite","maxiter",500),
    ("maxerror","tol",1e-7)])
def test_iteration_limit_and_tolerance(old,new,value):
    h = _chain()
    def call(**kw):
        return h.get_mean_field_hamiltonian(U=2.,filling=0.5,mf="ferro",
                nk=4,**kw)
    _check_alias(call,old,new,value)


def test_iteration_limit_of_the_spinless_loop():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    def call(**kw):
        return h.get_mean_field_hamiltonian(V1=1.,filling=0.5,mf="CDW",
                nk=4,**kw)
    _check_alias(call,"maxite","maxiter",500)
