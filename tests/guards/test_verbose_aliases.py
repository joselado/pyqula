"""verbose= is the one name of the switch that prints the progress: info=
(same meaning), silent= (the opposite meaning) and verbosity= (the same
integer level) are its deprecated aliases. get_multildos and get_qpi, which
used to print whatever was asked, take verbose= too."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.keywords import PyqulaDeprecationWarning


def test_silent_is_not_verbose_in_the_bands():
    h = geometry.chain().get_hamiltonian()
    b0 = h.get_bands(nk=10,write=False)
    with pytest.warns(PyqulaDeprecationWarning,match="silent="):
        b1 = h.get_bands(nk=10,write=False,silent=True)
    assert np.allclose(b0,b1)
    with pytest.raises(TypeError,match="both"):
        h.get_bands(nk=10,write=False,silent=True,verbose=False)


def test_silent_is_not_verbose_in_the_classical_spins(capsys):
    from pyqula import classicalspin
    g = geometry.chain().get_supercell(2)
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg()
    sm.minimize_energy(tries=1,verbose=False)
    assert "Minimum energy" not in capsys.readouterr().out
    with pytest.warns(PyqulaDeprecationWarning,match="silent="):
        sm.minimize_energy(tries=1,silent=True)
    assert "Minimum energy" not in capsys.readouterr().out
    with pytest.warns(PyqulaDeprecationWarning,match="silent="):
        sm.minimize_energy(tries=1,silent=False)
    assert "Minimum energy" in capsys.readouterr().out


def test_info_is_verbose_in_the_kpm_dos():
    g = geometry.chain().get_supercell(20)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    kw = dict(energies=np.linspace(-1.,1.,11),delta=0.2,write=False)
    np.random.seed(2)
    (_,d0) = h.get_dos(mode="KPM",verbose=False,**kw)
    np.random.seed(2)
    with pytest.warns(PyqulaDeprecationWarning,match="info="):
        (_,d1) = h.get_dos(mode="KPM",info=False,**kw)
    assert np.allclose(d0,d1)


def test_verbosity_is_verbose_in_the_mean_field():
    h = geometry.chain().get_hamiltonian()
    h.turn_spinful()
    kw = dict(U=2.,filling=0.5,mf="ferro",nk=4)
    h0 = h.get_mean_field_hamiltonian(verbose=0,**kw)
    with pytest.warns(PyqulaDeprecationWarning,match="verbosity="):
        h1 = h.get_mean_field_hamiltonian(verbosity=0,**kw)
    k = [0.2,0.,0.]
    assert np.allclose(h0.get_hk_gen()(k),h1.get_hk_gen()(k))


def test_multildos_prints_only_if_verbose(capsys):
    h = geometry.chain().get_hamiltonian()
    kw = dict(energies=[0.],nk=4,delta=0.1)
    h.get_multildos(**kw)
    assert "LDOS" in capsys.readouterr().out # as it always did
    h.get_multildos(verbose=False,**kw)
    assert capsys.readouterr().out==""


def test_qpi_prints_only_if_verbose(capsys):
    h = geometry.square_lattice().get_hamiltonian()
    kw = dict(energies=[0.],nk=6,write=False)
    out0 = h.get_qpi(**kw)
    assert "Doing" in capsys.readouterr().out # as it always did
    out1 = h.get_qpi(verbose=False,**kw)
    assert capsys.readouterr().out==""
    assert np.allclose(out0[2],out1[2])
