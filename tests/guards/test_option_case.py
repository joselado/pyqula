"""The formalism names (mode=, integration=, backend=, kernel=) are read in
any case: "KPM", "kpm" and "Kpm" select the same branch, through the one
keywords.canonical() every registry check calls. An unknown name still
raises the routine's own error, with the canonical names in it."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import keywords


def _registries():
    """(label, names) of the registries that canonical() folds"""
    from pyqula import dos, ldos, topology
    from pyqula.scftk import densitydensity, spinspin
    from pyqula.kpmtk import kernels
    from pyqula.conductivitytk import kubo, kpmkubo, shg
    from pyqula.topologytk import anomaloushall, orbitalmagnetization
    from pyqula.chitk import chiAB, qpi
    from pyqula.greentk import selfenergy
    return [("dos modes",dos._dos_modes),
            ("dos integrations",dos._integrations),
            ("ldos integrations",ldos._integrations),
            ("mean-field integrations",densitydensity.dm_integrations),
            ("spin-spin integrations",spinspin._INTEGRATIONS),
            ("KPM kernels",kernels._damping),
            ("KPM conductivity kernels",kpmkubo._kernels),
            ("dc conductivity modes",kpmkubo._dc_modes),
            ("Chern integrations",topology._chern_integrations),
            ("optics integrations",kubo._integrations),
            ("SHG integrations",shg._integrations),
            ("SHG gauges",shg._gauges),
            ("anomalous Hall integrations",anomaloushall._integrations),
            ("orbital magnetization modes",orbitalmagnetization._modes),
            ("response integrations",chiAB._integrations),
            ("response broadenings",chiAB._broadenings),
            ("QPI modes",qpi.QPI_MODES),
            ("selfenergy modes",selfenergy._selfenergy_modes)]


@pytest.mark.parametrize("label,names",_registries())
def test_no_two_names_differ_only_in_case(label,names):
    assert keywords.case_collisions(names)==[], label


def _honeycomb():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_sublattice_imbalance(0.2)
    return h


def test_dos_mode_in_any_case():
    h = _honeycomb()
    es = np.linspace(-1.,1.,11)
    (_,d0) = h.get_dos(energies=es,mode="ED",nk=10,delta=0.1,write=False)
    for mode in ["ed","Ed"]:
        (_,d) = h.get_dos(energies=es,mode=mode,nk=10,delta=0.1,write=False)
        assert np.allclose(d,d0)
    (_,d0) = h.get_dos(energies=es,mode="ED",integration="triangle",nk=10,
            write=False)
    (_,d) = h.get_dos(energies=es,mode="ed",integration="Triangle",nk=10,
            write=False)
    assert np.allclose(d,d0)


def test_dos_unknown_mode_lists_the_canonical_names():
    h = _honeycomb()
    with pytest.raises(ValueError,match="KPM"):
        h.get_dos(mode="kmp",write=False)


def test_kdos_and_ldos_modes_in_any_case():
    h = _honeycomb()
    es = np.linspace(-1.,1.,5)
    k0 = h.get_kdos_bands(mode="ED",nk=4,energies=es,write=False)
    k1 = h.get_kdos_bands(mode="ed",nk=4,energies=es,write=False)
    assert np.allclose(np.array(k0),np.array(k1))
    l0 = h.get_ldos(e=0.5,mode="arpack",nk=4,delta=0.1,nrep=1,write=False)
    l1 = h.get_ldos(e=0.5,mode="ARPACK",nk=4,delta=0.1,nrep=1,write=False)
    assert np.allclose(l0[2],l1[2])


def test_chern_integration_in_any_case():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_haldane(0.1)
    c0 = h.get_chern(nk=10)
    c1 = h.get_chern(nk=10,integration="GRID")
    assert np.isclose(c0,c1)


def test_mean_field_integration_in_any_case():
    h = geometry.chain().get_hamiltonian()
    h.turn_spinful()
    kw = dict(U=2.,filling=0.5,mf="ferro",nk=4)
    hs = [h.get_mean_field_hamiltonian(integration=i,**kw)
            for i in ["ed","ED"]]
    k = [0.1,0.,0.]
    assert np.allclose(hs[0].get_hk_gen()(k),hs[1].get_hk_gen()(k))


def test_kpm_kernel_in_any_case():
    from pyqula.kpmtk import kernels
    mus = np.ones(10)
    assert np.allclose(kernels.damp(mus,kernel="Jackson"),
            kernels.damp(mus,kernel="jackson"))
    with pytest.raises(ValueError,match="jackson"):
        kernels.check_kernel("jacksn")
