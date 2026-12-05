"""The formalism names (mode=, integration=, backend=, kernel=) are read in
any case: "KPM", "kpm" and "Kpm" select the same branch, through the one
keywords.canonical() every registry check calls. An unknown name still
raises the routine's own error, with the canonical names in it."""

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
    from pyqula import kdos, spectrum
    from pyqula.fermisurfacetk import singlefs
    from pyqula.bsetk import kernel as bsekernel
    from pyqula.bsetk import gauge as bsegauge
    from pyqula.bsetk import solve as bsesolve
    from pyqula.bsetk import screening as bsescreening
    from pyqula.bsetk import spectral as bsespectral
    from pyqula.bsetk import spinflip, thermalhall
    from pyqula.bsetk import topology as bsetopology
    from pyqula import hamiltonians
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
            ("selfenergy modes",selfenergy._selfenergy_modes),
            ("Berry curvature modes",topology._BERRY_MODES),
            ("kdos modes",kdos._KDOS_MODES),
            ("ldos modes",ldos._LDOS_MODES),
            ("multi-ldos modes",ldos._MULTI_LDOS_MODES),
            ("Fermi surface modes",singlefs._FS_MODES),
            ("Fermi surface backends",singlefs._FS_BACKENDS),
            ("total energy modes",spectrum._TOTAL_ENERGY_MODES),
            ("BSE kernels",bsekernel._kernel_terms),
            ("BSE gauges",bsegauge._modes),
            ("BSE solvers",bsesolve._solvers),
            ("BSE screenings",bsescreening._screenings),
            ("BSE screening channels",bsescreening._channels),
            ("exciton map methods",bsespectral._methods),
            ("exciton map particles",bsespectral._particles),
            ("collective-mode metrics",bsetopology._metrics),
            ("magnon channels",spinflip._magnon_channels),
            ("magnon branch orders",spinflip._branch_orders),
            ("magnon thermal Hall conventions",thermalhall._CONVENTIONS),
            ("magnon band methods",hamiltonians._MAGNON_BAND_METHODS)]


def test_no_two_names_differ_only_in_case():
    """No registry that canonical() folds holds two names that differ only
    in case; every collision of every registry is reported at once"""
    collisions = {label:keywords.case_collisions(names)
                  for (label,names) in _registries()}
    assert {label:c for (label,c) in collisions.items() if c}=={}
