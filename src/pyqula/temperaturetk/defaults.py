"""The default temperature of each family of routines, in one place.

T=None does not mean the same thing in every routine, because the
routines need different things from the occupations. They come in five
families, listed in one table of the user guide (the temperature section
of documentation/guide/optical-conductivity.md):

- The Kubo family, the response functions that take a broadening delta
  (the optical conductivity, the SHG, the photocurrents and the
  nonlinear conductivity, the KPM optics and dc conductivity, the charge
  and spin susceptibilities of chiAB_q and of the routes built on it):
  T=None is T=delta. Their intraband (Drude) channel, and the degenerate
  pairs of a susceptibility, are weighted by -df/dE, which is zero on every
  point of a k-mesh at T=0. T=delta resolves it on the same mesh that
  resolves the broadening. Resolved by kubo_temperature. Two exceptions:
  the responses dressed on a mean field (the family below), whose
  Goldstone zero needs the occupations the mean field was converged
  with, and the dc conductivity of kpmkubo with mode="singleshot", where
  T=None is the formula at T=0.
- The Fermi-surface family, the dc routines weighted by -df/dE (or its
  derivatives) that have no broadening to follow (the Drude weight and
  its sum rule, the Berry curvature dipole, the nonlinear dc and the
  nonlinear Drude conductivities, the Fermi volume they are compared
  with, the RKKY coupling): T=None is FERMI_SURFACE_T times the largest
  hopping of the Hamiltonian (multicell.hopping_scale). Resolved by
  fermi_surface_temperature.
- The Fermi-sea family, whose T=0 limit is exact on a mesh (the anomalous
  Hall conductivity, get_fermi4filling): T=None is FERMI_SEA_T, the step.
  Resolved by fermi_sea_temperature.
- The spin responses dressed on a converged mean field: the pair-basis
  ladder (chitk/pairchi.py) and the RPA of chitk/spinchi.py on either
  basis (get_magnon_bands with method="pair" or "rpa", get_spinchi_full
  and get_spinchi_ladder with RPA=True, and get_iets_ldos and
  get_qdos_iets built on them) read h.temperature, the temperature the
  loop was converged at, since their Goldstone zero is exact only with
  the occupations of the loop, in a metal. Without a mean-field
  temperature they keep their own default (a step in pair_chi0, T=delta
  on the routes of chitk/spinchi.py). The
  bare responses (RPA=False, get_chi) and the bond-only spinon saddle
  (h.site_spin_vertex) keep T=delta. Resolved by mean_field_temperature.
  The charge response get_densitychi_RPA and get_plasmon_bands are in
  this family when they dress with the onsite interaction that the loop
  recorded (chitk/densitychi.py, chitk/channelchi.py): the response is
  then the derivative of the loop, and in a superconductor the zero
  mode of the phase needs the occupations of the loop. With a U of the
  call on a Hamiltonian that recorded none, or with a recorded
  interaction between sites, they are in the Kubo family, T=delta.
  The Kondo tunneling spectrum of the spinons (kondotk/spinonspectrum.py,
  SpinonHamiltonian.get_kondo_spectrum) takes the spinon occupations at
  h.temperature too, and the temperature T of the electrodes otherwise,
  and the spin response of the moments of a Kondo lattice
  (kondotk/momentchi.py, get_moment_spinchi) takes h.temperature, and
  T=delta without a loop temperature.
  The responses of this family also take the ensemble of the loop
  (h.holds_filling): for a loop that held its filling they hold the
  number of electrons at q=0 and in a 0D Hamiltonian
  (chitk.channelchi.fixed_number). The dressed ones, and the TDHF
  magnons of bsetk/spinflip.py, take the k-mesh of the loop too (h.nk),
  and refuse another nk (chitk.channelchi.loop_nk).
- The density-matrix family (get_density_matrix, get_filling, get_vev,
  get_magnetization) reads h.temperature, the temperature the mean field
  was converged at. That rule lives in densitymatrix.default_smearing,
  not here, since it needs the Hamiltonian. Their default k-mesh
  is the one of the loop too, except where a loop with simplex weights
  leaves a sum over the points (occupations.readout_nk).
  The superfluid weight of a superconducting mean field (sctk/superfluidweight.py)
  takes h.temperature and the k-mesh of the loop too, and T=0 without a loop
  or for a loop at 1e-4 times the largest hopping or below, whose temperature
  is a numerical step.

A loop at a filling between two whole numbers of states leaves a level
partly filled. The density-matrix family, the dressed spin responses and
the real-space TDHF then take the occupations of the loop at their T, from
the filling the loop held (h.filling, temperaturetk.occupations), so the
level keeps its fraction at any T. The pair bases of the TDHF magnons and
of the excitons take step occupations, and refuse such a state and one
converged at a temperature whose occupations differ from the step.

This module imports nothing from pyqula when it is loaded, so any module can
use it.
"""

FERMI_SURFACE_T = 0.05 # default T of the Fermi-surface family, in units of
        # the largest hopping
FERMI_SEA_T = 0. # default T of the Fermi-sea family, the step


def kubo_temperature(T,delta):
    """The temperature of a response with broadening delta: T if given,
    else delta"""
    if T is None: return delta
    return T


def fermi_surface_temperature(T,h):
    """The temperature of a Fermi-surface routine on the Hamiltonian h: T if
    given, else FERMI_SURFACE_T times the largest hopping of h, so that the
    result does not depend on the unit of energy"""
    if T is not None: return T
    from ..multicell import hopping_scale
    return FERMI_SURFACE_T*(hopping_scale(h) or 1.) # a zero h has no unit


def fermi_sea_temperature(T):
    """The temperature of a Fermi-sea routine: T if given, else
    FERMI_SEA_T"""
    if T is None: return FERMI_SEA_T
    return T


def mean_field_temperature(h,T,default):
    """The temperature of a response dressed on the mean field h: T if
    given, else the temperature the self-consistent loop of h was
    converged at (h.temperature), else default, the routine's own rule
    for a Hamiltonian that does not come from a loop (None for a step)"""
    if T is not None: return T
    Th = getattr(h,"temperature",None) # absent on older pickles
    if Th is not None and Th>0.: return Th
    return default
