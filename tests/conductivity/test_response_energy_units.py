"""A response function does not depend on the unit of energy. When every
energy of a Hamiltonian is multiplied by s, a linear conductivity does not
change and a susceptibility is divided by s. So the default broadening and
the default frequencies of the optics, of the charge and spin responses, of
the IETS and of the dc conductivity have to follow the hopping."""
import functools

import numpy as np
import pytest

from pyqula import geometry, chi, timeevolution
from pyqula.chitk import localspinchi, pairchi, pmrkky, responsewinding
from pyqula.chitk.epsilon import epsilonk
from pyqula.bsetk.interaction import density_interaction
from pyqula.bsetk.realspace import TruncatedTDHF
from pyqula.conductivitytk import shg

CHAIN = geometry.chain()
HONEYCOMB = geometry.honeycomb_lattice()
ISLAND = geometry.chain(6)
ISLAND.dimensionality = 0


def _chain(s):
    """A metal in a magnetic field"""
    h = CHAIN.get_hamiltonian()
    h.add_zeeman([0., 0.1, 0.2])
    h.add_onsite(0.3)
    return h*s


def _haldane(s):
    h = HONEYCOMB.get_hamiltonian(has_spin=False)
    h.add_haldane(0.05)
    h.add_sublattice_imbalance(0.4)
    return h*s


def _island(s):
    h = ISLAND.get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    return h*s


def _split_chain(s):
    """A metal whose two spins are split by much less than the broadening:
    the pairs of the two spins are not degenerate, in any unit"""
    h = CHAIN.get_hamiltonian()
    h.add_onsite(0.3)
    h.add_zeeman([0., 0., 1e-6])
    return h*s


def _exciton_map(s, method="dense"):
    h = _haldane(s)
    return h.get_exciton_structure_factor(qpath=[Q], nk=4, method=method,
            V=density_interaction(h, V1=0.3*s))[1:]


@functools.lru_cache
def _neel_ring():
    g = geometry.chain().get_supercell(4)
    g.get_sublattice()
    return g.get_hamiltonian().get_mean_field_hamiltonian(U=4., filling=0.5,
            nk=1, mf="antiferro", tol=1e-9)


def _close_levels(s):
    """The charge response at a frequency close to zero and the correlator in
    time of a ring with two levels split by 1e-6 at the Fermi energy. A
    response times s and the correlator at the time t/s do not change"""
    g = CHAIN.get_supercell(4)
    m = np.array(g.get_hamiltonian(has_spin=False).get_hk_gen()([0., 0., 0.]))
    m[0, 0] += 1e-6
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.intra = m*s
    x = chi.chargechi(h, es=np.array([0., 5e-6])*s, delta=1e-5*s,
            temp=1e-2*s)[1]
    return 0., np.append(x*s, timeevolution.evolve_chi(h)(1e6/s))


def _both(out):
    """The frequencies and the response of a routine that returns both"""
    return out[0], out[1]


NONE = {(0, 0, 0): np.zeros((2, 2))} # no electron-hole interaction
EXACT = dict(trace="exact", nk=2) # no random vectors in the KPM
PAIRS = [(0, 0, (0, 0, 0)), (1, 1, (0, 0, 0))]
Q = [0.1, 0., 0.]
W = np.array([0.4, 1.3]) # frequencies, where they have no default

# name: (power of the energy, the frequencies and the response with the
# default broadening)
ROUTINES = {
    "optical conductivity": (0, lambda s: _both(
        _haldane(s).get_optical_conductivity(nk=8))),
    "optical conductivity, kpm": (0, lambda s: _both(
        _haldane(s).get_optical_conductivity(integration="kpm", **EXACT))),
    "dc conductivity": (0, lambda s: (0., _chain(s).get_dc_conductivity(
        component="xx", **EXACT))),
    "dielectric function": (-1, lambda s: _both(
        _haldane(s).get_dielectric_function(energies=W*s, nk=8, thickness=1.,
            component="xx", eps_inf=0.))),
    "second harmonic": (-1, lambda s: _both(
        _haldane(s).get_shg_conductivity(nk=8, components="xxx"))),
    "second harmonic, length gauge": (-1, lambda s: (0., shg.sigma2_length(
        _haldane(s), W*s, W*s, nk=8, components="xxx"))),
    "third order": (-2, lambda s: _both(
        _haldane(s).get_nonlinear_conductivity(order=3, nk=8,
            components="xxxx"))),
    "injection current": (0, lambda s: _both(
        _haldane(s).get_injection_current(nk=8, components="yyy"))),
    "shift current": (-1, lambda s: _both(
        _haldane(s).get_shift_current(nk=8, components="xxx"))),
    "excitonic conductivity": (0, lambda s: _both(
        _haldane(s).get_excitonic_optical_conductivity(nk=6, kernel="none", V=NONE))),
    "excitonic second harmonic": (-1, lambda s: _both(
        _haldane(s).get_excitonic_shg_conductivity(nk=6, kernel="none",
            V=NONE, components="xxx"))),
    "charge response": (-1, lambda s: _both(_chain(s).get_chi(q=Q, nk=20))),
    "charge response, kpm": (-1, lambda s: _both(_chain(s).get_kpm_chi(q=Q,
        **EXACT))),
    "charge response of the bands": (-1, lambda s: _both(
        chi.pmchi(_chain(s), nk=20))),
    "charge response of an island": (-1, lambda s: _both(
        chi.chargechi(_island(s)))),
    "charge response along an island": (-1, lambda s:
        chi.chargechi_reciprocal(_island(s), write=False)[1:]),
    "nesting": (-1, lambda s: (0., epsilonk(_haldane(s), nk=6,
        verbose=False)[0])),
    "spin response": (-1, lambda s: _both(
        _chain(s).get_spinchi_full(q=Q, nk=20))),
    "spin response of the sites": (-1, lambda s: _both(
        localspinchi.bare_spin_chi(_chain(s), q=Q, nk=20))),
    "raising response": (-1, lambda s: _both(
        localspinchi.bare_raising_chi(_chain(s), nk=6))),
    "spin response of a pair": (-1, lambda s: (0., pairchi.pair_chi0(
        _chain(s), PAIRS, q=Q, nk=20))),
    "static spin response": (0, lambda s: (0.,
        localspinchi.static_kernel_eigenvalues(_chain(s),
            {(0, 0, 0): -s*np.identity(3)}, Q, nk=20).real)),
    "spin response off the real axis": (-1, lambda s: (0.,
        responsewinding.bare_spin_chi_complex(_chain(s), Q, 0.3j*s, nk=20))),
    "IETS": (-1, lambda s: (0., _chain(s).get_iets_ldos(e=0.5*s, nk=20)[1])),
    "IETS along q": (-1, lambda s: _chain(s).get_qdos_iets(nq=3, nk=10,
        write=False)[1:]),
    "excitons": (-1, _exciton_map),
    "excitons, Chebyshev": (-1, lambda s: _exciton_map(s, method="kpm")),
    "spin response in real space": (-1, lambda s: (0.,
        TruncatedTDHF(_neel_ring()*s).spin_response(q=(1., 0., 0.)))),
    "two spins almost degenerate": (-1, lambda s: (0.,
        _split_chain(s).get_spinchi_full(q=[0., 0., 0.], energies=[0.],
            nk=20)[1])),
    "ring with two close levels": (0, _close_levels),
    "local potential": (0, lambda s: (0., pmrkky.rkky_atom(_island(s),
        i=2))),
}


@pytest.mark.parametrize("name", ROUTINES)
def test_default_response_follows_the_hopping(name):
    power, f = ROUTINES[name]
    w0, x0 = [np.array(x) for x in f(1.)]
    size = np.max(np.abs(x0))
    assert size > 0.
    for s in [1e-3, 1e3]:
        w, x = [np.array(x) for x in f(s)]
        assert np.allclose(w/s, w0, rtol=1e-12)
        assert np.max(np.abs(x/s**power - x0)) < 1e-6*size
