"""The default temperature of the susceptibilities.

Every susceptibility that takes a broadening delta reads T=None as
T=delta (the Kubo family of temperaturetk/defaults.py), with one exception:
the spin responses dressed on a converged mean field read h.temperature,
since their Goldstone zero needs the occupations of the loop
(tests/chi/test_pair_ladder_mean_field_temperature.py and
tests/chi/test_site_rpa_mean_field_temperature.py), and without a loop the
pair-basis ladder of chitk.pairchi keeps a step. A step has f'=0, so in a metal at q=0 the pair basis at T=None has
no Pauli term, while chiAB_q at T=None has it: the two agree when the pair
basis is given T=delta. The RKKY coupling has no broadening and shares the
default of the Fermi-surface routines.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import localspinchi
from pyqula.chitk.chiAB import chiAB_q
from pyqula.chitk.magneticresponse import rkky_generator
from pyqula.chitk.pairchi import pair_chi0, pair_chi_rpa
from pyqula.temperaturetk.defaults import FERMI_SURFACE_T

NK = 8
DELTA = 0.1 # a temperature T=delta above the level spacing of the mesh
ENERGIES = np.array([0., 0.05, 0.5])


def _metal(mz=0.):
    """Spinful square lattice away from half filling: a metal with one band
    per spin, so at q=0 every pair is degenerate and the static response
    is the Pauli term alone"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(0.4)
    if mz != 0.: h.add_exchange([0., 0., mz])
    return h


def _pairs_and_projectors(h):
    n = h.intra.shape[0]
    pairs = [(a, b, (0, 0, 0)) for i in range(len(h.geometry.r))
             for a in (2*i, 2*i + 1) for b in (2*i, 2*i + 1)]
    pA, pB = [], []
    for (a, b, _) in pairs:
        m = np.zeros((n, n), dtype=np.complex128)
        m[a, b] = 1.
        pA.append(m)
        pB.append(m.conj().T)
    return pairs, np.array(pA), np.array(pB)


@pytest.mark.parametrize("mz", [0., 0.3])
def test_chiAB_q_at_its_default_is_the_pair_basis_at_t_delta(mz):
    """The pair operators c^dag_a c_b of one site have the site-basis
    response of the projectors |a><b|, so pair_chi0 and chiAB_q are two
    routes to one bare response. chiAB_q with no T is pair_chi0 at T=delta"""
    h = _metal(mz)
    pairs, pA, pB = _pairs_and_projectors(h)
    _, site = chiAB_q(h, energies=ENERGIES, q=[0., 0., 0.], nk=NK, pAs=pA,
                      pBs=pB, delta=DELTA)
    site = np.transpose(np.array(site), (1, 2, 0))
    pair = pair_chi0(h, pairs, q=[0., 0., 0.], energies=ENERGIES,
                     delta=DELTA, nk=NK, T=DELTA)
    assert np.max(np.abs(site[:, :, 0])) > 0.05  # the Pauli term is there
    assert np.max(np.abs(site - pair)) < 1e-12


def test_pair_chi0_defaults_to_the_step():
    """Without an exchange field every pair is degenerate at q=0, so the
    step has no response at all there, and T=delta has the Pauli term"""
    h = _metal()
    pairs, _, _ = _pairs_and_projectors(h)
    kw = dict(q=[0., 0., 0.], energies=ENERGIES, delta=DELTA, nk=NK)
    ref = pair_chi0(h, pairs, **kw)
    assert np.array_equal(ref, pair_chi0(h, pairs, T=None, **kw))
    assert np.array_equal(ref, pair_chi0(h, pairs, T=0., **kw))
    assert np.max(np.abs(ref[:, :, 0])) < 1e-12  # no Pauli term at all
    hot = pair_chi0(h, pairs, T=DELTA, **kw)
    assert np.max(np.abs(hot[:, :, 0])) > 0.05


def test_the_public_spin_response_is_the_pair_basis_at_t_delta():
    """The bare spin response of h.get_spinchi_full (site basis) with no T
    is the pair basis with a zero interaction at T=delta"""
    h = _metal(0.3)
    n = h.intra.shape[0]
    kw = dict(energies=ENERGIES, delta=DELTA, nk=NK, q=[0., 0., 0.])
    _, site = h.get_spinchi_full(RPA=False, **kw)
    _, pair = pair_chi_rpa(h, W={(0, 0, 0): np.zeros((n, n))}, T=DELTA, **kw)
    assert np.max(np.abs(np.array(site)[0])) > 0.05
    assert np.max(np.abs(np.array(site) - pair)) < 1e-12


@pytest.mark.parametrize("integration", ["grid", "triangle"])
def test_chiAB_q_defaults_to_delta_on_both_integrations(integration):
    """The triangle integration has an exact T=0 of its own, so this checks
    that chiAB_q hands it T=delta and not T=None"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.4)
    kw = dict(energies=ENERGIES, q=[0.137, 0.211, 0.], nk=NK, delta=DELTA,
              mode="trace", integration=integration)
    ref = np.array(chiAB_q(h, **kw)[1])
    assert np.array_equal(ref, np.array(chiAB_q(h, T=None, **kw)[1]))
    assert np.array_equal(ref, np.array(chiAB_q(h, T=DELTA, **kw)[1]))
    other = np.array(chiAB_q(h, T=0.2, **kw)[1])
    assert np.max(np.abs(ref - other)) > 1e-6*np.max(np.abs(ref))


def test_local_spin_chi_defaults_to_delta():
    h = _metal(0.3)
    kw = dict(q=[0.137, 0.211, 0.], energies=ENERGIES, nk=NK, delta=DELTA)
    ref = localspinchi.bare_spin_chi(h, **kw)[1]
    assert np.array_equal(ref, localspinchi.bare_spin_chi(h, T=None, **kw)[1])
    assert np.array_equal(ref, localspinchi.bare_spin_chi(h, T=DELTA, **kw)[1])


def test_kpm_chi_defaults_to_delta():
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.4)
    A = np.identity(h.intra.shape[0])
    kw = dict(energies=[0., 0.5], A=A, B=A, q=[0.25, 0., 0.], nk=3, npol=60,
              trace="exact", delta=DELTA)
    ref = np.array(h.get_kpm_chi(**kw)[1])
    assert np.array_equal(ref, np.array(h.get_kpm_chi(T=None, **kw)[1]))
    assert np.array_equal(ref, np.array(h.get_kpm_chi(T=DELTA, **kw)[1]))


def test_rkky_shares_the_fermi_surface_default():
    """No broadening to follow, so T=None is FERMI_SURFACE_T, which also
    was its old literal default"""
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.5)
    R = np.array([3, 0, 0])
    ref = rkky_generator(h, nk=60)(R, 0, 0)
    assert ref == rkky_generator(h, T=None, nk=60)(R, 0, 0)
    assert ref == rkky_generator(h, T=FERMI_SURFACE_T, nk=60)(R, 0, 0)
    assert ref != rkky_generator(h, T=0.1, nk=60)(R, 0, 0)
