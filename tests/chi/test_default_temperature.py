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
from pyqula.chitk.chiAB import chiAB_q
from pyqula.chitk.pairchi import pair_chi0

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


@pytest.mark.parametrize("mz", [0.3])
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
