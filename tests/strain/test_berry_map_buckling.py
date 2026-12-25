import numpy as np
import pytest

from pyqula import geometry
from pyqula import klist
from pyqula import topology
from pyqula.strain import graphene_buckling


@pytest.mark.slow
def test_berry_map_buckling_matches_reference(tmp_path, monkeypatch):
    """The spatially resolved Berry curvature at one energy of a buckled
    (non-uniform strain) honeycomb supercell, at a small size (supercell(4)
    instead of 16), with the valley operator: its sum over the orbitals is
    dOmega/dE, the energy-resolved curvature whose sign is fixed by the
    Wilson Chern number, at the same kpoints, energy and broadening. The
    LDOS summed over the sites is the density of states of the same kpoints
    with the same broadening, delta=1e-3"""
    monkeypatch.chdir(tmp_path)
    g = geometry.honeycomb_lattice()
    g = g.get_supercell(4)
    h = g.get_hamiltonian(has_spin=False)

    omega = np.pi * 2. / np.sqrt(g.a1.dot(g.a1))
    pot = graphene_buckling(omega=omega, dt=0.2, geometry=g)
    h.add_strain(pot, mode="non_uniform")
    h.shift_fermi(0.1)

    (x, y, d) = h.get_ldos(e=0., nk=2, delta=1e-3, nrep=1)
    b = topology.Omega_rmap(h, k=[0., 0., 0.0], nrep=3, nk=2,
            integral=False, eps=1e-4, delta=1e-2, operator="valley")
    ref = np.mean([topology.dOmega_dE(h, k=k, e=0., delta=1e-2, dk=1e-4,
                   operator=h.get_operator("valley")) for k in klist.kmesh(2, nk=2)])

    es = np.array([np.linalg.eigvalsh(h.get_hk_gen()(k))
                   for k in klist.kmesh(2, nk=2)])
    dos = np.sum(1e-3/(np.pi*(es**2 + 1e-6)))/len(es)
    assert np.isclose(np.sum(d), dos, rtol=1e-6)
    assert np.abs(ref) > 1e-4
    assert np.isclose(np.sum(b), ref, rtol=1e-3)
