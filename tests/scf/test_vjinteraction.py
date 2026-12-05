import numpy as np

from pyqula import geometry
from pyqula import meanfield

MAXERROR = 1e-6


def test_vjinteraction_reduces_to_jinteraction_with_only_J():
    """VJinteraction combines density-density (V/U) and spin-spin exchange
    (isotropic J1/J2/J3 plus an optional J1x/J1y/J1z anisotropic correction
    on the first-neighbor shell) mean field into one SCF loop. With
    V1=V2=V3=U=0 and only J1z set (pure Sz-Sz, since J1 defaults to 0), it
    must reduce exactly to Jinteraction's J1z-only case."""
    g = geometry.chain()
    h1 = g.get_hamiltonian(has_spin=True)
    scf_j = meanfield.Jinteraction(h1, J1z=-2.0, mf="ferroZ", nk=10,
            tol=MAXERROR, mix=0.3, maxiter=300, filling=0.2)
    h2 = g.get_hamiltonian(has_spin=True)
    scf_vj = meanfield.VJinteraction(h2, J1z=-2.0, mf="ferroZ", nk=10,
            tol=MAXERROR, mix=0.3, maxiter=300, filling=0.2)
    assert scf_j.converged and scf_vj.converged
    assert np.isclose(scf_j.total_energy, scf_vj.total_energy, atol=1e-4), \
        (scf_j.total_energy, scf_vj.total_energy)
    m_j = scf_j.hamiltonian.get_magnetization()
    m_vj = scf_vj.hamiltonian.get_magnetization()
    assert np.mean(np.abs(m_j - m_vj)) < 1e-3


def test_vjinteraction_reduces_to_vinteraction_with_only_V():
    """With J1x=J1y=J1z=0, VJinteraction must reduce exactly to Vinteraction
    (here exercised through its U onsite Hubbard term)."""
    g = geometry.chain()
    h1 = g.get_hamiltonian(has_spin=True)
    scf_v = meanfield.Vinteraction(h1, U=10.0, mf="ferro", nk=10,
            tol=MAXERROR, mix=0.3, filling=0.2)
    h2 = g.get_hamiltonian(has_spin=True)
    scf_vj = meanfield.VJinteraction(h2, U=10.0, mf="ferro", nk=10,
            tol=MAXERROR, mix=0.3, maxiter=300, filling=0.2)
    assert scf_v.converged and scf_vj.converged
    assert np.isclose(scf_v.total_energy, scf_vj.total_energy, atol=1e-4), \
        (scf_v.total_energy, scf_vj.total_energy)
    m_v = scf_v.hamiltonian.get_magnetization()
    m_vj = scf_vj.hamiltonian.get_magnetization()
    assert np.mean(np.abs(m_v - m_vj)) < 1e-3
