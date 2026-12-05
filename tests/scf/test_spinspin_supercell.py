import numpy as np

from pyqula import geometry
from pyqula import meanfield

MAXERROR = 1e-6


def test_szsz_supercell_matches_minimal_cell():
    """The self-consistent energy per atom (and magnetization pattern) of
    an SzSz calculation must be the same whether computed in the minimal
    (1-atom) cell or an N-times supercell of it -- the physics is the same
    lattice, just described with a bigger repeated unit. The two k-meshes
    must be scaled consistently (nk_supercell = nk_minimal/N, so both
    sample the same physical k-points folded into the smaller BZ) for
    exact agreement -- an under-resolved or mismatched supercell k-mesh
    shows up as ordinary k-convergence noise, not a bug."""
    g = geometry.chain()
    nk0 = 60

    h1 = g.get_hamiltonian(has_spin=True)
    scf1 = meanfield.SzSz(h1, J1=-2.0, mf="ferroZ", nk=nk0, tol=MAXERROR,
            mix=0.3, filling=0.2)
    assert scf1.converged
    m1 = scf1.hamiltonian.get_magnetization()

    for n in (2, 3):
        gn = g.get_supercell(n)
        hn = gn.get_hamiltonian(has_spin=True)
        scfn = meanfield.SzSz(hn, J1=-2.0, mf="ferroZ", nk=nk0//n,
                tol=MAXERROR, mix=0.3, filling=0.2)
        assert scfn.converged
        assert np.isclose(scf1.total_energy, scfn.total_energy/n, atol=1e-5), \
            (n, scf1.total_energy, scfn.total_energy/n)
        mn = scfn.hamiltonian.get_magnetization()
        assert np.allclose(mn, np.tile(m1, (n, 1)), atol=1e-4), (n, m1, mn)
