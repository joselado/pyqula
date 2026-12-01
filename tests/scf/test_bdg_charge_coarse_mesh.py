"""The paired mean field at a filling holds its charge on a coarse mesh.

The offset of the chemical potential of superscf.BdGFermiLevel moves by
-(N-N0)/kappa, with kappa the compressibility of the normal state from two
Fermi searches at filling +- 0.05. On the triangular lattice at nk=8 the
level E=-2 holds every filling from below 0.1 to above 0.3, so both
searches returned -2, kappa came out 2e5 instead of about 1, the offset
crawled by 3e-7 per iteration and the loop took the crawl for
convergence: 0.5156 electrons per cell for a requested 0.4, on a state
with a gap of 0.33, and a warning that blamed a missing gap. The charge
here is counted by hand from the eigenvectors of the converged
Hamiltonian on the mesh of the loop."""
import numpy as np
import pytest

from pyqula import geometry, operators
from pyqula.scftk import superscf

NK = 8


def _dense(m):
    return np.asarray(m.todense() if hasattr(m, "todense") else m)


def _charge_and_gap(h):
    """electrons per cell at T=0 on the mesh, and the smallest |E|"""
    hk = h.get_hk_gen()
    pe = _dense(operators.get_electron(h))
    ks = np.array(h.geometry.get_kmesh(nk=NK))
    n, emin = 0., np.inf
    for k in ks:
        e, w = np.linalg.eigh(_dense(hk(k)))
        emin = min(emin, np.min(np.abs(e)))
        occ = w[:, e < 0]
        n += np.real(np.trace(occ.conj().T @ pe @ occ))
    return n/len(ks), emin


@pytest.mark.parametrize("U,filling,gap", [(-1.5, 0.2, 0.2), (-1.0, 0.05, 0.05)])
def test_triangular_paired_state_holds_its_charge_at_nk8(U, filling, gap, capsys):
    np.random.seed(1)
    h = geometry.triangular_lattice().get_hamiltonian()
    h.turn_nambu()
    hm = h.get_mean_field_hamiltonian(U=U, filling=filling, mf="swave",
                                      nk=NK)
    charge, emin = _charge_and_gap(hm)
    assert abs(charge - 2*filling) < 1e-3 # 0.5156 and 0.0949 before
    assert emin > gap # a gapped state, 0.33 and 0.065 on this mesh
    assert "holds the requested charge" not in capsys.readouterr().out


class _Search:
    """the Fermi search BdGFermiLevel takes, on the normal state"""
    def __init__(self, h):
        self.h = h

    def __call__(self, h, f):
        return self.h.get_fermi4filling(f, nk=NK, T=1e-7)


def _fermi_level(lattice, filling):
    h = lattice().get_hamiltonian()
    hn = h.copy()
    h.turn_nambu()
    return superscf.BdGFermiLevel(h, filling, _Search(hn)), h, hn


def test_the_compressibility_of_a_degenerate_level_is_of_the_size_of_the_bands():
    fl, h, hn = _fermi_level(geometry.triangular_lattice, 0.2)
    assert fl.compressibility(h) < 10. # 2e5 before


def test_the_compressibility_away_from_a_degenerate_level_does_not_move():
    """a single window of df=0.05, bit for bit"""
    fl, h, hn = _fermi_level(geometry.square_lattice, 0.3)
    dmu = (hn.get_fermi4filling(0.35, nk=NK, T=1e-7)
           - hn.get_fermi4filling(0.25, nk=NK, T=1e-7))
    assert dmu > 1e-6
    assert fl.compressibility(h) == 2.*0.05*(h.intra.shape[0]//2)/dmu
