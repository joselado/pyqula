"""The paired mean field at a filling holds its charge on a coarse mesh.

The offset of the chemical potential of superscf.BdGFermiLevel moves by
-(N-N0)/kappa, with kappa the compressibility of the normal state from two
Fermi searches at filling +- 0.05. On the triangular lattice at nk=8 the
level E=-2 holds every filling from below 0.1 to above 0.3, so both
searches returned -2, kappa came out 2e5 instead of about 1, the offset
crawled by 3e-7 per iteration and the loop took the crawl for
convergence: 0.5156 electrons per cell for a requested 0.4, on a state
with a gap of 0.33, and a warning that blamed a missing gap. The window
now widens until the two levels differ by max(1e-6, 10 T), so the repair
also acts at a finite temperature, and a loop whose offset moves by steps
below the tolerance while the charge is off (a level that holds the
widest window, or a shell split by about 1e-5) is refused with what held
the charge. The charge here is counted by hand from the eigenvectors of
the converged Hamiltonian on the mesh of the loop."""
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


@pytest.mark.parametrize("U,filling,gap", [(-1.5, 0.2, 0.2)])
def test_triangular_paired_state_holds_its_charge_at_nk8(U, filling, gap, capsys):
    np.random.seed(1)
    h = geometry.triangular_lattice().get_hamiltonian()
    h.turn_nambu()
    hm = h.get_mean_field_hamiltonian(U=U, filling=filling, mf="swave",
                                      nk=NK)
    charge, emin = _charge_and_gap(hm)
    assert abs(charge - 2*filling) < 1e-3 # 0.5156 before
    assert emin > gap # a gapped state, 0.33 on this mesh
    assert "holds the requested charge" not in capsys.readouterr().out


def _split(eps):
    """the triangular lattice with the hopping along a1 scaled by 1+eps,
    which splits the level E=-2 of the mesh nk=8 into a shell of five
    levels about eps apart"""
    from pyqula.multihopping import MultiHopping
    h = geometry.triangular_lattice().get_hamiltonian()
    d = h.get_dict()
    for key in [(1, 0, 0), (-1, 0, 0)]: d[key] = d[key]*(1. + eps)
    h.set_multihopping(MultiHopping(d))
    h.turn_nambu()
    return h


def test_a_shell_split_below_the_bands_is_refused_and_a_temperature_resolves_it():
    """two Fermi levels 5.9e-6 apart gave kappa=3.4e4, an offset that moved
    by 1.7e-6 per iteration and 0.514 electrons per cell for 0.4 when the
    loop stopped; at T=1e-5 the window widens past the shell"""
    from pyqula.scftk.convergence import MeanFieldConvergenceError
    np.random.seed(1)
    with pytest.raises(MeanFieldConvergenceError, match="a shell of levels"):
        _split(1e-5).get_mean_field_hamiltonian(U=-1.5, filling=0.2,
                mf="swave", nk=NK, T=1e-7, maxiter=200)
    np.random.seed(1)
    hm = _split(1e-5).get_mean_field_hamiltonian(U=-1.5, filling=0.2,
            mf="swave", nk=NK, T=1e-5)
    assert abs(_charge_and_gap(hm)[0] - 0.4) < 1e-3
