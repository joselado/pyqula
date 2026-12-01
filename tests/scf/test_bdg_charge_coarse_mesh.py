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


@pytest.mark.parametrize("T", [1e-6, 1e-4, 1e-3, 1e-2])
def test_the_charge_is_held_at_a_finite_temperature(T, capsys):
    """the temperature of the Fermi search set the threshold of the
    window: 0.5156 at T=1e-6 and no convergence at 1e-4 and 1e-3 before"""
    np.random.seed(1)
    h = geometry.triangular_lattice().get_hamiltonian()
    h.turn_nambu()
    hm = h.get_mean_field_hamiltonian(U=-1.5, filling=0.2, mf="swave",
                                      nk=NK, T=T)
    charge, emin = _charge_and_gap(hm)
    assert abs(charge - 0.4) < 1e-3 # a gap of 0.33 >> T: the T=0 count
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


def test_a_flat_band_that_holds_the_widest_window_is_refused_at_low_temperature():
    """the flat band of the kagome lattice at E=-2 holds every filling from 0
    to 0.34, so no finite difference of the normal state resolves it at
    T=1e-7; at T=1e-2 the difference is clipped at 10 T and holds"""
    from pyqula.scftk.convergence import MeanFieldConvergenceError
    h = geometry.kagome_lattice().get_hamiltonian()
    h.turn_nambu()
    np.random.seed(1)
    with pytest.raises(MeanFieldConvergenceError,
                       match="one level of the mesh, which holds every filling"):
        h.copy().get_mean_field_hamiltonian(U=-1.5, filling=0.15,
                mf="swave", nk=NK, T=1e-7)
    np.random.seed(1)
    hm = h.copy().get_mean_field_hamiltonian(U=-1.5, filling=0.15,
            mf="swave", nk=NK, T=1e-2)
    assert abs(_charge_and_gap(hm)[0] - 0.15*6) < 1e-3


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


# The window widens until the two levels differ by max(1e-6, 10 T): the
# search at T returns chemical potentials a few T apart for two fillings
# of one level, so with 1e-6 alone the widening stopped above T of about
# 3e-7 and kappa was 1.3e5 at T=1e-6. The bands give the same kappa at
# every T far below the distance to the next levels.
@pytest.mark.parametrize("T", [1e-6, 1e-5, 1e-4])
def test_the_widened_window_acts_at_a_finite_temperature(T):
    h = geometry.triangular_lattice().get_hamiltonian()
    hn = h.copy()
    h.turn_nambu()
    k0 = superscf.finite_difference_compressibility(
            lambda f: hn.get_fermi4filling(f, nk=NK, T=1e-7), 0.2, 2)
    fl = superscf.BdGFermiLevel(h, 0.2,
            lambda hh, f: hn.get_fermi4filling(f, nk=NK, T=T), T=T)
    assert abs(fl.compressibility(h)/k0 - 1.) < 0.05 # 1.3e5 at T=1e-6 before


def test_a_level_that_holds_the_widest_window_is_clipped_at_the_threshold():
    """one energy for every filling: the window goes to its widest and the
    difference is clipped at max(1e-6, 10 T)"""
    for T, resolved in [(0., 1e-6), (1e-3, 1e-2)]:
        kappa, df, dmu, res = superscf.finite_difference_compressibility(
                lambda f: -2., 0.2, 2, T=T, full=True)
        assert res == resolved and dmu == 0.
        assert df == pytest.approx(0.99*0.2)
        assert kappa == pytest.approx(2.*df*2/resolved)


def _blind(window, held=None, gain=1., residual=1e-7):
    """a BdGFermiLevel left by a loop whose offset crawled"""
    h = geometry.triangular_lattice().get_hamiltonian()
    h.turn_nambu()
    fl = superscf.BdGFermiLevel(h, 0.2, None)
    fl.kappa, fl.window, fl.held = 3.4e4, window, held
    fl.error, fl.gain, fl.residual = 0.115, gain, residual
    return fl


def test_a_charge_the_tolerance_cannot_see_is_named():
    """the offset moved by less than tol while the charge stayed off, so
    the step was set by a kappa far too large: the loop stops on its field
    (charge_miss is zero), the charge makes it not converged, and the
    message says what held the charge and what to do"""
    cases = {"a shell of levels": (0.05, 1e-5, 1e-6),
             "one level of the mesh": (0.198, 0., 1e-6),
             "a larger smearing": None} # kappa given by the ultracell
    for text, window in cases.items():
        fl = _blind(window)
        assert fl.blind(1e-5) and fl.charge_miss(1e-5) == 0.
        assert fl.cause(1e-5) == "paired"
        msg = fl.held_message()
        assert text in msg and "nk=" in msg and "fermi=" in msg
        assert "mu=" not in msg.replace("fermi=", "") # refused keyword
    assert "by only 1.0e-05" in _blind((0.05, 1e-5, 1e-6)).held_message()


def test_a_charge_held_by_something_else_is_named_too():
    """the window of the pairing and the changes of sign hold the charge
    whatever the loop does; a reduced gain or a step above the tolerance
    is a loop that is still moving, whose charge the loop keeps holding"""
    for kw, text in [(dict(held="window"), "window of the pairing"),
                     (dict(held="flips"), "kept changing sign")]:
        fl = _blind((0.05, 1e-5, 1e-6), **kw)
        assert fl.cause(1e-5) == "paired" and text in fl.held_message()
    for kw in [dict(gain=0.25), dict(residual=1e-4)]:
        fl = _blind((0.05, 0.3, 1e-6), **kw) # the bands, not a shell
        assert not fl.blind(1e-5) and fl.charge_miss(1e-5) == 0.115
        assert fl.cause(1e-5) == "charge"
        assert "larger maxiter" in fl.held_message()
