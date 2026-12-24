"""Souza-Marzari-Vanderbilt disentanglement (``num_wann`` smaller than the
selected band range, plus an optional frozen inner window) as wired into
``get_wannier_hamiltonian``.

These tests assert invariants rather than recorded numbers, because the
invariants are exactly what disentanglement promises, while the numbers
depend on which local optimum of Omega_I the Z-matrix iteration lands on.
The default trial projection is deterministic (orbitals picked from the
frozen-window states), so the same call gives the same result, which the
last tests check.

The invariants:

* **frozen states are reproduced exactly.** Every eigenvalue of the
  original Hamiltonian that falls inside the frozen inner window at a
  wannierization-mesh k-point must also be an eigenvalue of the
  reconstructed Wannier Hamiltonian there. That is the defining property
  of the frozen window (SMV Sec. III.C: the frozen states are *kept*,
  not optimized), and it holds for any converged or unconverged
  disentanglement, so it is a real, seed-independent check.
* **nothing outside the outer window leaks in.** The optimal subspace is
  a compression of the outer-window states only, so by Cauchy
  interlacing every eigenvalue of the reconstructed Hamiltonian must lie
  inside ``[dis_win_min, dis_win_max]``. This is the check that actually
  exercises the window-row bookkeeping (``lwindow`` -> which rows of the
  eigenvalue/eigenvector arrays the optimal-subspace matrix refers to);
  with an outer window covering every band it is vacuous, so the test
  below deliberately uses one that cuts.
* **outside the frozen window the original bands are NOT reproduced**,
  and that is the correct behaviour, not a failure -- disentanglement
  trades exact reproduction of a fixed band set for a smoother subspace.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.klist import kmesh


def _mesh_kpoints(nk, dim):
    return [np.asarray(k)[:dim] for k in kmesh(dim, nk=nk)]


def _spectra(h, hw, nk, dim):
    """(original spectrum, Wannier spectrum) at every wannierization-mesh
    k-point, both sorted ascending."""
    f0, fw = h.get_hk_gen(), hw.get_hk_gen()
    out = []
    for k in _mesh_kpoints(nk, dim):
        k3 = np.zeros(3)
        k3[:dim] = k
        out.append((np.sort(np.linalg.eigvalsh(f0(k3))),
                    np.sort(np.linalg.eigvalsh(fw(k3)))))
    return out


def _frozen_reproduction_error(pairs, froz_min, froz_max):
    """Largest distance from a frozen-window eigenvalue of the original
    Hamiltonian to the nearest eigenvalue of the Wannier one, plus how
    many frozen states were checked (a zero count would make the check
    vacuous)."""
    worst, count = 0.0, 0
    for e0, ew in pairs:
        for e in e0[(e0 >= froz_min) & (e0 <= froz_max)]:
            count += 1
            worst = max(worst, float(np.min(np.abs(ew - e))))
    return worst, count


def test_frozen_window_is_reproduced_exactly_on_the_mesh():
    """Graphene's pz bands are the canonical entangled case: the valence
    band is degenerate with the conduction band at K, so no fixed band
    subset is smoothly separable there. Disentangling one Wannier
    function out of both bands, with the deep part of the valence band
    frozen, must reproduce every frozen state exactly."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    froz_max = -1.0

    hw = h.get_wannier_hamiltonian(bands=[0, 1], num_wann=1, nk=12,
                                   dis_froz_max=froz_max, cutoff=0.0)

    assert hw.intra.shape == (1, 1)
    pairs = _spectra(h, hw, nk=12, dim=2)
    worst, count = _frozen_reproduction_error(pairs, -np.inf, froz_max)
    assert count > 50, "frozen window caught too few states to be a real check"
    assert worst < 1e-8


def test_outer_window_bounds_the_reconstructed_spectrum():
    """The row-bookkeeping check. With an outer window that excludes the
    lowest band at some k-points but not others, the optimal subspace is
    built from a *different* set of bands at different k. If the mapping
    from ``lwindow`` to eigenvalue rows were off, an excluded band's
    energy would leak into the reconstruction and show up below
    ``dis_win_min``."""
    g = geometry.chain().supercell(3)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([0.0, 0.3, -0.2])
    win_min, win_max, froz_max = -1.5, 2.5, -0.3

    hw = h.get_wannier_hamiltonian(bands=[0, 2], num_wann=2, nk=12,
                                   dis_win_min=win_min, dis_win_max=win_max,
                                   dis_froz_min=win_min, dis_froz_max=froz_max,
                                   cutoff=0.0)

    lwindow = hw.wannier_run_result.lwindow
    assert not lwindow.all(), "outer window did not actually cut any band"

    pairs = _spectra(h, hw, nk=12, dim=1)
    worst, count = _frozen_reproduction_error(pairs, win_min, froz_max)
    assert count > 0
    assert worst < 1e-8
    for _, ew in pairs:
        assert ew[0] >= win_min - 1e-8
        assert ew[-1] <= win_max + 1e-8


def test_frozen_window_reaching_below_the_outer_one():
    """The lower end of the frozen window lies below all the bands, which is the
    way to freeze every state below an energy. The part inside the outer window
    is frozen, so the states below -1 are exact at the mesh points."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hw = h.get_wannier_hamiltonian(bands=[0, 1], num_wann=1, nk=8, cutoff=0.0,
                                   dis_win_min=-4.0, dis_win_max=0.5,
                                   dis_froz_min=-10.0, dis_froz_max=-1.0)
    worst, count = _frozen_reproduction_error(_spectra(h, hw, nk=8, dim=2), -np.inf, -1.0)
    assert count > 20
    assert worst < 1e-8


def test_outer_window_without_states_at_a_k_point_raises():
    """A gap of width 2 around zero energy and an outer window inside it: no
    state is in the window, and the band at -1 or below is not one."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite([1.0, -1.0])
    with pytest.raises(ValueError):
        h.get_wannier_hamiltonian(bands=[0, 1], num_wann=1, nk=6,
                                  dis_win_min=-0.5, dis_win_max=0.5)


def test_window_argument_without_num_wann_raises():
    """A frozen window with no num_wann would silently skip
    disentanglement altogether (the engine gates on num_bands>num_wann)
    and hand back the plain fixed-window Hamiltonian -- refuse instead."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError):
        h.get_wannier_hamiltonian(bands=[0, 1], nk=6, dis_froz_max=-1.0)


def test_disentanglement_with_bdg_not_implemented():
    """The electron-hole post-processing assumes num_wann == len(bands)
    (the selection has to be pair-closed); disentanglement breaks that."""
    g = geometry.chain()
    h = g.get_hamiltonian(has_spin=True)
    h.setup_nambu_spinor()
    h.add_swave(0.3)
    with pytest.raises(NotImplementedError):
        h.get_wannier_hamiltonian(bands=[0, 3], num_wann=2, nk=6)


def test_disentanglement_of_a_chain_converges_within_the_default_iterations():
    """The Omega_I minimization has a fixed point, the optimal subspace,
    and the default dis_num_iter must reach it in a 1D system. The two
    directions that pyqula pads around a chain carry b-vectors that only
    connect each k-point to itself, so their overlap is the identity and
    they add nothing to Omega_I, but with their large weight they used to
    damp every update of the subspace by about 35 times. Here the default
    call and a call with ten times more iterations must give the same
    subspace, so the same Omega_I and the same band."""
    g = geometry.chain(2)
    h = g.get_hamiltonian(has_spin=False, tij=[1.0, 0.3])
    kw = dict(bands=[0, 1], num_wann=1, nk=12, dis_froz_max=-1.361, cutoff=0.0)

    hw = h.get_wannier_hamiltonian(**kw)
    hw_long = h.get_wannier_hamiltonian(dis_num_iter=2000, **kw)

    pairs = _spectra(h, hw, nk=12, dim=1)
    _, count = _frozen_reproduction_error(pairs, -np.inf, -1.361)
    assert count > 0, "frozen window caught no state"
    om, om_long = (x.wannier_run_result.spread_invariant for x in (hw, hw_long))
    assert abs(om - om_long) < 1e-6 * om_long
    fw, fw_long = hw.get_hk_gen(), hw_long.get_hk_gen()
    for x in np.linspace(0.0, 1.0, 41):
        k = np.array([x, 0.0, 0.0])
        assert np.allclose(np.linalg.eigvalsh(fw(k)), np.linalg.eigvalsh(fw_long(k)),
                           atol=1e-6)
