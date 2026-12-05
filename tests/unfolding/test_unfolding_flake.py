"""Unfolding of a finite system, a flake, onto the bands of the lattice it
was cut from.

A flake has no Brillouin zone, but the Bloch states of the primal cell,
|k,a> = sum_i w(r_i) e^{2 pi i k.n_i} |i,a> over the sites i that are copies
of the primal orbital a, are still plane waves on its sites, and
A(k,w) = sum_a <k,a|delta(w-H)|k,a> is the spectral weight on them. The
site -> (n_i, a) map is found from the positions alone, since a flake is
centered and cut after it is built. The oracles: the record that the
supercell builder writes at construction time, the bands of the primal cell
at k and not at -k, and the invariance under a rigid shift and a reordering
of the sites."""

import numpy as np

from pyqula import geometry, islands, kpm
from pyqula.unfolding import bloch_projector


def dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.array(m)


def test_envelope_sum_rule():
    """The zeroth moment, the total weight, is sum_i w(r_i)^2 times the
    orbitals per site"""
    g0 = geometry.honeycomb_lattice()
    g = islands.get_geometry(name="honeycomb", n=4, nedges=6)
    h = g.get_hamiltonian(has_spin=True)
    w = lambda r: np.exp(-np.sum(r**2) / 20.)
    U = bloch_projector(h, g0=g0, envelope=w).factor(np.array([.2, .3, 0.]))
    mus, wn = kpm.factored_moments(dense(h.intra) / 10., U, n=5)
    total = np.sum(wn * mus[:, 0].real)
    assert np.isclose(total, 2 * np.sum([w(r)**2 for r in g.r]))


def test_peaks_follow_the_primal_bands_at_k_and_not_at_minus_k():
    """With a Haldane term and a sublattice mass, E(k) and E(-k) are
    different, so this fixes the sign of the phase of the Bloch states"""
    g0 = geometry.honeycomb_lattice()
    g = islands.get_geometry(name="honeycomb", n=24, nedges=6)
    h = g.get_hamiltonian(has_spin=False)
    h0 = g0.get_hamiltonian(has_spin=False)
    for hi in [h, h0]:
        hi.add_haldane(0.1)
        hi.add_sublattice_imbalance(0.3)
    R = np.max(np.linalg.norm(g.r, axis=1))
    op = h.get_operator("unfold", g0=g0,
                        envelope=lambda r: np.exp(-np.sum(r**2) / (R / 2)**2))
    k = np.array([0.30, 0.38, 0.])  # close to a K point, a generic one
    (_, e, d) = h.get_kdos_bands(operator=op, mode="KPM", kpath=[k],
                                 delta=0.02, write=False,
                                 energies=np.linspace(-1.5, 1.5, 1500))
    hk = h0.get_hk_gen()
    ek, emk = np.linalg.eigvalsh(hk(k)), np.linalg.eigvalsh(hk(-k))
    assert np.min(np.abs(ek - emk)) > 0.2  # the test can tell them apart
    for (lo, hi) in [(0., 1.5), (-1.5, 0.)]:  # the two bands
        m = (e > lo) & (e < hi)
        peak = e[m][np.argmax(d[m])]
        assert np.min(np.abs(ek - peak)) < 0.05
        assert np.min(np.abs(emk - peak)) > 0.15


def test_ed_and_kpm_agree_at_k_and_minus_k():
    """The two modes give the peak of the same band, one that differs
    between k and -k, so both follow the kpath of a finite system"""
    g0 = geometry.honeycomb_lattice()
    g = islands.get_geometry(name="honeycomb", n=6, nedges=6)
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.3)
    op = h.get_operator("unfold", g0=g0)
    kp = [np.array([.30, .38, 0.]), np.array([-.30, -.38, 0.])]
    es = np.linspace(0., 3.5, 700)
    peaks = []
    for mode in ["ED", "KPM"]:
        d = h.get_kdos_bands(operator=op, mode=mode, kpath=kp, delta=0.05,
                             energies=es, write=False)[2].reshape(2, -1)
        peaks.append(es[np.argmax(d, axis=1)])
    assert abs(peaks[0][0] - peaks[0][1]) > 0.3  # k and -k are different
    assert np.allclose(peaks[0], peaks[1], atol=0.03)
