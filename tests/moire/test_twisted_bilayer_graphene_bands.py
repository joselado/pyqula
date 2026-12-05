"""specialhamiltonian.twisted_bilayer_graphene at the smallest commensurate
moire index (n=1).

On the constant this file used to pin, and why there is no longer one.
Two values have been committed here in turn -- -13.738703648103538
(`6c8cfbc`) and -13.735331753001446 (`efd3cf3`) -- each as "the"
reproducible band sum, each time with the other declared unreproducible.
Both are right, and the quantity is the problem.

`np.sum(e)` there was the sum of the eight eigenvalues nearest zero at each
of 13 k-points, taken after `h.set_filling(0.5, nk=1)`. Three things make
that a measurement of the Fermi offset rather than of the Hamiltonian:

  - `set_filling(0.5, nk=1)` estimates the Fermi energy from a single
    Gamma point, `(E[13]+E[14])/2` of 28 levels. It is nowhere near
    converged -- over nk = 1,2,3,4,6,8,12 it returns 0.1439, 0.0985,
    0.0035, 0.0489, 0.0035, 0.0175, 0.0035. Whatever any part of that
    estimate depends on, the offset follows.
  - all 104 eigenvalues carry that offset, so the sum amplifies it 104x.
    The two committed values differ by 0.0033719, which is exactly a
    3.24e-5 change in the offset; `atol=1e-6` on the sum was pinning the
    Fermi energy to 1e-8.
  - "the eight nearest zero" is a discontinuous selection on top. Move the
    offset by 1e-3 and the sum jumps from -13.74 to -10.17.

So the pin was never discriminating the Hamiltonian; it was asserting that
`set_filling`'s single-k-point estimate had not moved in its eighth
decimal. What this file pins instead is shift-invariant by construction --
quantities that cannot move when an onsite term does, asserted to be
invariant rather than assumed to be -- plus the exact structure of the
moire cell. The bilayer character is checked separately at the end, by the
degeneracy the interlayer hopping lifts.
"""
import numpy as np
import scipy.linalg as lg

from pyqula import algebra, klist, specialhamiltonian


KPATH = ["G", "K", "M", "K'", "G"]


def _tbg(ti=0.4):
    return specialhamiltonian.twisted_bilayer_graphene(n=1, ti=ti,
                                                        has_spin=False)


def _bloch(h, k):
    return np.array(algebra.todense(h.get_hk_gen()(k)), dtype=np.complex128)


def test_twisted_bilayer_graphene_bands_match_dense_diagonalization(tmp_path,
                                                                    monkeypatch):
    """The sparse (ARPACK) band energies along G-K-M-K'-G must be the eight
    eigenvalues closest to zero of the dense Bloch matrix at the same
    k-points.

    `set_filling` is kept here because it is what puts the eight bands of
    interest around zero for ARPACK to find, but it cancels between the two
    sides -- both are computed from the same shifted `h` -- so nothing
    asserted below depends on the value it picks.
    """
    monkeypatch.chdir(tmp_path)  # get_bands writes BANDS.OUT to cwd
    h = _tbg()
    h.set_filling(0.5, nk=1)
    (k, e) = h.get_bands(num_bands=8, kpath=KPATH, nk=8)
    assert e.shape == (104,)
    ks = klist.get_kpath(h.geometry, kpath=KPATH, nk=8)
    assert len(ks)*8 == len(e)
    ref = []
    margin = np.inf
    for ki in ks:
        ev = lg.eigvalsh(_bloch(h, ki))
        order = np.argsort(np.abs(ev))
        ref += sorted(ev[order[:8]])  # the eight nearest zero
        # "nearest zero" is a discontinuous choice, so record how far the
        # two solvers are from disagreeing about it rather than finding
        # out by flapping
        a = np.sort(np.abs(ev))
        margin = min(margin, a[8]-a[7])
    assert np.allclose(e, ref, atol=1e-10), np.max(np.abs(e-np.array(ref)))
    assert margin > 1e-5, ("the 8th and 9th levels are nearly equidistant "
                           "from zero (margin %g): which eight bands this "
                           "test compares is no longer well defined" % margin)


def test_twisted_bilayer_graphene_cell_is_the_n1_commensurate_one(tmp_path,
                                                                  monkeypatch):
    """The n=1 commensurate cell is the sqrt(7)xsqrt(7) supercell of
    graphene at 21.787 degrees: 28 sites, and lattice vectors of length
    sqrt(7)*sqrt(3) = sqrt(21) at 60 degrees. These are exact algebraic
    values, not recorded measurements."""
    monkeypatch.chdir(tmp_path)
    h = _tbg()
    assert len(h.geometry.r) == 28
    assert h.intra.shape[0] == 28
    assert h.dimensionality == 2
    a1, a2 = np.array(h.geometry.a1), np.array(h.geometry.a2)
    assert np.isclose(np.linalg.norm(a1), np.sqrt(21), rtol=0, atol=1e-12)
    assert np.isclose(np.linalg.norm(a2), np.sqrt(21), rtol=0, atol=1e-12)
    cos = np.dot(a1, a2)/(np.linalg.norm(a1)*np.linalg.norm(a2))
    assert np.isclose(cos, 0.5, rtol=0, atol=1e-12)  # 60 degrees


def _max_layer_pair_splitting(ti, kpath, nk=8):
    """Largest splitting of consecutive level pairs along the k-path.

    With the two layers decoupled every eigenvalue of the bilayer is a
    doubled monolayer eigenvalue, so sorting the spectrum and differencing
    it in pairs gives zero; the interlayer hopping is what lifts it."""
    h = _tbg(ti=ti)
    h.set_filling(0.5, nk=1)
    hk = h.get_hk_gen()
    out = 0.
    for ki in klist.get_kpath(h.geometry, kpath=kpath, nk=nk):
        ev = np.sort(lg.eigvalsh(np.array(algebra.todense(hk(ki)),
                                          dtype=np.complex128)))
        out = max(out, np.max(np.abs(ev[1::2]-ev[0::2])))
    return out


def test_twisted_bilayer_interlayer_hopping_splits_the_layer_degeneracy(
        tmp_path, monkeypatch):
    """The fingerprints above cannot tell a bilayer from two decoupled
    monolayers stacked without coupling, which is the one thing
    `twisted_bilayer_graphene` exists to build. At ti=0 the layers decouple
    and the spectrum is exactly the monolayer one doubled, so consecutive
    levels are degenerate; ti=0.4 splits them by an amount of order the
    hopping itself."""
    monkeypatch.chdir(tmp_path)
    assert _max_layer_pair_splitting(0.0, KPATH) < 1e-10
    assert _max_layer_pair_splitting(0.4, KPATH) > 0.5
