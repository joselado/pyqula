import random

import numpy as np
import pytest

from pyqula import geometry
from pyqula.specialhamiltonian import NbSe2


def _inversion_partner(fs, nk):
    """The same mesh read at -k. get_fermi_surface returns a symmetric
    nk x nk grid flattened row by row, so reversing both axes maps k to
    -k."""
    f = np.array(fs).reshape(nk, nk)
    return f, f[::-1, ::-1]


def test_valley_weight_on_the_fermi_surface_is_odd_in_k(tmp_path, monkeypatch):
    """The valley operator is odd under time reversal, and a doped honeycomb
    lattice is time-reversal symmetric, so the valley-resolved Fermi surface
    must be exactly antisymmetric under k -> -k: the two Fermi pockets carry
    equal and opposite valley weight.

    The old assertion was sum(fs) == 0, which is that antisymmetry summed
    over a symmetric mesh -- true for any onsite shift, any mesh and any
    Hamiltonian with time-reversal symmetry, and equally true when the shift
    is large enough that there is no Fermi surface left at all. Asserted
    pointwise here, together with the requirement that there is a Fermi
    surface: at an onsite shift of 0.6 the pockets carry a valley weight of
    order one, and a hundred times that shift moves the bands away from the
    Fermi level entirely."""
    monkeypatch.chdir(tmp_path)  # writes FERMI_MAP.OUT to cwd
    nk = 15
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.6)
    (kx, ky, fs) = h.get_fermi_surface(nk=nk, operator="valley", num_waves=10,
                                        mode="lowest")
    (f, fm) = _inversion_partner(fs, nk)
    assert np.allclose(f, -fm, atol=1e-8 * np.max(np.abs(f)))
    assert np.max(f) > 0.5 and np.min(f) < -0.5  # both valleys are occupied


def test_ising_soc_polarises_the_nbse2_fermi_surface_oppositely_at_k_and_minus_k(
        tmp_path, monkeypatch):
    """NbSe2's Ising spin-orbit coupling pins the Fermi-surface spins out of
    plane with opposite sign at k and -k, which is what makes the material
    an Ising superconductor. The sz-resolved Fermi surface must therefore be
    exactly odd in k, and its amplitude must be set by the SOC: at soc=0.9
    the pockets are polarised by more than half, ten times weaker SOC gives
    an order of magnitude less.

    The old assertion was sum(fs) == 0, which is that oddness summed over a
    symmetric mesh and is satisfied by any SOC strength, including none."""
    monkeypatch.chdir(tmp_path)
    nk = 15
    soc = 0.9
    h = NbSe2(soc=soc)
    (kx, ky, fs) = h.get_fermi_surface(e=0., nk=nk, delta=3e-1, operator="sz")
    (f, fm) = _inversion_partner(fs, nk)
    assert np.allclose(f, -fm, atol=1e-8 * np.max(np.abs(f)))
    assert np.max(np.abs(f)) > 0.5


def _count_kpoints(monkeypatch):
    """The list where the diagonalized k-points are written"""
    import pyqula.htk.eigenvectors as ev
    ks = []
    for name in ["peigh_bloch", "peigvalsh_bloch"]:
        def spy(f, k, original=getattr(ev, name), **kwargs):
            ks.extend(np.round(k, 9).tolist())
            return original(f, k, **kwargs)
        monkeypatch.setattr(ev, name, spy)
    return ks


def test_fermi_surface_qtci_finds_every_small_pocket(monkeypatch):
    """Close to the Dirac energy the Fermi surface of the honeycomb lattice
    is a set of small pockets, one at each K and K' of the map, and most of
    the mesh carries no weight. The map with a sublattice-resolved weight at
    two energies must carry them all, from a small part of the k-points,
    none of them diagonalized twice."""
    random.seed(0)  # the search for pivots is random
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.05)
    kw = dict(e=[0.1, -0.15], nk=(256, 240), operator="sublattice",
              write=False)
    (kx1, ky1, fs1) = h.get_fermi_surface(**kw)
    ks = _count_kpoints(monkeypatch)
    (kx2, ky2, fs2) = h.get_fermi_surface(backend="qtci", **kw)
    assert np.allclose(kx1, kx2) and np.allclose(ky1, ky2)
    assert np.all(np.max(np.abs(fs1 - fs2), axis=0)
                  < 1e-2 * np.max(np.abs(fs1), axis=0))
    assert len(ks) == len(np.unique(ks, axis=0)) < len(fs1)//3


@pytest.mark.parametrize("e,nk,delta,seed", [(0.267, 512, 6./512, 0),
                                             (-3.8, 256, 1e-3, 3)])
def test_fermi_surface_qtci_has_no_holes_in_a_sharp_contour(e, nk, delta,
                                                            seed, monkeypatch):
    """The square lattice against the Lorentzian of its dispersion. Close to
    half filling the contour is long and as sharp as the mesh, and the
    interpolation alone left ten points of it at zero with no sign of it.
    With a delta far below the level spacing of the mesh the contour is a
    set of isolated points, which only the whole mesh finds."""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    ks = _count_kpoints(monkeypatch)
    random.seed(seed)  # the search for pivots is random
    (kx, ky, fs) = h.get_fermi_surface(e=e, nk=nk, delta=delta,
                                       reciprocal=False, backend="qtci",
                                       write=False)
    ek = 2.*np.cos(2.*np.pi*kx) + 2.*np.cos(2.*np.pi*ky)
    exact = delta/((e - ek)**2 + delta**2)
    assert np.max(np.abs(fs - exact)) < 1e-2 * np.max(exact)
    if delta > 0.01: assert len(ks) < 0.7*nk**2  # not the whole mesh
