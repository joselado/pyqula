"""Embedding.get_didv puts a LocalProbe on the embedded system and lets it
reuse the Green's function of the embedded system. The reuse must not mix
energies: a sweep over energies answers what the single-energy calls
answer, and a finite temperature, which averages over a Fermi window of
energies, answers what a LocalProbe on the same pristine system answers."""
import numpy as np

from pyqula import geometry
from pyqula import embedding
from pyqula.transporttk.localprobe import LocalProbe


T, DELTA = 0.3, 1e-2 # probe transparency and broadening


def _chain():
    return geometry.chain().get_hamiltonian(has_spin=False)


def test_finite_temperature_matches_localprobe():
    """A pristine embedding is the pristine crystal, so the probe on it
    and a LocalProbe on the crystal give the same thermal dI/dV"""
    h = _chain()
    eb = embedding.Embedding(h)
    lp = LocalProbe(h, T=T, delta=DELTA)
    e, temp = 1.8, 0.1
    a = eb.get_didv(energy=e, T=T, delta=DELTA, temp=temp, write=False)
    b = lp.didv(energy=e, temp=temp, delta=DELTA)
    assert np.isclose(a, b, rtol=1e-6)
    # and the temperature does change the result
    c = lp.didv(energy=e, delta=DELTA)
    assert abs(b - c) > 1e-3


def test_defect_given_in_a_supercell():
    """A defect given as the onsite matrix of a supercell of three cells,
    Embedding(h,m=ms,nsuper=3), is the same physical system as the
    primitive-cell defect seen in an outer supercell of three cells. The
    dI/dV map runs over the sites of that supercell and is the same in
    both, so the defect site shows the defect, not a pristine neighbour"""
    h = _chain()
    ms = h.get_supercell(3).get_dense().intra.copy()
    ms[1, 1] += 2.0 # defect on the middle site of the supercell
    eb = embedding.Embedding(h, m=ms, nsuper=3)
    hm = h.copy()
    hm.add_onsite(2.0)
    ref = embedding.Embedding(h, m=hm) # the defect in the primitive cell
    kw = dict(T=T, energy=0.3, delta=DELTA, write=False)
    (x, y, d) = eb.get_didv_all(**kw)
    (xr, yr, dr) = ref.get_didv_all(nsuper=3, **kw)
    assert np.allclose(x, xr) and np.allclose(d, dr, rtol=1e-6)
    for i in range(3): # each site on its own
        assert np.isclose(eb.get_didv(i=i, **kw), dr[i], rtol=1e-6)
    assert dr[0] - dr[1] > 0.1 # the defect site differs from its neighbours
