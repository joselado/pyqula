"""The Chern numbers of the magnons of one saturated ferromagnet from the
three routes of the package, on the same mean field, the same k-mesh and
the same windows of frequency:

- route 1, bsetk/topology.py: the eigenvectors of time-dependent
  Hartree-Fock lifted to the orbital pair basis, and the plaquette product
  on a mesh of Q;
- route 2, chitk/kernelchern.py: the null vectors of the kernel
  K = chi0^-1 - V of the site-basis spin RPA in the raising channel, at its
  zeros, and the same plaquette product;
- route 3, chitk/responsewinding.py: the winding of the same kernel in the
  raising channel over a contour around a window, with no eigenvector at
  all.

The magnet has an onsite U only, so the site-basis RPA and the TDHF
describe the same modes, and a Zeeman field gaps its Goldstone mode. Its
two magnon bands are at 4.55 to 4.79 and 5.15 to 5.91 on the mesh used here
(nk=6, nq=6), and the Stoner continuum is 1.89 or more above the upper one,
so each of the windows (4.0, 4.964) and (4.964, 6.687) holds one band.

The integers alone are a weak comparison. The null vectors of routes 2
and 3 live in the two-dimensional space of S^+ on the two sites, so their
upper band has minus the Chern number of the lower one and the pair has 0
for any vectors; only the lower band and its sign under the Kane-Mele
coupling are measurements there. Route 1 lives in the pair basis, where
the upper band and the pair are measurements too. So the modules are first
linked beyond the integers: at the same Q the zeros of route 2 are the
energies of route 1 and its null vector is the site part of the state of
route 1, and at -Q the kernel of route 3 is singular at the energy of
route 1, with the complex conjugate of that site part as its null vector.
The conjugation is why route 3 returns minus the winding of its kernel.
"""
import functools

import numpy as np

from pyqula import geometry
from pyqula.bsetk import topology as bt
from pyqula.chitk import kernelchern as kc

NK = 6 # the k-mesh of the mean field and of the three routes
NQ = 6 # the mesh of Q of the plaquette product
SHIFT = (0.03, 0.07) # keeps Q=0 and the corners out of the mesh of Q
T = 1e-3 # the temperature of the occupations of the two bubbles
LOWER, UPPER, BOTH = (4.0, 4.964), (4.964, 6.687), (4.0, 6.687)


@functools.lru_cache(maxsize=None)
def _magnet(lam):
    """The honeycomb ferromagnet saturated along -z by its field"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(tij=[1.0, 0.3])
    h.add_kane_mele(lam)
    h.add_zeeman([0., 0., 3.0])
    hmf = h.get_mean_field_hamiltonian(U=8.0, filling=0.5, mf="ferro",
            nk=NK, tol=1e-10)
    assert np.allclose(np.real(hmf.get_vev("sz")), -1., atol=1e-8)
    return hmf


def test_routes_1_and_2_give_the_same_chern_numbers():
    """The lower band, the upper band and the pair, for both signs of the
    Kane-Mele coupling, whose product with t' plays the role of a
    Dzyaloshinskii-Moriya term. Each window holds its group and nothing
    else at every Q of the mesh, which is read from the record of route 1.
    Measured: +1, -1 and 0, and -1, +1 and 0 with the opposite coupling, the
    same at (nk, nq) = (8, 8) and (8, 10)"""
    out = dict()
    for lam in (0.15, -0.15):
        h = _magnet(lam)
        r = bt.magnon_chern(h, bands=[0, 1], nq=NQ, shift=SHIFT, nk=NK,
                full_output=True)
        e0, e1 = r.energies[:, :, 0], r.energies[:, :, 1]
        assert LOWER[0] < np.min(e0) and np.max(e0) < LOWER[1] < np.min(e1)
        # the continuum is at least r.bound above the upper band at every Q
        assert np.max(e1) < UPPER[1] < np.min(e1) + r.bound
        K = kc.spin_rpa_kernel(h, nk=NK, T=T)
        for bands, window in (([0], LOWER), ([1], UPPER), ([0, 1], BOTH)):
            r = bt.magnon_chern(h, bands=bands, nq=NQ, shift=SHIFT, nk=NK,
                    full_output=True)
            assert r.gap > 0.1 and r.bound > 1. # 0.36 and 1.89 measured
            c1 = r.chern
            c2 = kc.kernel_chern(K, window, nq=NQ, shift=SHIFT)
            assert abs(c1 - round(c1)) < 1e-8 and abs(c2 - c1) < 1e-8
            out[lam, len(bands), bands[0]] = round(c1)
    for lam in (0.15, -0.15):
        assert abs(out[lam, 1, 0]) == 1 # a Chern band, not 0 against 0
        assert out[lam, 1, 1] == -out[lam, 1, 0] and out[lam, 2, 0] == 0
    assert out[-0.15, 1, 0] == -out[0.15, 1, 0]
