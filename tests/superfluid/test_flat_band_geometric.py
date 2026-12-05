"""Flat-band limit: a superfluid weight that is purely quantum geometric.

The sawtooth chain (base sites A, apex sites B, A-B hopping t, A-A hopping
t/sqrt(2)) has an exactly flat lower band, isolated from the dispersive one
by a gap sqrt(2) t.  Putting the chemical potential on the flat band makes
the conventional contribution vanish (a flat band has no group velocity),
so the entire superfluid weight is geometric -- the point of Peotta &
Toermae, Nat. Commun. 6, 8944 (2015).

In that isolated-flat-band limit the geometric part must reduce to the
quantum metric of the flat band, Liang et al. Eq. (23),

    D_geom = (2 |Delta|^2/(V N_k)) sum_k [tanh(beta E/2)/E] g(k) ,

with g from pyqula's own, independently implemented quantum geometric
tensor (topologytk/qgt.py).  qgt.py works in reduced coordinates, so the
metric is converted to Cartesian coordinates, and the comparison is made
with the superfluid weight and the metric both without the orbitals at
their positions (gauge="lattice", the convention of Liang et al.; the
default of both is gauge="atomic") -- a metric
and a stiffness are not the same object unless both conventions are
matched, and mismatching them is exactly the kind of silent factor this
test exists to catch.  The identity is exact
only for Delta small compared with the band gap, so the test also checks
that the ratio approaches one as Delta shrinks."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.kpointstk.kmesh import kmesh
from pyqula.multihopping import MultiHopping
from pyqula.sctk import superfluidweight as sw

FLAT = -np.sqrt(2.)   # energy of the flat band for t=1


def sawtooth_chain(t=1., mu=-FLAT):
    """Sawtooth chain with an exactly flat lower band, shifted by mu so that
    the flat band sits at the Fermi level by default."""
    t2 = t/np.sqrt(2.)
    g = geometry.chain(2)          # two sites per cell, |a1| = 2
    h = g.get_hamiltonian()
    i2 = np.identity(2)            # spin
    intra = np.array([[mu, t], [t, mu]], dtype=np.complex128)
    tp = np.array([[t2, 0.], [t, 0.]], dtype=np.complex128)
    d = {(0, 0, 0): np.kron(intra, i2), (1, 0, 0): np.kron(tp, i2),
         (-1, 0, 0): np.kron(tp, i2).conj().T}
    h.set_multihopping(MultiHopping(d))
    return h


def _metric_cartesian(h0, k, occ_idxs, gauge):
    """h0.get_quantum_metric in Cartesian coordinates.  qgt.py differentiates
    with respect to reduced k, so g^red_ij = sum_ab (G_i)_a (G_j)_b g^cart_ab
    with G_i the reciprocal lattice vectors, G_i.a_j = 2 pi delta_ij."""
    gred = np.atleast_2d(h0.get_quantum_metric(k=k, occ_idxs=occ_idxs,
                                               gauge=gauge))
    a1 = h0.geometry.a1
    gg = 2.*np.pi/np.sqrt(a1.dot(a1))       # |G_1| for a chain along a1
    return gred/gg**2


@pytest.mark.parametrize("gauge", ["lattice"])
def test_flat_band_weight_is_geometric_and_matches_the_quantum_metric(gauge):
    nk = 24
    h0 = sawtooth_chain()
    volume = 2.0                                     # |a1| of chain(2)
    ks = kmesh(1, nk=nk)
    # quantum metric of the flat band, traced over its two spin copies
    gs = np.array([_metric_cartesian(h0, k, [0, 1], gauge)
                   for k in ks]).flatten()
    ratios = []
    for delta in [0.2, 0.05, 0.01]:
        h = h0.copy()
        h.add_swave(delta)
        out = sw.superfluid_weight_decomposition(h, nk=nk, T=0.,
                                                 gauge=gauge)
        # a flat band carries no group velocity: no conventional weight
        assert abs(out["conventional"][0, 0]) < 0.03*out["total"][0, 0]
        # E = |Delta| on the flat band, tanh(beta E/2) = 1 at T=0
        pred = 2.*delta**2/(volume*nk*delta)*np.sum(gs)
        ratios.append(out["geometric"][0, 0]/pred)
    assert abs(ratios[-1]-1.) < 0.01, ratios
    # the residual is linear in Delta/gap, so it must shrink monotonically
    assert abs(ratios[0]-1.) > abs(ratios[1]-1.) > abs(ratios[2]-1.)
