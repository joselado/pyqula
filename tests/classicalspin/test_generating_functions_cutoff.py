"""The function of the distance fc multiplies every coupling of
classicalspin.generating_functions."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import classicalspin


@pytest.mark.parametrize("name", ["DM", "Linear", "RKKYTI"])
def test_fc_multiplies_the_coupling(name):
    """On a 2x2 square plaquette with a coupling only to second neighbors,
    the energy of a generic texture is the sum over the two diagonals,
    each counted twice, of the formula of the coupling"""
    g = geometry.square_lattice().get_supercell(2)
    g.dimensionality = 0
    def fc(d): return 0.7 if 1.3 < d < 1.5 else 0. # second neighbors
    v = np.array([0.3, 0.2, 1.]) # intermediate ion of the DM coupling
    sm = classicalspin.SpinModel(g)
    sm.add_tensor(classicalspin.generating_functions(name=name, J=0.9,
            v=v, fc=fc))
    rng = np.random.default_rng(1)
    sm.theta = np.pi*rng.random(4)
    sm.phi = 2*np.pi*rng.random(4)
    S = np.array(sm.get_magnetization()).T
    ref, nbonds = 0., 0
    for i in range(4):
        for j in range(4):
            r = g.r[j]-g.r[i]
            d = np.linalg.norm(r)
            if abs(d-np.sqrt(2.)) > 1e-6: continue
            nbonds += 1
            (Si, Sj, u) = (S[i], S[j], r/d)
            if name == "DM":
                D = np.cross(r, v)
                e = np.dot(D/np.linalg.norm(D), np.cross(Si, Sj))
            elif name == "Linear": e = (Si@u)*(Sj@u)/d**3
            else: e = (1.5*(Si@u)*(Sj@u)-Si@Sj)/d**3
            ref += 0.9*0.7*e
    assert nbonds == 4
    # no pair of first neighbors (the model starts with a zero on (0,0))
    assert {(i, j) for (i, j) in sm.pairs if i != j} == {
            (0, 3), (3, 0), (1, 2), (2, 1)}
    # the same sum over the pairs that the model holds
    e = sum(S[i]@m@S[j] for ((i, j), m) in zip(sm.pairs, sm.j))
    assert abs(e-ref) < 1e-12
    assert abs(ref) > 1e-2
