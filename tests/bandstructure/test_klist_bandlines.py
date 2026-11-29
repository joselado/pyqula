"""klist.get_klist writes in BANDLINES.OUT the index of each vertex of the
path. It added the sum of the previous indices instead of the previous one,
so from the fourth label on the index pointed at another k-point, or past
the end of the path."""
import numpy as np

from pyqula import geometry
from pyqula import klist


def test_each_bandline_index_points_at_its_vertex():
    g = geometry.honeycomb_lattice()
    for ns in [["G","K","M","G"],["G","K","M","K'","G"]]:
        ks = klist.get_klist(g,ns,nk=50,write=True)
        lines = [l.split() for l in open("BANDLINES.OUT").read().splitlines()]
        assert [l[1] for l in lines] == ns
        inds = [int(l[0]) for l in lines]
        assert inds[0] == 0 and inds[-1] == len(ks)-1
        for i,n in zip(inds,ns):
            k = np.array(klist.get_klist(g,[n,n],nk=50,write=False)[-1])
            assert np.max(np.abs(np.array(ks[i])-k)) < 1e-12
