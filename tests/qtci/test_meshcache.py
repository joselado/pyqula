"""The cache of k-point evaluations of the qtci fields.

_MeshCache.ensure (qtcitk/meshfields.py) looks up the requested points first
and sorts only the misses (finding 40 of future_development/bug_audit_9.md).
Every point must still be evaluated exactly once, and the cache must hold the
same values, in the same slots, as with the sort of every request it replaced.
"""
import numpy as np

from pyqula.qtcitk import meshfields


class _ReferenceCache(meshfields._MeshCache):
    """the cache before the change: np.unique of every request"""
    def ensure(self, lin):
        u = np.unique(np.asarray(lin, dtype=np.int64).ravel())
        new = u[self.slot[u] < 0]
        if len(new) == 0: return
        v = np.asarray(self.evaluate(self.layout.ks(new))).reshape(len(new), -1)
        if self.scale is not None: v = (v - self.shift)/self.scale
        if self.vals is None:
            self.vals = np.zeros((max(len(new), 1024), v.shape[1]), dtype=v.dtype)
        if self.count + len(new) > len(self.vals):
            cap = max(2*len(self.vals), self.count + len(new))
            vals = np.zeros((cap, self.vals.shape[1]), dtype=np.result_type(self.vals, v))
            vals[:self.count] = self.vals[:self.count]
            self.vals = vals
        self.vals[self.count:self.count + len(new)] = v
        self.slot[new] = np.arange(self.count, self.count + len(new))
        self.count += len(new)


def _fields(ks):
    """three fields of the k-point, one of them complex"""
    return np.stack([np.cos(2*np.pi*ks[:, 0]), np.sin(2*np.pi*ks[:, 1]),
                     np.exp(2j*np.pi*(ks[:, 0] + 2*ks[:, 1]))], axis=1)


def test_mesh_cache_evaluates_each_point_once_and_matches_the_reference():
    layout = meshfields._Layout(6, 2, None) # a 64 x 64 mesh
    npoints = layout.n**layout.dim
    counts = np.zeros(npoints, dtype=np.int64)
    def evaluate(ks):
        lin = np.ravel_multi_index(tuple(np.rint(ks[:, :2]*layout.n).astype(int).T),
                                   (layout.n, layout.n))
        np.add.at(counts, lin, 1)
        return _fields(ks)
    cache = meshfields._MeshCache(evaluate, layout)
    reference = _ReferenceCache(_fields, layout)
    rng = np.random.default_rng(0)
    for batch in range(300):
        # batches with repeated points, of a few hits and misses each, and
        # of all points already in the cache
        size = rng.integers(1, 3000)
        lin = rng.integers(0, npoints, size=size).reshape(-1, 1) if batch % 2 else \
              rng.integers(0, npoints, size=size)
        f = batch % 3
        assert np.array_equal(cache.get(lin, f), reference.get(lin, f))
        if batch == 100: # the mapped values of qtci_fields
            cache.set_map(np.array([0.5, 0., 0.]), np.array([2., 1., 1.]))
            reference.set_map(np.array([0.5, 0., 0.]), np.array([2., 1., 1.]))
    assert np.max(counts) == 1 # no point evaluated twice
    assert cache.count == reference.count == np.count_nonzero(counts)
    assert np.array_equal(cache.slot, reference.slot)
    assert np.array_equal(cache.vals[:cache.count], reference.vals[:reference.count])
