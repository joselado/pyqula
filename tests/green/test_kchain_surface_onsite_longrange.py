import numpy as np

from pyqula import geometry
from pyqula.greentk.kchain import green_kchain
from pyqula.htk.kchain import kchain_LR

# `hs`, the surface onsite matrix, used to be honoured only by
# green_kchain_NN. Beyond nearest neighbours green_kchain dispatches to
# green_kchain_NNN/green_kchain_LR, which forwarded it into
# dysonNNN/dysonLR and from there into green_renormalization's **kwargs,
# where it was silently dropped -- so the caller got the unmodified
# surface Green's function with no warning.

K = [0.234, 0., 0.]


def _finite_chain_surface_green(hops, hs, energy, delta, ncells):
    """Surface Green's function of a long *finite* chain of cells, by a
    plain matrix inverse -- no decimation, no supercells, no Dyson step.
    An independent reference for what the hs branch must produce."""
    n = hops[0].shape[0]
    N = ncells * n
    ham = np.zeros((N, N), dtype=np.complex128)
    for i in range(ncells):
        for j in range(ncells):
            d = j - i
            if d == 0:
                m = hops[0]
            elif 0 < d < len(hops):
                m = hops[d]
            elif -len(hops) < d < 0:
                m = np.conjugate(np.array(hops[-d]).T)
            else:
                continue
            ham[i * n:(i + 1) * n, j * n:(j + 1) * n] = np.array(m)
    if hs is not None:
        ham[0:n, 0:n] = np.array(hs)  # only the outermost cell is modified
    ez = (energy + 1j * delta) * np.identity(N)
    return np.linalg.inv(ez - ham)[0:n, 0:n]


def test_against_a_brute_force_finite_chain():
    """The strongest check: a chain of 400 cells with a non-trivial onsite
    matrix on its first cell alone, inverted directly. At delta=0.15 that
    is converged to the semi-infinite limit, so it pins the whole path --
    the supercell layout, which block hs replaces, and the Dyson step --
    against something that shares no code with it."""
    energy, delta, ncells = 0.2, 0.15, 400
    for ts in [[1.0, 0.2], [1.0, 0.2, 0.1]]:
        h = geometry.square_lattice().get_hamiltonian(tij=ts)
        hops = kchain_LR(h, k=K)
        n = hops[0].shape[0]
        rng = np.random.RandomState(3)
        a = rng.random_sample((n, n)) + 1j * rng.random_sample((n, n))
        hs = np.array(hops[0]) + (a + np.conjugate(a).T) * 0.3
        args = dict(energy=energy, delta=delta, only_bulk=False)
        (gb0, gs0) = green_kchain(h, k=K, **args)
        (gb1, gs1) = green_kchain(h, k=K, hs=hs, **args)
        ref0 = _finite_chain_surface_green(hops, None, energy, delta, ncells)
        ref1 = _finite_chain_surface_green(hops, hs, energy, delta, ncells)
        # the hs result must be as accurate as the no-hs one, which is the
        # already-trusted path -- so any excess error is the hs branch's
        assert np.max(np.abs(np.array(gs0) - ref0)) < 1e-12
        assert np.max(np.abs(np.array(gs1) - ref1)) < 1e-12
