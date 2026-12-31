"""Wannier functions that obey a symmetry group exactly, and the quartic
spread. Used by ``wannierize.get_wannier_hamiltonian`` with
``symmetric_functions=True`` or ``functional="quartic"``.

The formalism is the one of arXiv:2612.38492. The way the symmetry group
acts on the Wannier functions (the target) is fixed first, a rank test tells
whether the bands allow it, and the functional is minimized with steps that
keep the symmetry exactly.

**The action on Bloch amplitudes.** An operation g that sends site i of the
home cell to site pi(i) of the cell s_i takes the amplitudes c(k) of a Bloch
state to ``P_g(k) c(k)``, or ``P_g(k) conj(c(k))`` when g contains time
reversal, at the momentum k' (``symmetrytk.pointgroup.CompiledSymmetry``).
The phase of P_g is ``exp(-i 2 pi k'.s_i)``, with the image momentum k'. The
s_i are lattice vectors, since all the operations of a group share one
center, so P_g does not change when k' is folded back to the mesh. An
operation with a fractional translation (a glide or a screw) would need a
phase of its own there, and is not covered.

**The target.** Under g the Wannier functions go into each other,
``g w_n = sum_m D_mn w_m(shifted by R_mn)``, and for the Bloch amplitudes
W(k), one column per function, this is the constraint

    P_g(k) W(k) = W(k') Dt_g(k),    Dt_mn(k) = D_mn exp(-i 2 pi k'.R_mn)

with conj(W(k)) on the left for an antiunitary g. All the matrices below are
in the basis of the selected bands, ``W(k) = C(k) U(k)``, where g is
``d_g(k) = C(k')^dagger P_g(k) C(k)`` (:class:`SymmetryAction`).

**The steps.** ``U(k) -> exp(K(k)) U(k) exp(X(k))`` with anti-Hermitian X and
K keeps the constraint when ``X(k') = Dt_g X(k) Dt_g^dagger`` and
``K(k') = d_g K(k) d_g^dagger`` (with the conjugation for an antiunitary g).
These conditions do not depend on U, and the average over the group is the
orthogonal projector on the steps that fulfil them, so the averaged gradient
is the gradient of the restricted problem. X mixes the Wannier functions.
K changes the subspace that they span, and only acts on the states inside the
outer energy window and outside the frozen one, so that the frozen states stay
in the span.

**The functionals.** With ``t_n = [U(k)^dagger M(k,b) U(k+b)]_nn``, M the
overlaps of the bands, w_b the weights of the b-vectors and N k-points,

    r_n    = -(1/N) sum_kb w_b b Im ln t_n,    q_n = Im ln t_n + b.r_n
    Omega  = (1/N) sum_kb w_b sum_n (1 - |t_n|^2 + q_n^2)
    rho(k) = 2 sum_b w_b sum_n (1 - Re[exp(i b.r_n) t_n])
    Q4     = (1/N) sum_k rho(k)^2

The logarithms are taken around the centre of the target. A symmetry that
reverses a bond makes the overlap real there, and when it is negative the phase
is pi or -pi according to the rounding. Such a phase enters Omega with its
square and does not enter r_n, the average of the two signs, so both are well
defined. An overlap that the symmetry makes zero has no phase. It does not
enter r_n either, and enters Omega with pi^2/3, the average over all phases.

Omega is the Marzari-Vanderbilt spread and Q4 the quartic one. For bands with
a topological obstruction to symmetric localized functions Omega grows only
as the logarithm of the number of k-points and Q4 as its power, so Q4 is the
quantity that shows the obstruction.
"""
import itertools
from types import SimpleNamespace

import numpy as np

from ..symmetrytk import pointgroup

# deviation from unitarity of an operation in the selected states above which
# these states are not closed under it
_CLOSED_TOL = 1e-6
# a singular value of the group-averaged random map below this is zero. It is
# about 1e-16 for a target that the bands do not allow. For an allowed one it is
# usually above 1e-2, but one random map in roughly 1e4/sqrt(num_wann) falls
# below the threshold by accident, so a target is refused only when _RANK_DRAWS
# maps do. The threshold is above _CLOSED_TOL: a Hamiltonian with a small error
# in its symmetry shows the square of this error in both
_RANK_TOL = 1e-4
_RANK_DRAWS = 8
# smallest singular value of the projections below which they do not define
# the start, and the size of the random part that then completes it
SINGULAR_START = 1e-3
_RANDOM_PART = 1e-2
# a minimum with a diagonal overlap below this is not reliable, since the
# finite differences need overlaps close to one
SMALL_OVERLAP = 0.1
# nor is one with a phase, around the centre, above this
LARGE_PHASE = 2.8
# the phase of a diagonal overlap is not defined within this distance of pi, or
# for an overlap with a modulus below this
_BRANCH_TOL = 1e-6


def _dagger(a):
    return np.swapaxes(a.conj(), -1, -2)


def _unitary_part(m):
    """Closest isometry to each matrix of ``m`` (...,rows,columns)"""
    u, _, vh = np.linalg.svd(m, full_matrices=False)
    return u @ vh


def _exponential(x):
    """Exponential of the anti-Hermitian matrices ``x`` (...,n,n)"""
    w, v = np.linalg.eigh(1j * x)
    return (v * np.exp(-1j * w)[..., None, :]) @ _dagger(v)


# ---------------------------------------------------------------- the target

class WannierTarget:
    """How a group of operations acts on the Wannier functions: operation g
    takes function n to ``sum_m matrices[g][m,n] w_m``, with w_m shifted by
    the lattice vector ``cells[g][m,n]`` (integer coordinates). ``centres``
    (num_wann,3) are the Cartesian centres on which this action is based."""

    def __init__(self, group, lattice, centres, matrices, cells):
        self.group = group
        self.matrices = np.array(matrices, dtype=complex)
        self.cells = np.array(cells, dtype=float)
        # The centres that the operations map exactly onto each other. They
        # differ from the given ones by the rounding of the input, which
        # would decide between hoppings of equal length otherwise
        self.lattice = lattice
        self.centres = self.average_centres(centres)

    def average_centres(self, centres):
        """The positions ``centres`` (num_wann,3) averaged over the group, so
        that the operations map them onto each other"""
        weights = np.abs(self.matrices) ** 2
        symmetric = np.zeros_like(centres)
        for g, compiled in enumerate(self.group):
            moved = _moved_positions(compiled, centres)
            images = moved[None, :, :] - self.cells[g] @ self.lattice # (m,n,3)
            symmetric += np.einsum("mn,mnx->mx", weights[g], images)
        return symmetric / len(self.group)

    def operators(self, g, k_images):
        """``Dt_g(k)`` for the image momenta ``k_images`` (num_k,3), an array
        (num_k,num_wann,num_wann)"""
        dim = self.cells.shape[-1]
        phase = np.einsum("kx,mnx->kmn", k_images[:, :dim], self.cells[g])
        return self.matrices[g] * np.exp(-2j * np.pi * phase)


def _moved_positions(compiled, r):
    """The Cartesian positions ``r`` (n,3) after an operation"""
    op = compiled.op
    return (r - op.center) @ op.matrix.T + op.center


def _not_closed(compiled, detail):
    return ValueError(
        "get_wannier_hamiltonian: symmetric_functions=True requires Wannier functions that go "
        f"into each other under every symmetry, and the symmetry {compiled.op.name} {detail}. Give "
        "trial_vectors= that are closed under the symmetries, each one with a centre that the "
        "symmetries respect, or the positions of s-like orbitals with target_centres=")


def target_from_vectors(group, geometry, trial_vectors, atol=1e-6, atol_position=1e-3):
    """``(target, vectors)`` for Wannier functions that transform like the
    trial vectors, the columns of ``trial_vectors`` (num_orbitals,num_wann) in
    the home cell. ``vectors`` are these columns made orthonormal.

    An operation can send the sites of one vector to several cells, and the
    image has to be a combination of the vectors translated as a whole. It is
    asked that the centre of each function goes to the centre of the ones it
    is mapped to, since the hoppings are placed according to the centres."""
    if np.linalg.matrix_rank(trial_vectors, tol=1e-6 * np.linalg.norm(trial_vectors, 2)) \
            < trial_vectors.shape[1]:
        raise ValueError("get_wannier_hamiltonian: the trial_vectors are linearly dependent")
    vectors = _unitary_part(trial_vectors)
    lattice = np.array(pointgroup._periodic_lattice_vectors(geometry))
    r = np.array(geometry.r, dtype=float)
    centres = (np.abs(vectors) ** 2).T @ np.repeat(r, len(vectors) // len(r), axis=0)
    matrices, cells = [], []
    for compiled in group:
        moved = _moved_positions(compiled, centres)
        D = np.zeros((len(centres),) * 2, dtype=complex)
        R = np.zeros(D.shape + (len(lattice),))
        for shift in np.unique(compiled.shift, axis=0): # the cells the sites go to
            there = np.repeat(np.all(compiled.shift == shift, axis=1), compiled.spin_dim)
            image = compiled.apply(np.zeros(3), vectors * there[:, None])
            part = vectors.conj().T @ image
            if not np.allclose(vectors @ part, image, atol=atol):
                raise _not_closed(compiled, "takes the trial functions out of the set")
            found = np.abs(part) > atol
            off = moved[None, :, :] - centres[:, None, :] - shift @ lattice # (m,n,3)
            if np.any(np.max(np.abs(off), axis=2)[found] > atol_position):
                raise _not_closed(compiled, "does not take the centre of each trial function "
                                  "to the centre of the ones it is mapped to")
            D[found] = part[found]
            R[found] = shift
        matrices.append(D)
        cells.append(R)
    return WannierTarget(group, lattice, centres, matrices, cells), vectors


def target_from_centres(group, geometry, centres, has_spin):
    """:class:`WannierTarget` of one s-like orbital at each of the positions
    ``centres`` (n,3), a Kramers pair (up,down) at each one with spin."""
    g = geometry.copy()
    g.r = np.array(centres, dtype=float)
    g.r2xyz()
    g.get_fractional()
    vecs = pointgroup._periodic_lattice_vectors(g)
    lattice = np.array(vecs)
    for i, j in itertools.combinations(range(len(centres)), 2):
        d = np.linalg.lstsq(lattice.T, g.r[i] - g.r[j], rcond=None)[0]
        if np.max(np.abs(g.r[i] - g.r[j] - np.round(d) @ lattice)) < 1e-3:
            raise ValueError(
                f"get_wannier_hamiltonian: target_centres {i} and {j} are the same position up "
                "to a lattice vector, and there is one s-like orbital at each position")
    spin_dim = 2 if has_spin else 1
    matrices, cells = [], []
    for compiled in group:
        perm, shift, M = pointgroup._match_geometry(g, compiled.op, vecs)
        if perm is None:
            raise _not_closed(compiled, "takes the target_centres to other positions")
        on_centres = pointgroup.CompiledSymmetry(compiled.op, perm, shift, M, has_spin)
        n = len(perm) * spin_dim
        matrices.append(on_centres.apply(np.zeros(3), np.eye(n)))
        cells.append(np.broadcast_to(np.repeat(shift, spin_dim, axis=0)[None], (n, n, len(vecs))))
    centres = np.repeat(g.r, spin_dim, axis=0)
    return WannierTarget(group, lattice, centres, matrices, cells)


def _closest_images_of_sites(r, lattice, centres):
    """``(cells, distances)``: the lattice vector, in integer coordinates, of
    the image of a site of ``r`` that is closest to each centre, and its
    distance to it. Between images at the same distance it takes the cell closest
    to the home one, so a centre close to the home sites has the cell zero"""
    dual = np.linalg.pinv(lattice)
    offsets = centres[:, None] - r[None]
    rounded = np.round(offsets @ dual)
    # the closest image is not farther than the closest of the rounded ones
    close = np.max(np.min(np.linalg.norm(offsets - rounded @ lattice, axis=2), axis=1))
    reach = np.ceil(close * np.linalg.norm(dual, axis=0) + 0.5).astype(int)
    steps = np.array(list(itertools.product(*[range(-n, n + 1) for n in reach])))
    cells = rounded[:, :, None] + steps[None, None] # (centre,site,step,dim)
    d = np.linalg.norm(offsets[:, :, None] - cells @ lattice, axis=3)
    out = np.zeros((len(centres), len(lattice)))
    for n in range(len(centres)):
        candidates = cells[n][d[n] < np.min(d[n]) + 1e-6]
        out[n] = candidates[np.argmin(np.sum(candidates ** 2, axis=1))]
    return out, np.min(d, axis=(1, 2))


def orbitals_at_centres(geometry, centres, has_spin, kpts, rng=None, width=0.7):
    """Trial functions ``T(k)`` (num_k,num_orbitals,num_wann) that are
    Gaussians on the sites around each centre, of ``width`` in units of the
    first-neighbor distance. With ``rng`` every amplitude of the Gaussian is
    multiplied by a random matrix in the spin and function indices, which gives
    a generic function that is still localized and so smooth in k.
    ``centres`` (num_wann,3) has one row per function. A centre can be in any
    cell: the function is built next to the home cell and then translated."""
    r = np.array(geometry.r, dtype=float)
    lattice = np.array(pointgroup._periodic_lattice_vectors(geometry))
    distances = geometry.neighbor_distances(n=1)
    sigma = width * (distances[0] if len(distances) else np.linalg.norm(lattice[0]))
    spin_dim = 2 if has_spin else 1
    num_wann = len(centres)
    home, nearest = _closest_images_of_sites(r, lattice, centres)
    centres = centres - home @ lattice
    reach = np.max(nearest) + 6 * sigma + np.max(np.linalg.norm(r[:, None] - r[None], axis=2))
    dual = np.linalg.pinv(lattice).T
    ranges = [range(-n, n + 1) for n in
              np.ceil(reach * np.linalg.norm(dual, axis=1)).astype(int)]
    T = np.zeros((len(kpts), len(r) * spin_dim, num_wann), dtype=complex)
    functions = np.arange(num_wann)
    for cell in itertools.product(*ranges):
        d2 = np.sum((r[:, None] + np.array(cell) @ lattice - centres[None]) ** 2, axis=2)
        # relative to the closest site, so a centre far from every site is fine
        amplitude = np.exp(-(d2 - nearest[None] ** 2) / (2 * sigma ** 2))
        if np.max(amplitude) < 1e-8: continue
        if rng is None: # the spin of function n is n % spin_dim
            t = np.zeros((len(r), spin_dim, num_wann), dtype=complex)
            t[:, functions % spin_dim, functions] = amplitude
        else:
            shape = (len(r), spin_dim, num_wann)
            t = amplitude[:, None, :] * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        phase = np.exp(-2j * np.pi * (kpts[:, :len(cell)] @ np.array(cell)))
        T += phase[:, None, None] * t.reshape(-1, num_wann)
    T = T * np.exp(-2j * np.pi * (kpts[:, :len(lattice)] @ home.T))[:, None, :]
    return T / np.sqrt(np.mean(np.sum(np.abs(T) ** 2, axis=1)))


# ------------------------------------------------- the group on the selected bands

class SymmetryAction:
    """A group acting on the selected bands and on the Wannier functions over
    the mesh. ``kpts`` (num_k,3) are the mesh points, ``images[g]`` the index of
    the image of each of them, and ``states`` (num_k,num_orbitals,num_bands)
    the amplitudes of the selected bands."""

    def __init__(self, target, kpts, images, states):
        self.group = target.group
        self.kpts = kpts
        self.images = images
        self.states = states
        self.bands, self.functions = [], []
        for g, (compiled, image) in enumerate(zip(self.group, images)):
            self.bands.append(_dagger(states[image]) @ compiled.apply(kpts, states))
            self.functions.append(target.operators(g, compiled.k_image(kpts)))

    def _average(self, x, left, right):
        total = np.zeros_like(x)
        for compiled, image, a, b in zip(self.group, self.images, left, right):
            total[image] += a @ (x.conj() if compiled.antiunitary else x) @ _dagger(b)
        return total / len(self.group)

    def average_gauge(self, U):
        """Projection of ``U`` (num_k,num_bands,num_wann) on the matrices that
        fulfil the constraint"""
        return self._average(U, self.bands, self.functions)

    def average_functions(self, X):
        """Projection of a matrix in the Wannier functions at each k, a step or
        the Hamiltonian, on the covariant ones"""
        return self._average(X, self.functions, self.functions)

    def average_bands(self, K):
        """Projection of a matrix in the bands at each k on the covariant ones"""
        return self._average(K, self.bands, self.bands)

    def error(self, U):
        """Largest element of ``P_g W(k) - W(k') Dt_g(k)`` over the group and
        the mesh, for the functions W(k) = C(k) U(k)"""
        W = self.states @ U
        return max(np.max(np.abs(compiled.apply(self.kpts, W) - W[image] @ Dt))
                   for compiled, image, Dt in zip(self.group, self.images, self.functions))

    def require_closed(self, energies, inside, frozen):
        """Raise unless the states inside the outer window and the frozen
        states, masks (num_k,num_bands), are mapped onto themselves by the group"""
        for compiled, image, d in zip(self.group, self.images, self.bands):
            for mask, name in ((inside, "selected"), (frozen, "frozen")):
                deviation = _closure_deviation(d, mask, mask[image])
                if np.max(deviation) > _CLOSED_TOL:
                    k = int(np.argmax(deviation))
                    raise _cut_group_error(name, compiled, self.kpts[k], energies[k], mask[k])


def _closure_deviation(d, mask, mask_image):
    """How far an operation in the bands, ``d`` (...,num_bands,num_bands), is
    from an isometry between the states of ``mask`` and of ``mask_image``"""
    d = mask_image[..., :, None] * d * mask[..., None, :]
    unit = np.eye(d.shape[-1]) * mask[..., None, :]
    return np.max(np.abs(_dagger(d) @ d - unit), axis=(-1, -2))


def _cut_group_error(name, compiled, k, energies, mask):
    return ValueError(
        f"get_wannier_hamiltonian: the {name} states are not closed under the symmetry "
        f"{compiled.op.name} at k={np.round(k, 6).tolist()}, where they have the energies "
        f"{np.round(energies[mask], 6).tolist()}: the bands or the energy windows cut a "
        "degenerate group of levels there. symmetric_functions=True requires bands=, and "
        "window edges, that keep such groups together")


# ----------------------------------------------------------------- feasibility

def _feasibility_points(group, kpts, dim):
    """Momenta where the bands can forbid the target: the points of the mesh
    ``kpts`` and those with coordinates in multiples of 1/12, that a unitary
    operation other than the identity leaves invariant, one of each star. The
    multiples of 1/12 hold the high-symmetry points of every lattice, so a mesh
    that misses them does not hide an obstruction. Returns a list of
    ``(k, indices of the operations of its little group)``."""
    grid = np.array(list(itertools.product(np.arange(12) / 12, repeat=dim)))
    points = np.zeros((len(grid) + len(kpts), 3))
    points[:, :dim] = np.concatenate([grid, kpts[:, :dim]])
    images = np.array([c.k_image(points) for c in group]) # (g,points,3)
    shift = images - points
    little = np.max(np.abs(shift - np.round(shift)), axis=2) < 1e-8
    unitary = np.array([not c.antiunitary for c in group])
    # the same number for a point and for its copies in other zones
    keys = np.round(np.mod(np.round(images, 8), 1.0), 6) % 1.0
    seen, out = set(), []
    for i in np.nonzero(np.sum(little[unitary], axis=0) > 1)[0]:
        star = {tuple(key) for key in keys[:, i].tolist()}
        if seen.isdisjoint(star):
            out.append((points[i], np.nonzero(little[:, i])[0]))
        seen |= star
    return out


def _irreducible_characters(matrices, rng):
    """Characters of the irreducible representations in the unitary matrices
    ``matrices`` (num_operations,n,n), one row for each copy, from the
    eigenspaces of a random Hermitian matrix averaged over the operations."""
    n = matrices.shape[1]
    if n == 0: return []
    for _ in range(20):
        H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        H = np.mean(matrices @ (H + _dagger(H)) @ _dagger(matrices), axis=0)
        w, v = np.linalg.eigh(H)
        spaces = np.split(v, np.nonzero(np.diff(w) > 1e-6)[0] + 1, axis=1)
        characters = [np.einsum("ij,gik,kj->g", q.conj(), matrices, q) for q in spaces]
        if all(abs(np.mean(np.abs(c) ** 2) - 1) < 1e-6 for c in characters):
            return characters
    return [] # two copies with close random energies in every draw


def _multiplicities(frozen, functions, bands):
    """List of ``(dimension, in the frozen states, in the functions, in the
    bands)``, one entry for each irreducible representation. The arguments are
    the matrices (num_operations,n,n) of the same unitary operations, the
    identity first."""
    rng = np.random.default_rng(0)
    different = []
    for c in _irreducible_characters(functions, rng) + _irreducible_characters(bands, rng):
        if all(abs(np.mean(c.conj() * other)) < 0.5 for other in different):
            different.append(c)
    count = lambda c, m: int(round(np.mean(c.conj() * np.einsum("gii->g", m)).real))
    return [(int(round(abs(c[0]))),) + tuple(count(c, m) for m in (frozen, functions, bands))
            for c in different]


def check_feasibility(target, kpts, dim, hamiltonian_k, band_indices, windows):
    """Raise ``ValueError`` when no set of functions with the symmetry of the
    target can be made out of the bands.

    At a momentum k with a little group, the functions carry a representation
    of it, and each irreducible representation has to be in the bands at least
    as often as in the functions, and in the functions at least as often as in
    the frozen states. Both follow from the rank of one map: a random matrix
    from the functions to the bands, averaged over the little group, is a
    generic map that commutes with the symmetry, so its rank is the largest
    possible one. The target is refused when several such maps lack the rank. The condition is necessary and not sufficient, since a
    topological obstruction does not have to show at a single momentum.

    ``windows`` gives the masks ``(inside, frozen)`` for the energies at one k."""
    group = target.group
    for k, little in _feasibility_points(group, kpts, dim):
        energies, states = np.linalg.eigh(hamiltonian_k(k))
        energies, states = energies[band_indices], states[:, band_indices]
        inside, frozen = windows(energies)
        d, Dt = [], []
        for g in little:
            image = group[g].k_image(k)
            d.append(states.conj().T @ group[g].apply(k, states))
            Dt.append(target.operators(g, image[None])[0])
            for mask, name in ((inside, "selected"), (frozen, "frozen")):
                if _closure_deviation(d[-1], mask, mask) > _CLOSED_TOL:
                    raise _cut_group_error(name, group[g], k, energies, mask)
        num_wann = Dt[0].shape[0]
        def allowed(draw):
            rng = np.random.default_rng(draw)
            Z = rng.normal(size=(len(energies), num_wann)) + 1j * rng.normal(
                size=(len(energies), num_wann))
            generic = sum(a @ (Z.conj() if group[g].antiunitary else Z) @ b.conj().T
                          for g, a, b in zip(little, d, Dt)) / len(little)
            def has_rank(m, rank):
                return min(m.shape) >= rank and (
                    rank == 0 or np.linalg.svd(m, compute_uv=False)[rank - 1] > _RANK_TOL)
            return has_rank(generic[inside], num_wann) and has_rank(
                generic[frozen], np.sum(frozen))
        if any(allowed(draw) for draw in range(_RANK_DRAWS)): continue
        unitary = [i for i, g in enumerate(little) if not group[g].antiunitary]
        blocks = [np.array([d[i][np.ix_(m, m)] for i in unitary]) for m in (frozen, inside)]
        found = [m for m in _multiplicities(blocks[0], np.array([Dt[i] for i in unitary]), blocks[1])
                 if not m[1] <= m[2] <= m[3]]
        listed = "; ".join(
            f"an irreducible representation of dimension {n} has multiplicity {mw} in the Wannier "
            f"functions and {mb} in the bands" + (f", {mf} of them frozen" if np.any(frozen) else "")
            for n, mf, mw, mb in found)
        raise ValueError(
            "get_wannier_hamiltonian: the bands do not allow Wannier functions with this "
            f"symmetry, since at k={np.round(k, 6).tolist()} {listed or 'the representations differ'}. "
            "Choose other centres or trial vectors, more bands, other energy windows, or fewer "
            "symmetries")


# ------------------------------------------------------------------- the start

def covariant_start(action, trial_projections, inside, frozen, random_projections=None):
    """``(U, smallest)``: the matrices U(k) from which the minimization starts
    and the smallest singular value of the projections that define them.

    ``trial_projections`` (num_k,num_bands,num_wann) are the overlaps of the
    bands with trial functions that transform like the target. Their unitary
    part fulfils the constraint. Where they are singular it is not unique, and
    the choice of the singular value decomposition at k and at its image are
    not related by the symmetry. ``random_projections`` completes them there: the
    group average of random functions, with a small weight. With frozen
    states, these are taken first and the rest of the functions come from the
    other states of the window."""
    A = action.average_gauge(trial_projections)
    if random_projections is not None:
        A = A + _RANDOM_PART * action.average_gauge(random_projections)
    num_wann = A.shape[2]
    if not np.any(frozen):
        u, s, vh = np.linalg.svd(inside[:, :, None] * A, full_matrices=False)
        return u @ vh, np.min(s)
    U, smallest = np.zeros_like(A), np.inf
    for k in range(len(A)):
        n = int(np.sum(frozen[k]))
        u, s, vh = np.linalg.svd(frozen[k][:, None] * A[k], full_matrices=False)
        U[k] = u[:, :n] @ vh[:n]
        smallest = min([smallest, *s[:n]])
        n = num_wann - n # the functions that the frozen states leave
        left = A[k] - A[k] @ U[k].conj().T @ U[k]
        u, s, vh = np.linalg.svd((inside[k] & ~frozen[k])[:, None] * left, full_matrices=False)
        U[k] += u[:, :n] @ vh[:n]
        smallest = min([smallest, *s[:n]])
    return U, smallest


# ------------------------------------------------------------- the functionals

def _spread(mesh, t, inverse, q, edge, sheet, x, rho):
    """The spread Omega and ``2 d Omega / d conj(t)``"""
    N = t.shape[1]
    w = mesh.weights[:, None, None]
    value = np.sum(w * (1 - np.abs(t) ** 2 + q ** 2 + edge)) / N
    return value, 2 * w / N * (-t + 1j * q * inverse)


def _quartic(mesh, t, inverse, q, edge, sheet, x, rho):
    """The quartic spread Q4 and ``2 d Q4 / d conj(t)``. rho(k) depends on t
    also through the centres r_n, which gives the second term"""
    N = t.shape[1]
    w = mesh.weights[:, None, None]
    pull = 4 / N * np.einsum("b,k,bi,bkn->ni", mesh.weights, rho, mesh.b, x.imag)
    pull = (mesh.b @ pull.T)[:, None, :]
    return np.mean(rho ** 2), 2 * w / N * (
        -2 * rho[None, :, None] * np.exp(-1j * sheet) - 1j * pull * inverse / 2)


FUNCTIONALS = {"spread": _spread, "quartic": _quartic}


def localization(mesh, U, centres, functional):
    """``(value, G, info)`` of a functional of the matrices ``U``
    (num_k,num_bands,num_wann). G(k) gives its change, ``dF = Re tr G^dagger dU``.

    ``mesh`` holds the b-vectors ``b`` (num_b,3), their ``weights``, the index
    ``neighbours`` (num_b,num_k) of k+b and the ``overlaps``
    (num_b,num_k,num_bands,num_bands). The logarithms are taken around
    ``centres`` (num_wann,3), so that their branch does not depend on the
    distance of the functions to the origin."""
    overlapped = mesh.overlaps @ U[mesh.neighbours]
    t = np.einsum("kmn,bkmn->bkn", U.conj(), overlapped)
    guide = (mesh.b @ centres.T)[:, None, :]
    phase = np.angle(t * np.exp(1j * guide))
    zero = np.abs(t) < _BRANCH_TOL
    undefined = zero | (np.abs(phase) > np.pi - _BRANCH_TOL)
    # the square of these phases: pi and -pi, or any phase when the overlap is zero
    edge = np.where(zero, np.pi ** 2 / 3, np.where(undefined, np.pi ** 2, 0.))
    log = np.where(undefined, 0., phase) - guide
    # 1/conj(t), for the change of the phase, which the symmetric steps do not
    # change where it is undefined
    inverse = np.where(undefined, 0., 1 / np.where(zero, 1., t).conj())
    r = -np.einsum("b,bi,bkn->ni", mesh.weights, mesh.b, log) / len(U)
    sheet = (mesh.b @ r.T)[:, None, :]
    q = log + sheet
    x = np.exp(1j * sheet) * t
    w = mesh.weights[:, None, None]
    rho = 2 * np.sum(w * (1 - x.real), axis=(0, 2))
    value, Z = FUNCTIONALS[functional](mesh, t, inverse, q, edge, sheet, x, rho)
    # t(k,b) changes with U(k) and with U(k+b), and rho(k) and rho(k+b) differ,
    # so both ends of each bond are needed
    G = np.sum(overlapped * Z.conj()[:, :, None, :], axis=0)
    back = _dagger(mesh.overlaps) @ (U[None] * Z[:, :, None, :])
    for neighbour, term in zip(mesh.neighbours, back):
        G[neighbour] += term
    spreads = np.sum(w * (1 - np.abs(t) ** 2 + q ** 2 + edge), axis=(0, 1)) / len(U)
    return value, G, SimpleNamespace(centres=r, spreads=spreads, quartic=np.mean(rho ** 2),
                                     smallest_overlap=np.min(np.abs(t)),
                                     largest_phase=np.max(np.where(undefined, np.pi, np.abs(q))))


# ------------------------------------------------------------- the minimization

def minimize(mesh, U, action, centres, functional, free=None, num_iter=1000,
             conv_tol=1e-10, conv_window=3, memory=12, largest_step=0.5):
    """Minimize a functional over the matrices that fulfil the constraint,
    from ``U``, with the L-BFGS method. Returns ``(U, value, info)``, with
    ``info.converged`` and ``info.iterations`` on top of :func:`localization`.

    ``free`` (num_k,num_bands) marks the states of the outer window that are
    not frozen, whose weight in the functions can change, or None for a fixed
    set of bands. The space of the steps is the same at every point, so the
    differences of steps and gradients need no transport along the path.

    It is converged when the gradient, in units of the curvature of the
    functional, is below 1e-7, or when the functional changes by less than
    ``conv_tol`` of its value over ``conv_window`` steps (5 for a value below 1). A line search that
    ends with a predicted decrease below the rounding of the functional is
    converged too."""
    if conv_window < 1: conv_window = 5 # as the Wannier90 engine
    num_k, num_bands, num_wann = U.shape
    size = num_k * num_wann ** 2

    def gradient(U):
        value, G, info = localization(mesh, U, centres, functional)
        A = _dagger(U) @ G
        g = action.average_functions((A - _dagger(A)) / 2).ravel()
        if free is not None:
            B = G @ _dagger(U)
            B = free[:, :, None] * (B - _dagger(B)) / 2 * free[:, None, :]
            g = np.concatenate([g, action.average_bands(B).ravel()])
        return value, g, info

    def move(U, step):
        out = U @ _exponential(step[:size].reshape(num_k, num_wann, num_wann))
        if free is not None:
            out = _exponential(step[size:].reshape(num_k, num_bands, num_bands)) @ out
        return out

    dot = lambda a, b: np.vdot(a, b).real
    total_weight = np.sum(mesh.weights)
    def curvature(info): # the scale of the second derivatives, times num_k
        if functional == "spread": return 8 * total_weight
        return 8 * total_weight * max(4 * np.sqrt(info.quartic), 1e-8 * total_weight)

    value, g, info = gradient(U)
    steps, changes, history = [], [], [value]
    converged = False
    iterations = 0
    while True:
        scale = curvature(info)
        if np.sqrt(num_k * dot(g, g)) < 1e-7 * scale:
            converged = True
        if len(history) > conv_window and (
                history[-1 - conv_window] - value <= conv_tol * abs(value)):
            converged = True
        if converged or iterations == num_iter: break
        d = -g # the direction of L-BFGS
        factors = []
        for s, y in zip(steps[::-1], changes[::-1]):
            factors.append(dot(s, d) / dot(s, y))
            d = d - factors[-1] * y
        d = d * (dot(steps[-1], changes[-1]) / dot(changes[-1], changes[-1]) if steps
                 else num_k / scale)
        for s, y, a in zip(steps, changes, factors[::-1]):
            d = d + (a - dot(y, d) / dot(s, y)) * s
        slope = dot(g, d)
        if slope >= 0:
            d, steps, changes = -g * num_k / scale, [], []
            slope = dot(g, d)
        length = min(1.0, largest_step / np.max(np.abs(d)))
        while True:
            new_U = move(U, length * d)
            new_value, new_g, new_info = gradient(new_U)
            if new_value <= value + 1e-4 * length * slope + 1e-14 * abs(value): break
            length /= 2
            if length < 1e-10: break
        if length < 1e-10: # no decrease along d
            if -slope < 1e-12 * abs(value): converged = True
            elif steps: # start again from the gradient
                steps, changes = [], []
                continue
            break
        s, y = length * d, new_g - g
        if dot(s, y) > 1e-14 * np.sqrt(dot(s, s) * dot(y, y)):
            steps, changes = (steps + [s])[-memory:], (changes + [y])[-memory:]
        U, value, g, info = new_U, new_value, new_g, new_info
        history.append(value)
        iterations += 1
        if iterations % 20 == 0: # remove the rounding that leaves the constraint
            U = _unitary_part(action.average_gauge(U))
    U = _unitary_part(action.average_gauge(U))
    value, _, info = localization(mesh, U, centres, functional)
    info.converged, info.iterations = converged, iterations
    return U, value, info
