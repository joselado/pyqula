"""Acceleration of the fixed point of the fields of a mean-field loop,
shared by the slave-rotor loop of the Anderson lattice
(scftk/andersonlattice.py) and the loop of the Kondo lattice
(scftk/kondolattice.py)."""
import numpy as np


class FieldAcceleration():
    """Anderson acceleration (Walker and Ni, SIAM J. Numer. Anal. 49, 1715)
    of the fixed point x = F(x) of the fields, with depth past iterates and
    the linear mixing mix as its damping:

        x' = x + mix g - (dX + mix dG) gamma ,  g = F(x) - x ,

    with dX and dG the differences of the last iterates and residuals, and
    gamma the least squares solution of dG gamma = g. With no past iterates
    it is linear mixing. The past is dropped when the residual grows by more
    than RESTART, since the secants taken across a jump fit neither side.
    scale divides every component, so that the fields count the same in
    the least squares.

    A field X (the rotor of the slave-rotor loop, the hybridization V of
    the Kondo loop) has the fixed point X = 0, also where it is unstable,
    and a secant step can land on it: from a large seed the first iterates
    fall fast towards a small field, and their line crosses zero. A step
    can also turn the phase of X, a gauge, so that a seed would not keep
    its phase. So for a field whose X moves away from the linear mixing
    x + mix g by more than half of the size of the latter, the components
    of that field take the linear mixing, and the other fields keep the
    accelerated step: every X keeps at least half of the size of its
    linear step and turns its phase by less than 30 degrees. A field that
    decays towards X = 0 then decays as with linear mixing, and the loop
    reports it, while the fields that do not decay are still accelerated
    (an open chain where some orbitals decouple).

    parts: for every field, the indices of its components in the vector,
    the real and the imaginary part of X first, then any other component
    that moves with it (A of the same moment in the slave-rotor loop).

    bounds: the largest distance of every component from its linear step,
    a trust region, or None. A multiplier lam of the Kondo loop at a fixed
    chemical potential moves an occupation that is a Fermi function of
    lam, which saturates a few T away, and a secant step that leaves that
    window sees no slope and stops at n_f = 0 or 2: its bound is T. A
    component beyond its bound takes the linear step."""
    RESTART = 4.0

    def __init__(self, mix, scale, depth, parts=None, bounds=None):
        self.mix, self.scale, self.depth = mix, scale, depth
        self.parts, self.bounds = parts, bounds
        self.xs, self.gs = [], []

    def __call__(self, x, fx):
        new = self.step(x, fx)
        linear = x + self.mix*(fx - x)
        if self.bounds is not None:
            out = np.abs(new - linear) > self.bounds
            new[out] = linear[out]
        if self.parts is not None and len(self.parts):
            re = np.array([q[0] for q in self.parts], dtype=int)
            im = np.array([q[1] for q in self.parts], dtype=int)
            X = lambda v: v[re] + 1j*v[im]
            far = np.abs(X(new) - X(linear)) > 0.5*np.abs(X(linear))
            out = np.concatenate([np.ravel(self.parts[i]) for i in
                np.nonzero(far)[0]] + [np.zeros(0, dtype=int)])
            new[out] = linear[out]
        return new

    def step(self, x, fx):
        x, g = x/self.scale, (fx - x)/self.scale
        if len(self.gs) and np.linalg.norm(g) > \
                self.RESTART*np.linalg.norm(self.gs[-1]):
            self.xs, self.gs = [], []
        self.xs.append(x)
        self.gs.append(g)
        self.xs = self.xs[-(self.depth + 1):]
        self.gs = self.gs[-(self.depth + 1):]
        new = x + self.mix*g
        if len(self.gs) > 1 and self.depth > 0:
            dX = np.diff(np.array(self.xs), axis=0).T
            dG = np.diff(np.array(self.gs), axis=0).T
            gamma = np.linalg.lstsq(dG, g, rcond=1e-10)[0]
            new = new - (dX + self.mix*dG)@gamma
        return new*self.scale
