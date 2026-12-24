import numpy as np

from pyqula import phasediagram


def test_the_refined_phase_diagram_is_the_function_at_its_own_points(
        tmp_path, monkeypatch):
    """diagram2d evaluates the function on a coarse mesh and refines it where
    it changes. Every value it returns, evaluated or interpolated, must be
    the one of the function at the point (x,y) it is stored with. The
    function here is not symmetric under x <-> y and the two axes have
    different ranges and numbers of points, so that an exchange of the two
    axes shows, and it is bilinear away from its step, where the linear
    interpolation is exact."""
    monkeypatch.chdir(tmp_path)  # diagram2d writes PHASE_DIAGRAM.OUT to cwd
    def f(x, y): return float(x + 0.3*y > 0.52) + 1e-3*x*y
    mx, my, mz = phasediagram.diagram2d(f, x=np.linspace(0., 1., 7),
            y=np.linspace(-1., 2., 10), nite=3)
    assert mz.shape == (28, 40)  # two refinements, each doubles both axes
    exact = np.vectorize(f)(mx, my)
    assert np.max(np.abs(mz - exact)) < 1e-10
    (x, y, z) = np.genfromtxt("PHASE_DIAGRAM.OUT").T  # the same map
    assert np.max(np.abs(z - np.vectorize(f)(x, y))) < 1e-10
