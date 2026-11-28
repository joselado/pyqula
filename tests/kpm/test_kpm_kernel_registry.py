"""One registry of the damping kernels of the KPM (kpmtk/kernels.py).

The profiles, the Green's function and the density used to choose the
kernel in three places, two if/elif chains and a dict, each with its own
list of names for the error. They read the same registry now, and an
unknown name lists what the registry holds.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.kpmtk import kernels, momenttoprofile, density


def test_every_route_accepts_the_names_of_the_registry():
    mus = np.random.default_rng(0).normal(size=50) + 0j
    xs = np.linspace(-0.9, 0.9, 7)
    h = geometry.chain().get_supercell(10).get_hamiltonian(has_spin=False,
            is_sparse=True)
    assert set(kernels.get_kernel_names()) == {"jackson", "lorentz", "fejer"}
    for k in kernels.get_kernel_names():
        momenttoprofile.generate_profile(mus, xs, kernel=k)
        momenttoprofile.generate_green_profile(mus, xs, kernel=k)
        density.get_density(h.intra, kernel=k, i=0)


def test_an_unknown_kernel_names_itself_and_the_accepted_ones():
    mus = np.ones(10) + 0j
    xs = np.linspace(-0.5, 0.5, 3)
    h = geometry.chain().get_supercell(10).get_hamiltonian(has_spin=False,
            is_sparse=True)
    calls = [lambda: momenttoprofile.generate_profile(mus, xs, kernel="gauss"),
             lambda: momenttoprofile.generate_green_profile(mus, xs,
                     kernel="gauss"),
             lambda: density.get_density(h.intra, kernel="gauss", i=0)]
    for call in calls:
        with pytest.raises(ValueError) as err:
            call()
        message = str(err.value)
        assert "'gauss'" in message
        for name in kernels.get_kernel_names():
            assert name in message


def test_the_lorentz_lambda_reaches_the_kernel():
    mus = np.ones(40) + 0j
    a = kernels.damp(mus, "lorentz", lorentz_lambda=2.)
    b = kernels.damp(mus, "lorentz", lorentz_lambda=4.)
    assert np.max(np.abs(a - b)) > 1e-3
    assert np.allclose(a, kernels.lorentz_kernel(mus, 2.))
