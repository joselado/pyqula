"""The package-wide CPU/GPU switch, pyqula.gpu.

It replaced the per-call kpm_cpugpu/chi_cpugpu arguments: one setting now
decides where every GPU-capable routine runs, and the jax modules with no
backend branch of their own follow it through jax's default device.
"""

import pytest

from pyqula import gpu


def test_setting_the_switch_moves_jax_and_comes_back():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    was = gpu.get_gpu()
    try:
        assert gpu.set_gpu(False) is False
        assert "Cpu" in str(jnp.ones(2).devices())
        gpu.set_gpu(True)
        assert gpu.get_gpu() is True
        expected = "Cuda" if gpu.is_gpu_available() else "Cpu"
        assert expected in str(jnp.ones(2).devices())
    finally:
        gpu.set_gpu(was)
