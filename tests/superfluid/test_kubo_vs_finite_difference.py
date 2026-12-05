"""The central correctness check: the analytic Kubo superfluid weight must
reproduce a brute-force central finite difference of the grand potential
with respect to the twist.

The analytic formula is the *exact* q-derivative of the very sum the finite
difference evaluates, k-point by k-point, so the agreement does not involve
any BZ convergence: it is just as sharp at nk=6 as at nk=100.  That keeps
these tests fast while still being a stringent test of the whole chain
(mask, current.hk_derivative normalisation, divided differences, the
factor 1/2 of the doubled Nambu basis, the reduced->Cartesian conversion).
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import superfluidweight as sw


def _honeycomb_rashba():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_onsite(0.4)
    h.add_rashba(0.3)
    h.add_swave(0.35)
    return h


def _triangular_zeeman():
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_onsite(-1.0)
    h.add_zeeman([0., 0., 0.2])
    h.add_swave(0.6)
    return h


@pytest.mark.parametrize("build,T", [
    (_honeycomb_rashba, 0.05),   # spin-orbit coupled, spin-split bands
    (_triangular_zeeman, 0.05),  # non-orthogonal lattice vectors, broken TRS
    ])
def test_analytic_superfluid_weight_matches_the_twist_finite_difference(
        build, T):
    h = build()
    nk = 6
    da = sw.superfluid_weight(h, nk=nk, T=T)
    # dq small enough that the O(dq^2) truncation of the stencil, not the
    # formula, sets the residual
    df = sw.superfluid_weight_finite_difference(h, nk=nk, T=T, dQ=3e-4)
    scale = max(np.max(np.abs(da)), 1e-10)
    assert np.max(np.abs(da-df))/scale < 1e-3, (da, df)
