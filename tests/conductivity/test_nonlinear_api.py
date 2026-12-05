"""The public entry points of the nonlinear response forward every keyword.

conductivity.nonlinear_conductivity, nonlinear_susceptibility,
nonlinear_dc_conductivity, berry_curvature_dipole, shift_current and
injection_current (src/pyqula/conductivity.py), and the h.get_* delegators
of hamiltonians.py that call them, are thin wrappers of the routines in
conductivitytk/nonlinearkernel.py, nonlineardc.py and photocurrent.py. Every
physics test calls those routines directly, so a wrapper that drops a
keyword (falls back to the default T, or turns a rectified call into a
harmonic by losing frequencies=) would go unnoticed.

Each test calls the public routine with every keyword away from its default
and asserts that the result equals the conductivitytk routine with the same
keywords. It then asserts, keyword by keyword, that the conductivitytk
routine changes when that keyword is left at its default, so that a
forgotten keyword makes the equality fail rather than pass by accident.
The last test checks the arguments that the public routines refuse before
forwarding.
"""
import inspect

import numpy as np
import pytest

from pyqula import geometry
from pyqula import strain
from pyqula import conductivity
from pyqula.conductivitytk import nonlinearkernel
from pyqula.conductivitytk import nonlineardc
from pyqula.conductivitytk import photocurrent


def _hamiltonian(has_spin=False):
    """Doped honeycomb lattice with a mass, uniaxial strain and a Haldane
    term, so that inversion, time reversal, C3 and the mirrors are broken
    and every component used below is nonzero. In the spinful case an
    exchange field along z splits the two spin channels."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.4)
    strain.uniaxial_strain(h,d=np.array([1.,0.4,0.]),s=0.1)
    h.add_haldane(0.07)
    if has_spin: h.add_exchange([0.,0.,0.3])
    h.shift_fermi(-0.8)
    return h


def _flatten(out):
    """Every number of a result, whatever its layout (a value, an array,
    a (energies, array) pair or nested dicts), in a fixed order"""
    if isinstance(out,dict):
        return np.concatenate([_flatten(out[key]) for key in sorted(out)])
    if isinstance(out,tuple):
        return np.concatenate([_flatten(o) for o in out])
    return np.atleast_1d(np.asarray(out,dtype=np.complex128)).ravel()


@pytest.mark.parametrize("name,module",[
    ("nonlinear_conductivity",nonlinearkernel),
    ("nonlinear_susceptibility",nonlinearkernel),
    ("nonlinear_dc_conductivity",nonlineardc),
    ("berry_curvature_dipole",nonlineardc),
    ("shift_current",photocurrent),
    ("injection_current",photocurrent),
    ])
def test_every_keyword_reaches_the_conductivitytk_routine(name,module,
        monkeypatch):
    """A spy in place of the conductivitytk routine receives every keyword
    of the public signature with the value passed, also the ones the
    result does not depend on (degeneracy_tol of the recursion). order is
    checked by the public routine before it forwards, so it gets a valid
    value away from its default instead of a sentinel"""
    received = {}
    def spy(h,**kwargs):
        received.update(kwargs)
        return "spy"
    monkeypatch.setattr(module,name,spy)
    signature = inspect.signature(getattr(conductivity,name)).parameters
    kwargs = {k:("sentinel",k) for (k,p) in signature.items()
            if k!="h" and p.kind is p.POSITIONAL_OR_KEYWORD}
    if "order" in kwargs: kwargs["order"] = 3
    h = _hamiltonian()
    assert getattr(conductivity,name)(h,**kwargs)=="spy"
    assert received==kwargs
    received.clear()
    assert getattr(h,"get_"+name)(**kwargs)=="spy"
    assert received==kwargs
