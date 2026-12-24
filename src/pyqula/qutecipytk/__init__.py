"""qutecipytk: vendored copy of qutecipy, quantics tensor cross interpolation in Python.

A port of TensorCrossInterpolation.jl (the TCI algorithm and its tensor trains)
and QuanticsGrids.jl (the map between a coordinate and its bits), with two
extensions of its own: array-valued TCI (``crossinterpolate2_array``) and the
layer that joins the two ports (``quantics_crossinterpolate``). The API mirrors
the exports of the Julia packages, with 0-based indexing. It is vendored so that
pyqula can use it (e.g. `topology.chern` with `integration="qtci"`) without an
extra install step.

Provenance
----------
Upstream:  https://github.com/joselado/qutecipy
Commit:    eb91c58 ("Fix zip-up gauge and other silent errors, speed up hot
           paths"), vendored on 24 December 2026
License:   MIT (declared in upstream's pyproject.toml; upstream ships no
           LICENSE file of its own). MIT is GPL-compatible, so redistributing
           it inside pyqula (GPLv3) is fine as long as this notice is kept.

This is a VERBATIM vendor: the only edits are import-path rewrites
(`qutecipy.` -> `pyqula.qutecipytk.`) and this docstring, apart from the local
changes listed below. Do not fix bugs here; fix them upstream and re-vendor, or
the next re-vendor silently reverts the fix.

Local changes, to be ported upstream (findings of
future_development/bug_audit_9.md, same results, faster). A re-vendor has to
merge these two files by hand until then:
- matrix/_numba_kernels.py: the rrLU pivot scan fused into the rank-1 update,
  with a gate on |a|^2 (finding 12); tested in tests/qtci/test_rrlu_kernel.py.
- globalpivot.py: one batch call of f per site in the scan of the global pivot
  search, when f evaluates batches (finding 39); tested in
  tests/qtci/test_globalpivot_batched.py.

Upstream's own 21 test files are vendored at tests/qutecipy/ (marked `slow`)
and pass against this copy, so a re-vendor can be validated in one command.
"""
from pyqula.qutecipytk.arrayvalued import (ArrayTensorTrain, ArrayValuedFunction,
                                  crossinterpolate2_array,
                                  estimate_componentweights)
from pyqula.qutecipytk.contraction import Contraction, contract
from pyqula.qutecipytk.conversion import tci1_from_tci2, tci2_from_tci1
from pyqula.qutecipytk.gausskronrod import kronrod
from pyqula.qutecipytk.integration import integrate
from pyqula.qutecipytk.quantics import (DiscretizedGrid, InherentDiscreteGrid,
                               quantics_function)
from pyqula.qutecipytk.quanticstci import QuanticsTensorCI, quantics_crossinterpolate
from pyqula.qutecipytk.tci1 import TensorCI1, crossinterpolate1
from pyqula.qutecipytk.tci2 import TensorCI2, crossinterpolate2, optimize
from pyqula.qutecipytk.tensortrain.base import AbstractTensorTrain
from pyqula.qutecipytk.tensortrain.cache import TTCache
from pyqula.qutecipytk.tensortrain.cachedfunction import CachedFunction
from pyqula.qutecipytk.tensortrain.core import TensorTrain, add, subtract, tensortrain
from pyqula.qutecipytk.util import optfirstpivot

__all__ = [
    "AbstractTensorTrain",
    "TensorTrain",
    "tensortrain",
    "add",
    "subtract",
    "TTCache",
    "CachedFunction",
    "TensorCI1",
    "crossinterpolate1",
    "TensorCI2",
    "crossinterpolate2",
    "optimize",
    "optfirstpivot",
    "tci1_from_tci2",
    "tci2_from_tci1",
    "kronrod",
    "integrate",
    "Contraction",
    "contract",
    "ArrayValuedFunction",
    "ArrayTensorTrain",
    "crossinterpolate2_array",
    "estimate_componentweights",
    "InherentDiscreteGrid",
    "DiscretizedGrid",
    "quantics_function",
    "QuanticsTensorCI",
    "quantics_crossinterpolate",
]
