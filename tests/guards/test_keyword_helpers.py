"""The shared keyword machinery of keywords.py: the case-insensitive
spelling of a string option, and the decorator of the deprecated keyword
names."""
import warnings

import pytest

from pyqula import keywords
from pyqula.keywords import PyqulaDeprecationWarning


def test_canonical_folds_case_and_keeps_unknown_names():
    names = ["ED","KPM","Green","adaptive"]
    for (given,expected) in [("kpm","KPM"),("Kpm","KPM"),("KPM","KPM"),
            ("green","Green"),("ed","ED"),("ADAPTIVE","adaptive")]:
        assert keywords.canonical(given,names)==expected
    # an unknown name comes back unchanged, for the routine's own error
    assert keywords.canonical("kmp",names)=="kmp"
    # and so does a value that is not a string
    f = lambda r1,r2: 0.
    assert keywords.canonical(f,names) is f


def test_canonical_prefers_an_exact_match_and_refuses_to_guess():
    assert keywords.canonical("sx",["Sx","sx"])=="sx"
    assert keywords.canonical("Sx",["Sx","sx"])=="Sx"
    assert keywords.canonical("SX",["Sx","sx"])=="SX" # ambiguous
    assert keywords.case_collisions(["Sx","sx","sz"])==[["Sx","sx"]]


@keywords.deprecated_keywords(old="new",
        silent=keywords.Alias("verbose",convert=keywords.inverted))
def _f(new=1,verbose=False):
    return (new,verbose)


def test_deprecated_keyword_maps_warns_and_refuses_both():
    assert _f(new=3)==(3,False)
    with pytest.warns(PyqulaDeprecationWarning,match="old= is deprecated, "
            "use new="):
        assert _f(old=3)==(3,False)
    with pytest.warns(PyqulaDeprecationWarning,match="silent="):
        assert _f(silent=False)==(1,True)
    with pytest.raises(TypeError,match="both old= and new="):
        _f(old=3,new=3)


def test_deprecation_warning_points_at_the_caller():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _f(old=2)
    assert len(w)==1 and w[0].filename==__file__
    assert issubclass(w[0].category,DeprecationWarning)


def test_decorated_function_keeps_its_signature():
    import inspect
    assert list(inspect.signature(_f).parameters)==["new","verbose"]
    assert _f.__name__=="_f"
