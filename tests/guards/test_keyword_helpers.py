"""The shared keyword machinery of keywords.py: the case-insensitive
spelling of a string option, and the decorator that refuses the old
names of renamed keywords."""
import pytest

from pyqula import keywords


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


@keywords.renamed_keywords(old="new",silent=keywords.silent_alias)
def _f(new=1,verbose=False,**kwargs):
    return (new,verbose,kwargs)


def test_an_old_keyword_is_refused_with_the_new_name():
    """the old names were removed on 28 November 2026; a routine with
    **kwargs would otherwise swallow them, so they raise instead"""
    assert _f(new=3)==(3,False,{})
    with pytest.raises(TypeError,match="old=, which was renamed new="):
        _f(old=3)
    with pytest.raises(TypeError,match="silent=True is verbose=False"):
        _f(silent=True)


def test_decorated_function_keeps_its_signature():
    import inspect
    assert list(inspect.signature(_f).parameters)==["new","verbose","kwargs"]
    assert _f.__name__=="_f"
