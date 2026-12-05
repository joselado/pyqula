"""The shared keyword machinery of keywords.py: the case-insensitive
spelling of a string option, and the decorator that refuses the old
names of renamed keywords."""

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
