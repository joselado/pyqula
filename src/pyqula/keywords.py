"""The shared machinery of the public keywords.

Two things live here, so that no routine grows its own version of them.

canonical(name,names) gives the spelling of a string-selected option (a
formalism given as mode=, integration=, backend=, a KPM kernel) as it is
written in the registry of accepted names, ignoring case. A routine calls it
once on its option, before its own check and its own if/elif chain, so that
"KPM", "kpm" and "Kpm" all select the same branch, while a name that is not
in the registry still reaches the routine's error, which lists the
canonical names.

deprecated_keywords(old="new",...) is the decorator that keeps an old
keyword name working after a rename: the old name is mapped to the new one,
a PyqulaDeprecationWarning names both, and passing both raises TypeError.
"""
import functools
import os
import sys
import warnings


class PyqulaDeprecationWarning(DeprecationWarning):
    """A keyword of pyqula was renamed; the old name still works for now.
    A subclass of DeprecationWarning of its own, so that a test can assert
    that no call inside the package uses an old name"""


def canonical(name,names):
    """Return the spelling that name has in names, ignoring case.

    An exact match wins, so a registry whose names differ only in case
    keeps them apart. A name that is not a string (a callable, an array, an
    Operator) is returned unchanged, and so is a string that matches no
    name, or more than one, so that the caller's own check raises its usual
    error, with the canonical names in it."""
    if not isinstance(name,str): return name
    names = [n for n in names if isinstance(n,str)]
    if name in names: return name
    folded = name.casefold()
    found = [n for n in names if n.casefold()==folded]
    if len(found)==1: return found[0]
    return name # unknown, or ambiguous: the caller raises


def case_collisions(names):
    """The groups of names that only differ in case, as a list of lists
    (empty for a registry that canonical() can fold without ambiguity)"""
    groups = dict()
    for n in names:
        if isinstance(n,str): groups.setdefault(n.casefold(),[]).append(n)
    return [g for g in groups.values() if len(g)>1]


_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))+os.sep


def _stacklevel_outside_package():
    """Stack level of the first frame outside pyqula, counted from the
    caller of this function, so that a warning raised through the
    one-line delegators of the Hamiltonian points at the user's line"""
    frame = sys._getframe(1) # the caller
    level = 1
    while frame is not None and os.path.abspath(
            frame.f_code.co_filename).startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1
    return level


class Alias:
    """How an old keyword maps to its new one. convert turns the old value
    into the new one (for an old keyword with the opposite meaning, such as
    silent= for verbose=); note is added to the warning to say so"""
    def __init__(self,new,convert=None,note=""):
        self.new = new
        self.convert = convert
        self.note = note


def rename_keyword(kwargs,old,new,where,convert=None,note=""):
    """Map the keyword old of the dict kwargs to new, in place.

    Nothing happens if old was not passed. Otherwise a
    PyqulaDeprecationWarning names both keywords, and a TypeError is raised
    if new was passed too, since then the two values could disagree. A
    convert that returns DROP means the old value sets nothing (use_kpm=False
    only asked for the default), so it is removed with the warning and
    cannot disagree with new. where is the name of the routine, for the
    messages."""
    if old not in kwargs: return kwargs
    value = kwargs.pop(old)
    if convert is not None: value = convert(value)
    if value is not DROP and new in kwargs:
        raise TypeError("%s() got both %s= and %s=; %s= is the old name of "
                "%s=, pass only %s="%(where,old,new,old,new,new))
    message = "%s(): the keyword %s= is deprecated, use %s= instead"%(
            where,old,new)
    if note: message += " ("+note+")"
    # counted from this frame, as warnings.warn counts its stacklevel
    level = _stacklevel_outside_package()
    warnings.warn(message,PyqulaDeprecationWarning,stacklevel=level)
    if value is not DROP: kwargs[new] = value
    return kwargs


def deprecated_keywords(**aliases):
    """Decorator that keeps the old names of renamed keywords working.

    Each keyword argument is old=new, with new the new keyword name, or an
    Alias when the value has to be converted. Only the keywords the caller
    actually passed are looked at, so a default value never counts as
    passing the new name. functools.wraps keeps the signature and the
    docstring of the decorated function for inspect and help()."""
    specs = {old:(a if isinstance(a,Alias) else Alias(a))
            for (old,a) in aliases.items()}
    def decorate(f):
        @functools.wraps(f)
        def wrapper(*args,**kwargs):
            for (old,a) in specs.items():
                rename_keyword(kwargs,old,a.new,f.__name__,
                        convert=a.convert,note=a.note)
            return f(*args,**kwargs)
        wrapper.__deprecated_keywords__ = dict(specs) # for the tests
        return wrapper
    return decorate


DROP = object() # returned by a convert: the old keyword sets nothing


def inverted(value):
    """Convert silent= to verbose=, which has the opposite meaning"""
    return not value


def kpm_flag(value):
    """Convert use_kpm= to mode=: True is mode="KPM", and False, which only
    meant the default formalism, sets nothing"""
    return "KPM" if value else DROP


# the two aliases that convert their value, used by several routines
silent_alias = Alias("verbose",convert=inverted,
        note="silent=True is verbose=False")
use_kpm_alias = Alias("mode",convert=kpm_flag,
        note="use_kpm=True is mode='KPM'")

