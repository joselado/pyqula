"""The shared machinery of the public keywords.

Three things live here, so that no routine grows its own version of them.

canonical(name,names) gives the spelling of a string-selected option (a
formalism given as mode=, integration=, backend=, a KPM kernel) as it is
written in the registry of accepted names, ignoring case. A routine calls it
once on its option, before its own check and its own if/elif chain, so that
"KPM", "kpm" and "Kpm" all select the same branch, while a name that is not
in the registry still reaches the routine's error, which lists the
canonical names.

renamed_keywords(old="new",...) is the decorator that refuses the old name
of a renamed keyword with a TypeError naming the new one. The old names were
deprecated aliases for a while and were removed on 28 November 2026. Many
routines take **kwargs, so without the refusal an old name such as
maxerror= would be swallowed and ignored, and the calculation would run with
the default instead.

refuse_unknown(kwargs,accepted,what) does the same for a keyword that nobody
reads, such as a misspelled one, and lists the ones that are accepted.
"""
import functools
import inspect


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


class Renamed:
    """How an old keyword maps to its new one. note says how the value
    changes when it does (silent=True is verbose=False)"""
    def __init__(self,new,note=""):
        self.new = new
        self.note = note


def refuse_old_keyword(kwargs,old,new,where,note=""):
    """Raise TypeError if the old name of the keyword new was passed.
    where is the name of the routine, for the message"""
    if old not in kwargs: return
    message = "%s() got the keyword %s=, which was renamed %s=; pass %s= "\
            "instead"%(where,old,new,new)
    if note: message += " ("+note+")"
    raise TypeError(message)


def refuse_unknown(kwargs,accepted,what):
    """Raise TypeError for the keywords of kwargs that are not in accepted,
    the names that the routine what takes"""
    unknown = sorted(set(kwargs)-set(accepted))
    if unknown: raise TypeError("%s got the unexpected keyword argument(s) "
            "%s; it accepts %s"%(what,", ".join(unknown),
            ", ".join(accepted)))


def named_keywords(f):
    """The keyword arguments with a default in the signature of f"""
    ps = inspect.signature(f).parameters.values()
    return [p.name for p in ps if p.default is not p.empty
            and p.kind==p.POSITIONAL_OR_KEYWORD]


def renamed_keywords(**renames):
    """Decorator that refuses the old names of renamed keywords.

    Each keyword argument is old=new, with new the new keyword name, or a
    Renamed when the value changes too. functools.wraps keeps the signature
    and the docstring of the decorated function for inspect and help()."""
    specs = {old:(a if isinstance(a,Renamed) else Renamed(a))
            for (old,a) in renames.items()}
    def decorate(f):
        @functools.wraps(f)
        def wrapper(*args,**kwargs):
            for (old,a) in specs.items():
                refuse_old_keyword(kwargs,old,a.new,f.__name__,note=a.note)
            return f(*args,**kwargs)
        wrapper.__renamed_keywords__ = dict(specs) # for the tests
        return wrapper
    return decorate


# the two renames whose value changes too, used by several routines
silent_alias = Renamed("verbose",note="silent=True is verbose=False")
use_kpm_alias = Renamed("mode",note="use_kpm=True is mode='KPM'")
