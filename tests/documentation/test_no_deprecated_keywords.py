"""No code written for the users, and no call inside the package, passes a
keyword that was renamed (the guide figures included): since 28 November 2026 the old names raise a
TypeError (keywords.renamed_keywords,
future_development/internal_consistency.md), so an old name left in a
notebook or a guide snippet would fail when it is run.

This is static, as the snippet checks next to it are: running the guide,
the examples and the notebooks takes hours, so instead every call in them
is parsed and its keyword names are compared with the old names. Only the
old names that mean nothing else in the package are checked, each with the
callees where the same name is still current; mu= (also the chemical
potential of the classical lattice gas and of the simplex weights) is left
out."""
import ast
import json
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# old keyword -> the callees where the same name is still the current one
OLD = {"constrains":set(), "maxite":set(),
       "maxerror":{"SolverOptions"}, # the options record of the jax solvers
       "use_kpm":{"total_energy","get_total_energy","dos0d_kpm"},
       "silent":{"Testimator"}, # the progress bar
       "verbosity":set(),
       "nrand":{"_random_vectors","edge_dos"},
       # the diagnostic flag of the renormalization group and of a job pool
       "info":{"green_renormalization","green_renormalization_python",
           "pcall_killproof_dict"}}
OLD.update({"J"+a+s:set() for a in "xyz" for s in "123"})


def _callee(call):
    f = call.func
    if isinstance(f,ast.Attribute): return f.attr
    if isinstance(f,ast.Name): return f.id
    return None


def _offending(source):
    """(line, keyword, callee) of every call passing an old keyword"""
    with warnings.catch_warnings(): # an invalid escape in an old example
        warnings.simplefilter("ignore",SyntaxWarning)
        try: tree = ast.parse(source)
        except SyntaxError: return [] # a notebook magic, a fragment
    out = []
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call): continue
        name = _callee(node)
        for k in node.keywords:
            if name=="renamed_keywords": continue # the declaration
            if k.arg in OLD and name not in OLD[k.arg]:
                out.append((node.lineno,k.arg,name))
    return out


def _sources():
    """(label, source) of every piece of code to check"""
    out = []
    for p in sorted((ROOT/"src"/"pyqula").rglob("*.py")):
        if "qutecipytk" in p.parts or "wannierpy" in p.parts: continue
        out.append((str(p.relative_to(ROOT)),p.read_text()))
    for p in sorted((ROOT/"examples").rglob("*.py")):
        out.append((str(p.relative_to(ROOT)),p.read_text()))
    # the scripts of the guide figures, shown on the website under each one
    for p in sorted((ROOT/"documentation"/"figures").glob("*.py")):
        out.append((str(p.relative_to(ROOT)),p.read_text()))
    for p in sorted((ROOT/"jupyter-notebooks").rglob("*.ipynb")):
        cells = json.loads(p.read_text())["cells"]
        for (i,c) in enumerate(cells):
            if c["cell_type"]!="code": continue
            src = "".join(c["source"])
            src = "\n".join(l for l in src.split("\n")
                    if not l.lstrip().startswith(("%","!")))
            out.append(("%s cell %d"%(p.relative_to(ROOT),i),src))
    pages = sorted((ROOT/"documentation"/"guide").glob("*.md"))
    for p in pages+[ROOT/"README.md"]:
        blocks = re.findall(r"```python\n(.*?)```",p.read_text(),re.S)
        for (i,b) in enumerate(blocks):
            out.append(("%s block %d"%(p.relative_to(ROOT),i),b))
    return out


def test_no_old_keyword_is_passed():
    bad = ["%s line %d: %s=%s" % (label,line,k,"" if c is None else
            " (in "+c+")") for (label,src) in _sources()
            for (line,k,c) in _offending(src)]
    assert not bad, "old keyword names in use:\n"+"\n".join(bad)


def test_the_scan_sees_an_old_keyword():
    assert _offending("h.get_mean_field_hamiltonian(maxite=3)")==[
            (1,"maxite","get_mean_field_hamiltonian")]
    assert _offending("h.get_total_energy(use_kpm=True)")==[]
