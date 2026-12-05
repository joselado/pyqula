"""The scripts of examples/ are the usage documentation, so they have to run.

examples_status.tsv, next to this file, lists every examples/**/main.py with
a status, the seconds it took when it was measured, and a note:

    smoke   runs in every suite run: one or two quick examples per topic
    run     quick too, but runs only when PYQULA_FULL_SUITE=1 is set
    slow    takes too long for the suite; not run here
    needs   needs something the suite does not have (dmrgpy, an input file)
    fails   raises today; the note has the last line of its error

Two tests use the list. The first runs every `smoke` example in a copy of
its folder, so that the files it writes stay out of the repository, and every
`run` example as well when the environment sets PYQULA_FULL_SUITE=1, which
is the sweep to do before a release:

    PYQULA_FULL_SUITE=1 python -m pytest tests/examples

The default keeps the suite short. The second
checks that the list and examples/ hold the same folders, so that a new
example is classified when it is added and a deleted one is removed.

To measure again, on an idle machine and from the repository root:

    python tests/examples/measure.py 0 1 30 times.jsonl
    python tests/examples/measure.py --status times.jsonl > tests/examples/examples_status.tsv

The first line runs every example with a timeout of 30 s. The second turns
the times into the list: `run` below RUN_BELOW seconds, `slow` above. It
keeps the `needs` rows and the notes of the old list, so edit those by hand.
"""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXAMPLES = ROOT/"examples"
STATUSES = ("smoke", "run", "slow", "needs", "fails")
TIMEOUT = 300 # seconds; the `smoke` and `run` examples took under 5 s when measured
ALL_EXAMPLES = os.environ.get("PYQULA_FULL_SUITE", "") == "1"
RUN_NOW = ("smoke", "run") if ALL_EXAMPLES else ("smoke",)

pytestmark = pytest.mark.slow


def read_status():
    """The rows of examples_status.tsv as (status, seconds, example, note)"""
    rows = []
    for line in (HERE/"examples_status.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"): continue
        status, seconds, example, note = (line.split("\t") + [""])[:4]
        rows.append((status, float(seconds), example, note))
    return rows


ROWS = read_status()


@pytest.mark.parametrize("example", [r[2] for r in ROWS if r[0] in RUN_NOW])
def test_the_example_runs(example, tmp_path):
    """The script exits with 0. It runs in a copy of its folder, with the
    package of this checkout first on the path and no display"""
    folder = tmp_path/"example"
    shutil.copytree(EXAMPLES/example, folder)
    env = dict(os.environ)
    path = [str(ROOT/"src")] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(path)
    env["MPLBACKEND"] = "Agg"
    out = subprocess.run([sys.executable, "main.py"], cwd=folder, env=env,
            capture_output=True, text=True, timeout=TIMEOUT,
            stdin=subprocess.DEVNULL)
    assert out.returncode == 0, (f"examples/{example}/main.py exited with "
            f"{out.returncode}:\n" + "\n".join(out.stderr.splitlines()[-15:]))


def test_every_example_has_a_status():
    """The list and examples/ hold the same folders, and every status is one
    of the five. A new example gets a row (measure it, or add the row by
    hand), and a removed one loses its row"""
    listed = [r[2] for r in ROWS]
    assert len(listed) == len(set(listed)), "an example is listed twice"
    assert all(r[0] in STATUSES for r in ROWS)
    present = {str(p.parent.relative_to(EXAMPLES)) for p in EXAMPLES.rglob("main.py")}
    missing = sorted(present - set(listed))
    gone = sorted(set(listed) - present)
    assert not missing, ("examples with no row in tests/examples/"
            f"examples_status.tsv: {missing}")
    assert not gone, f"rows of examples_status.tsv with no example: {gone}"
