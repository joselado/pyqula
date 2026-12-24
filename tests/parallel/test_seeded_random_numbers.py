import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# the source tree this test lives in, whichever pyqula is installed
_SRC = str(Path(__file__).resolve().parents[2]/"src")

# a new process each time, since what matters is the first import of jax
_script = """
import numpy as np
%s
np.random.seed(1)
%s
print(repr(np.random.random()))
"""

_calls = {
    "get_hamiltonian": ("from pyqula import geometry",
        "geometry.honeycomb_lattice().get_hamiltonian()"),
    "classicalspin": ("", "from pyqula import classicalspin"),
    "kappa": ("", "from pyqula.transporttk import kappa_jax"),
}


@pytest.mark.parametrize("name", sorted(_calls))
def test_a_seed_is_kept_through_the_first_call(name):
    """The numbers drawn after np.random.seed do not depend on whether a
    pyqula call imported jax in between"""
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC+os.pathsep+env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-c", _script % _calls[name]],
            capture_output=True, text=True, check=True, env=env)
    np.random.seed(1)
    assert float(out.stdout.split()[-1]) == np.random.random()
