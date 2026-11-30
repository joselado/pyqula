"""Probe of the convergence check of the dense mean field, 30 November 2026.

Recorded in mean_field_survey.md. A spinful Hubbard island (honeycomb, U=2,
half filling, antiferromagnetic guess) is converged at tol=1e-5 and at
tol=1e-10, for three island sizes. diff_mf is wrapped to record, at every
iteration, the number the loop compares with tol and the largest change of
any entry of the mean field. The script prints the number of iterations, the
two measures at the last iteration, and the largest difference of the local
moment between the two tolerances.

Run from a directory outside the repository root, with src on PYTHONPATH.
The largest island takes about a minute at tol=1e-10 on two threads.
"""
import numpy as np
import time
from pyqula import islands
from pyqula.scftk import densitydensity as dd

rec = []
orig = dd.diff_mf
def wrap(a, b, *args):
    out = orig(a, b, *args)
    mx = max(np.max(np.abs(np.asarray(a[k] - b[k]))) for k in a if k in b)
    rec.append((out, mx))
    return out
dd.diff_mf = wrap # spinspin imports diff_mf at call time, so it sees this

for n in [2, 4, 6]:
    g = islands.get_geometry(name="honeycomb", n=n, nedges=3, rot=np.pi/3,
            clean=False)
    h = g.get_hamiltonian()
    res = {}
    for tol in [1e-5, 1e-10]:
        rec.clear(); np.random.seed(1)
        t = time.time()
        hmf = h.get_mean_field_hamiltonian(U=2.0, filling=0.5,
                mf="antiferro", tol=tol, verbose=0, write=False)
        res[tol] = np.array(hmf.get_vev("sz")).real
        print("sites", len(g.r), "tol", tol, "iters", len(rec),
                "last diff", rec[-1][0], "last max entry change", rec[-1][1],
                "time", round(time.time() - t, 1), flush=True)
    print("   max |m_i(1e-5)-m_i(1e-10)| =",
            np.max(np.abs(res[1e-5] - res[1e-10])),
            "  max|m|", np.max(np.abs(res[1e-10])), flush=True)
