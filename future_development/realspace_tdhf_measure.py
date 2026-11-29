# The measurements of the truncated time-dependent Hartree-Fock engine,
# bsetk/realspace.py, recorded under candidate 2 of method_combinations.md
# ("Built and measured, 28 November 2026"). Nothing here is in the library.
#
# Every measurement compares the transverse spin response chi_{S- S+}(q, w)
# of the truncated operator with that of the untruncated one, as the largest
# error over the frequencies relative to the peak of the exact response,
# split at three broadenings below the particle-hole gap: below it the
# response is short ranged and the error follows the truncation of rho0,
# inside the continuum it is set by the broadening.
#
#   python realspace_tdhf_measure.py chain  [ns] [t2] [U] [delta]
#   python realspace_tdhf_measure.py honeycomb [L] [U] [delta] [radii]
#   python realspace_tdhf_measure.py cost
#
# Run with PYTHONPATH=<repo>/src, pinned to one core. The untruncated
# reference of the 200-site honeycomb cell (L=10) takes about 20 minutes on
# one core, and each truncated response with the projection 2 to 9 more.
import sys
import time
import numpy as np


def neel_chain(ns, t2=0., U=4.0, J1=0.):
    """A gapped Neel ring of ns sites converged at the Gamma point"""
    from pyqula import geometry
    from pyqula.meanfield import VJinteraction
    g = geometry.chain().get_supercell(ns)
    g.get_sublattice()
    tij = [1.] if t2 == 0. else [1., t2]
    return VJinteraction(g.get_hamiltonian(tij=tij), filling=0.5,
            mf="antiferro", nk=1, tol=1e-12, mix=0.3, maxiter=5000, U=U,
            J1=J1).hamiltonian


def neel_honeycomb(L, U=4.0):
    """A Neel honeycomb supercell of L x L cells converged at Gamma"""
    from pyqula import geometry
    g = geometry.honeycomb_lattice().get_supercell(L)
    return g.get_hamiltonian().get_mean_field_hamiltonian(U=U,
            filling=0.5, mf="antiferro", nk=1, tol=1e-11, mix=0.5,
            maxiter=2000)


def windowed_errors(h, q, radii, delta, es, projects=(True, False)):
    """Print, for every radius and projection, the Goldstone residual, the
    error of rho0 and the response error below and above the gap"""
    from pyqula.bsetk.realspace import TruncatedTDHF, pair_pattern
    E = TruncatedTDHF(h)
    t = time.time()
    ref = E.spin_response(q=q, energies=es, delta=delta)
    low = es < E.gap - 3*delta
    rho = E.rho.toarray()
    print("gap %.3f, reference in %.0f s, below-gap window up to w=%.2f"
          % (E.gap, time.time()-t, es[low].max()), flush=True)
    for R in radii:
        P = pair_pattern(E.H, E.nsites, R).toarray()
        drho = np.max(np.abs(np.where(P, 0., rho)))
        for project in projects:
            t = time.time()
            T = TruncatedTDHF(h, radius=R, project=project)
            try:
                chi = T.spin_response(q=q, energies=es, delta=delta,
                        scale=E.scale)
                d = np.abs(chi-ref)/np.max(np.abs(ref))
                s = "below %.2e  continuum %.2e" % (d[low].max(),
                        d[~low].max())
            except ValueError: s = "diverges (the recursion grows)"
            print("R=%d project=%-5s rho0 %.1e goldstone %.2e %s  %.0f s"
                  % (R, project, drho, T.goldstone_residual(), s,
                     time.time()-t), flush=True)


def chain(ns=40, t2=0.3, U=4.0, delta=0.05):
    h = neel_chain(ns, t2=t2, U=U)
    q = [2*np.pi/ns, 0., 0.]
    windowed_errors(h, q, (2, 4, 6, 8), delta, np.linspace(0.02, 4., 300))


def honeycomb(L=10, U=4.0, delta=0.1, radii=(4, 5, 6, 7, 8)):
    h = neel_honeycomb(L, U=U)
    g = h.geometry
    R = np.array([g.a1, g.a2, g.a3])
    q = (2*np.pi*np.linalg.inv(R).T)[0] # the smallest q of the cell
    windowed_errors(h, q, radii, delta, np.linspace(0.02, 4., 200))


def cost():
    """Time of one application per stored entry, at a fixed radius"""
    from pyqula.bsetk.realspace import TruncatedTDHF
    for n in (200, 800):
        h = neel_chain(n)
        for project in (False, True):
            T = TruncatedTDHF(h, radius=4, project=project)
            x = np.random.rand(T.size) + 0j
            t = time.time()
            for i in range(5): T.apply(x)
            ta = (time.time()-t)/5
            print("sites %d project=%s entries %d, %.2f us per entry"
                  % (n, project, T.size, 1e6*ta/T.size), flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "chain"
    a = sys.argv[2:]
    if what == "chain":
        chain(*([int(a[0])] if a else []) + [float(x) for x in a[1:4]])
    elif what == "honeycomb":
        kw = dict()
        if len(a) > 0: kw["L"] = int(a[0])
        if len(a) > 1: kw["U"] = float(a[1])
        if len(a) > 2: kw["delta"] = float(a[2])
        if len(a) > 3: kw["radii"] = [int(x) for x in a[3].split(",")]
        honeycomb(**kw)
    elif what == "cost": cost()
    else:
        raise ValueError("the measurement must be one of chain, honeycomb, "
                "cost, got %r" % (what,))
