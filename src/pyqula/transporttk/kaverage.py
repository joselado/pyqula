"""The average over the transverse momentum k of a quantity of a 2D
junction, whose value at each k is that of a 1D junction. The dI/dV, at
zero and at finite temperature, and the Landauer transmission share
k_average, and the densities of states share k_average_array."""
import warnings
import numpy as np
from scipy.integrate import quad,quad_vec
from ..integration import simpson
from ..parallel import pcall

quadepsrel = 1e-2 # relative error of the adaptive integral over k
quadlimit = 30 # largest number of panels of scipy's quadrature

imodes = ("grid","simpson","quad") # accepted by k_average


def k_average(f,nk=None,imode=None,what="the integrand"):
    """The integral of f(k) over k between 0 and 1, the average over the
    Brillouin zone along the interface. `what` names f in the messages.

    `imode` selects the average:
      - "quad" (default): adaptive quadrature, with a relative error of
        1e-2 (quadepsrel). The conductance is a sum of steps in k, one at
        each edge of an open channel, so a smaller error costs more
        without a limit
      - "grid" (default when `nk` is given): the mean over a uniform mesh
        of `nk` points, 10 if it is not given
      - "simpson": adaptive Simpson rule with an absolute error of 1e-4
    `nk` belongs to "grid" only, and it is refused with the other two."""
    if imode is None: imode = "quad" if nk is None else "grid"
    if imode not in imodes:
        raise ValueError("unknown imode "+str(imode)+"; the accepted ones "
                "are "+", ".join(map(repr,imodes)))
    if nk is not None and imode!="grid":
        raise ValueError("nk is the number of k-points of imode='grid', and "
                "imode="+repr(imode)+" is adaptive and has no k-mesh; pass "
                "only one of them")
    if imode=="grid":
        # periodic mesh without the endpoint, so the k-average is the mean
        if nk is None: nk = 10
        return np.mean(pcall(f,np.linspace(0.,1.,nk,endpoint=False)))
    elif imode=="simpson":
        return simpson(f,eps=1e-4,xlim=[0.,1.])
    # "quad". The open channels can fill a window of k narrower than the
    # distance between the nodes (a Dirac point, a small pocket). What the
    # nodes see then are the closed channels, 1e-20 or less but growing
    # towards the window, and a purely relative tolerance (epsabs=0)
    # follows them to it. An absolute one takes them for a converged zero.
    # scipy's rule extrapolates, which is cheap on a few steps and gives up
    # on a very narrow window; the plain bisection finds it
    out = quad(f,0.,1.,epsrel=quadepsrel,epsabs=0.,limit=quadlimit,
               full_output=1)
    if len(out)==3: return out[0] # converged, no message from quad
    from ..keldyshtk.quadrature import adaptive_quad_batch
    out,error,info = adaptive_quad_batch(
                         lambda ks: np.array([f(k) for k in ks]),0.,1.,
                         epsrel=quadepsrel,epsabs=0.,limit=200,
                         confirm=False,full_output=True)
    if not info["converged"]:
        warnings.warn("the average of "+what+" over the transverse momentum "
            "did not reach its relative error of %g: it is %g, "
            "with an estimated error of %g; imode='grid' with a large nk "
            "gives an independent value"%(quadepsrel,out,error))
    return out


def k_average_array(f,what="the integrand"):
    """The average over k between 0 and 1 of an array f(k), adaptive, with
    an error of quadepsrel relative to the largest entry of the average.

    This is the average of a density of states. At a broadening delta it
    is a set of peaks in k of width delta over the velocity, and a uniform
    mesh falls between them unless it has more than about 1/delta points.
    A quantity that can cancel, as the density of states weighted with an
    operator, is averaged in one array with the density of states itself,
    which sets its tolerance then: an average that is zero by symmetry has
    no relative error to reach. `what` names f in the messages."""
    out,error,info = quad_vec(f,0.,1.,epsrel=quadepsrel,norm="max",
                              limit=1000,full_output=True)
    if not info.success:
        warnings.warn("the average of "+what+" over the transverse momentum "
            "did not reach its relative error of %g: its largest entry is "
            "%g, with an estimated error of %g; a uniform mesh with many "
            "momenta gives an independent value"
            %(quadepsrel,np.max(np.abs(out)),error))
    return out
