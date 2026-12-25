import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks


# library to target ingap states


def energy_ingap_state(EO,ne=51,**kwargs):
    """Return the energy of an in-gap state given an embedding object, the
    highest peak of the DOS of the embedded cell in a window that reaches
    0.95 of the distance from zero to each edge of the gap. Of two peaks of
    the same height, as the ones of a superconductor at E and -E, it is the
    one closest to zero, and the negative one when they are at the same
    distance. Without an in-gap state there the DOS only grows towards the
    edges, and a ValueError is raised"""
    ev = EO.H.get_gap(mode="valence")
    ec = EO.H.get_gap(mode="conduction")
    es = np.linspace(-ev*0.95,ec*0.95,ne) # number of energies
    delta = (ev+ec)/ne # delta
    (es,ds) = EO.multidos(es=es,delta=delta,**kwargs) # return DOS
    es,ds = np.array(es),np.array(ds)
    # the tails of the bands have no peak inside the window, and a peak has to
    # stand out of the numerical error of the DOS
    inds,info = find_peaks(ds,prominence=0.)
    inds = inds[info["prominences"]>1e-3*ds[inds]]
    if len(inds)==0:
        raise ValueError("no in-gap state was found between %g and %g, 0.95 "
                "of the gap of the crystal: the density of states of the "
                "embedded cell has no peak inside that window. A "
                "state closer to the edge of the gap is not resolved from "
                "the bands"%(es[0],es[-1]))
    fd = interp1d(es,-ds,kind="quadratic")
    peaks = [minimize_scalar(fd,bounds=(es[i-1],es[i+1]),method="bounded",
                options=dict(xatol=1e-8)).x for i in inds] # between the points
    heights = np.array([-fd(e) for e in peaks])
    highest = [e for (e,d) in zip(peaks,heights) if d>(1.-1e-3)*np.max(heights)]
    dmin = np.min(np.abs(highest)) # the closest to zero
    return min([e for e in highest if abs(e)<dmin+1e-3*(es[-1]-es[0])])
