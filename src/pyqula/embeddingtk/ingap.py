import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import warnings
#warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning) 
# suppress the numpy warning on arrays


# library to target ingap states


def energy_ingap_state(EO,ne=51,**kwargs):
    """Return the energy of an in-gap state given an embedding object, the
    maximum of the DOS of the embedded cell in a window that reaches 0.95
    of the distance from zero to each edge of the gap. Without an in-gap
    state there the DOS only grows towards the edges, and a ValueError is
    raised"""
    ev = EO.H.get_gap(mode="valence")
    ec = EO.H.get_gap(mode="conduction")
    es = np.linspace(-ev*0.95,ec*0.95,ne) # number of energies
    delta = (ev+ec)/ne # delta
    (es,ds) = EO.multidos(es=es,delta=delta,**kwargs) # return DOS
    fd = interp1d(np.array(es),-np.array(ds),bounds_error=False,
                         fill_value=(ds[0],ds[-1]),
                        kind="quadratic")
    res = minimize(fd,np.array([0.0]),bounds=np.array([[min(es),max(es)]]),
                          method="Powell")
    e = res.x[0]
    if min(e-es[0],es[-1]-e)<1e-3*(es[-1]-es[0]): # the end of the window
        raise ValueError("no in-gap state was found between %g and %g, 0.95 "
                "of the gap of the crystal: the density of states of the "
                "embedded cell has its maximum at the end of that window. A "
                "state closer to the edge of the gap is not resolved from "
                "the bands"%(es[0],es[-1]))
    return e
