import numpy as np


def temperature_convolution(x,y,temp=1e-1):
    """Thermal average of a curve y(x), with x an energy,

      Y(x) = int y(e) [-df/de](e-x) de,

    with f the Fermi function at the temperature temp, the broadening of a
    conductance or of a density of states at a finite temperature. The curve
    is taken as linear between its points and constant beyond its ends, and
    the integral is then exact, so a feature narrower than temp keeps its
    weight. x can have any order, with no repeated value, and the output
    follows it. Returns x and the average at each x"""
    if temp==0.: return x,y
    x = np.array(x)
    y = np.array(y)
    if x.ndim!=1 or x.shape!=y.shape:
        raise ValueError("temperature_convolution needs one value of y for "
                "each energy x, got the shapes "+str(x.shape)+" and "
                +str(y.shape))
    order = np.argsort(x)
    xs,ys = x[order],y[order]
    dx = np.diff(xs)
    if np.any(dx==0.):
        raise ValueError("temperature_convolution needs different energies x, "
                "and "+str(xs[1:][dx==0.][0])+" is repeated")
    slope = np.diff(ys)/dx # of each linear segment
    def g(e0):
        # T*log(1+exp((e-e0)/T)) is the primitive of 1-f, and integrating by
        # parts leaves the slope of the curve times 1-f
        w = np.diff(temp*np.logaddexp(0.,(xs-e0)/temp))
        return ys[-1] - np.sum(slope*w)
    return x,np.array([g(ix) for ix in x]) # return
