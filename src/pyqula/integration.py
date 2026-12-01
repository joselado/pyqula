
import numpy as np


adaptive_error = 1e-2 # error in adaptive algorithm



from scipy.integrate import quad_vec
# this uses adaptive integration, it may be useful for some case
def integrate_matrix_quad(f,xlim=[0.,1.],eps=0.1,only_imag=False):
    """Quad integration of a matrix, perhaps useful at some point"""
    return quad_vec(f,xlim[0],xlim[1],epsrel=eps,epsabs=eps)[0]


def integrate_matrix(f,xlim=[0.,1.],eps=0.1,only_imag=False):
  """ Integrates a matrix, the measure is the maximun value of the matrix"""
  return adaptive_simpsons_rule(f,xlim[0],xlim[1],eps,only_imag=only_imag)



def integrate_matrix_panels(f,xlim=[0.,1.],eps=0.1,npanels=32):
  """Adaptive Simpson integral of a matrix, started from npanels equal
  panels, each with the tolerance eps/npanels, so the error stays about
  eps as for integrate_matrix.

  Started from the whole interval, the first test compares Simpson on 3
  and on 5 points. For a periodic integrand, as a Green's function over
  the Brillouin zone, both estimates miss the harmonics of period 1/4 in
  the same way and agree, and the recursion stops on 5 points: the local
  Green's function of the square lattice at E=4.05, just above the band,
  came out 2e-2 off where 100 uniform points were 2e-7 off. With 32
  panels the first test sees 129 points, and only harmonics above 64
  can hide, which a smooth integrand does not have."""
  xs = np.linspace(xlim[0],xlim[1],npanels+1) # the edges of the panels
  fs = [f(x) for x in xs] # shared by the two panels of each inner edge
  out = 0.
  for i in range(npanels):
      a,b = xs[i],xs[i+1]
      c = (a+b)/2.0
      fm = f(c)
      whole = (b-a)/6.0*(fs[i] + 4.0*fm + fs[i+1])
      out = out + recursive_asr(f,a,b,eps/npanels,whole,
                                fa=fs[i],fm=fm,fb=fs[i+1])
  return out



def integrate_matrix_2D(f,xlim=[0.,1.],ylim=[0.,1.],**kwargs):
    """Perform a 2D integral of a matrix"""
    def intx(x): # inegrate in the y axis
        return integrate_matrix(lambda y: f([x,y]),xlim=ylim,**kwargs)
    return integrate_matrix(intx,xlim=xlim,**kwargs) # now integrate in x axis
    



def simpsons_rule(f,a,b):
    c = (a+b) / 2.0
    h3 = abs(b-a) / 6.0
    return h3*(f(a) + 4.0*f(c) + f(b))
 
def recursive_asr(f,a,b,eps,whole,fa=None,fm=None,fb=None,test=None):
    """Recursive implementation of adaptive Simpson's rule.

    fa, fm, fb are f's already-known values at a, the midpoint and b (the
    caller has always just computed them to build `whole`); each split
    below then only evaluates the two genuinely new sub-midpoints instead
    of re-deriving all three inherited points, which the naive version of
    this recursion did on every call. For an expensive f (e.g. a
    Sancho-Rubio renormalization solve, as used by the 2D adaptive
    Green's function mode), that redundant re-evaluation measured ~3x
    more solves than distinct points needed, growing with recursion depth.
    """
    if test is None: test = lambda d: np.max(np.abs(d))
    c = (a+b) / 2.0
    if fa is None: fa = f(a)
    if fm is None: fm = f(c)
    if fb is None: fb = f(b)
    fd = f((a+c)/2.0) # new left-half midpoint
    fe = f((c+b)/2.0) # new right-half midpoint
    left  = (c-a)/6.0 * (fa + 4.0*fd + fm)
    right = (b-c)/6.0 * (fm + 4.0*fe + fb)
    if test(left + right - whole) <= 15*eps:
        return left + right + (left + right - whole)/15.0
    return (recursive_asr(f,a,c,eps/2.0,left, fa=fa,fm=fd,fb=fm,test=test) +
            recursive_asr(f,c,b,eps/2.0,right,fa=fm,fm=fe,fb=fb,test=test))


def recursive_asr_imag(f,a,b,eps,whole,**kwargs):
    "Adaptive Simpson's rule (see recursive_asr) converging on the imaginary part only."
    return recursive_asr(f,a,b,eps,whole,
                          test=lambda d: np.max(np.abs(np.imag(d))),**kwargs)



def simpson(f,xlim=[0.,1.],eps=0.1):
  """ Integrates a matrix, the measure is the maximun value of the matrix"""
  a = xlim[0]
  b = xlim[1]
  return scalar_asr(f,a,b,eps,simpsons_rule(f,a,b))



def scalar_asr(f,a,b,eps,whole):
    "Recursive implementation of adaptive Simpson's rule."
    c = (a+b) / 2.0
    left = simpsons_rule(f,a,c)
    right = simpsons_rule(f,c,b)
    if np.abs(left + right - whole) <= 15*eps:
        return left + right + (left + right - whole)/15.0
    return scalar_asr(f,a,c,eps/2.0,left) + scalar_asr(f,c,b,eps/2.0,right)



 
def adaptive_simpsons_rule(f,a,b,eps,only_imag=False):
    "Calculate integral of f from a to b with max error of eps."
    c = (a+b) / 2.0
    fa,fm,fb = f(a),f(c),f(b)
    whole = (b-a)/6.0 * (fa + 4.0*fm + fb)
    if only_imag:
      return recursive_asr_imag(f,a,b,eps,whole,fa=fa,fm=fm,fb=fb)
    else:
      return recursive_asr(f,a,b,eps,whole,fa=fa,fm=fm,fb=fb)



def random_integrate(f,df=1e-4):
    """Iterate a function until its result shows small enough fluctuations"""
    y0 = f() # compute once
    yt = y0 + 0. # initialize the total result
    yold = y0 + 0. # initialize the old result
    it = 0 # initialize
    while True: # infinite loop
      it += 1 # number of iterations
      y0 = f() # execute the function
      yt += y0 # add contribution
      diff = yold/it - yt/(it+1.) # difference between current and previous
      if np.mean(np.abs(diff))<np.mean(np.max(yt/(it+1.)))*df:
          break
      yold = yt + 0. # update
    return yt/(it+1.) # return result



def peak_integrate(f,x0,x1,xp=0.0,dp=1e-6,**kwargs):
    """Wrapper to quad, for function that has a peak"""
    from scipy.integrate import quad
    i0 = quad(f,x0,xp-dp,**kwargs) # first interval
    i1 = quad(f,xp-dp,xp+dp,**kwargs) # second interval
    i2 = quad(f,xp+dp,x1,**kwargs) # third interval
    return i1+i2+i2
  



def contour_point(x,xmin,xmax,mode):
    """The point of the semicircle of complex128contour at the parameter x
    in [0,1], from xmin at x=0 to xmax at x=1, in the upper or the lower
    half plane: (z - center, z)"""
    sign = -1. if mode=="upper" else 1.
    z0 = (xmin-xmax)*np.exp(sign*1j*x*np.pi)/2.
    return z0,z0 + (xmin+xmax)/2.


def complex128contour(f,xmin=-5,xmax=0,eps=1e-2,mode="upper",
                              **kwargs):
    """Perform an integral using a complex contour"""
#    return integrate_matrix(f,xlim=[xmin,xmax],**kwargs) # integrate matrix
    def fint(x):
        z0,z = contour_point(x,xmin,xmax,mode)
        if mode=="upper":
            return -1j*(f(z)*z0)*np.pi # integral after change of variables
        elif mode=="lower":
            return 1j*(f(z)*z0)*np.pi # integral after change of variables
    return integrate_matrix(fint,xlim=[0.,1.],eps=eps,**kwargs) # integrate matrix
#    else:
#        import scipy.integrate as integrate
#        return integrate.quad(fint2,0.,1.0,limit=60,epsabs=0.1,epsrel=0.1)[0]
        





