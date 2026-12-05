import numpy as np



def bloch_phase(self,d,k):
    """
    Return the Bloch phase for this d vector
    """
    if self.dimensionality == 0: return 1.0
    elif self.dimensionality == 1:
      try: kp = k[0] # extract the first component
      except: kp = k # ups, assume that it is a float
      dt = np.array(d)[0]
      kt = np.array([kp])[0]
      return np.exp(1j*dt*kt*np.pi*2.)
    elif self.dimensionality == 2:
      dt = np.array(d)[0:2]
      ka = np.array(k)
      # ups, assume that only the first component was given
      kt = np.array([ka,0.]) if ka.ndim==0 else ka[0:2]
      return np.exp(1j*dt.dot(kt)*np.pi*2.)
    elif self.dimensionality == 3:
      dt = np.array(d)[0:3]
      ka = np.array(k)
      # ups, assume that only the first component was given
      kt = np.array([ka,0.,0.]) if ka.ndim==0 else ka[0:3]
      return np.exp(1j*dt.dot(kt)*np.pi*2.)
    else:
      raise ValueError("the Bloch phase needs a dimensionality between 0 and "
              "3")


def bloch_phases(self,dirs,k):
    """bloch_phase for a list of directions at one k, with k read once:
    the same expression per direction, so the same numbers, without the
    parsing of k and the method call per hopping, which were most of the
    cost of the phases in htk.kchain at every k-point and energy"""
    if self.dimensionality == 0: return [1.0 for d in dirs]
    elif self.dimensionality == 1:
      try: kp = k[0] # extract the first component
      except: kp = k # ups, assume that it is a float
      kt = np.array([kp])[0]
      return [np.exp(1j*np.array(d)[0]*kt*np.pi*2.) for d in dirs]
    elif self.dimensionality in (2,3):
      n = self.dimensionality
      ka = np.array(k)
      # ups, assume that only the first component was given
      kt = np.array([ka]+[0.]*(n-1)) if ka.ndim==0 else ka[0:n]
      return [np.exp(1j*np.array(d)[0:n].dot(kt)*np.pi*2.) for d in dirs]
    else:
      raise ValueError("the Bloch phase needs a dimensionality between 0 and "
              "3")
